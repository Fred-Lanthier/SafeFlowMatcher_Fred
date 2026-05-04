import torch
import math
from proxsuite.torch.qplayer import QPFunction
from vision_processing import fast_ik_module

class RDF_CBF:
    def __init__(self, rdf_barrier, robot_layer, gamma=10.0):
        self.rdf_barrier = rdf_barrier
        self.robot = robot_layer
        self.gamma = gamma
        self.action_dim = 7 
        self.Q = torch.eye(self.action_dim, device='cuda').unsqueeze(0)
        
        # --- Variables pour le CUDA Graph ---
        self.use_graph = False
        self.g_graph = None
        self.static_q = None
        self.static_obs = None
        self.static_dx = None
        
        # Tenseurs de sortie du graphe
        self.static_J = None
        self.static_dq_nom = None
        self.static_h_val = None
        self.static_grad_h = None

    def get_jacobian(self, q):
        def ee_pose_6d(theta):
            theta_b = theta.unsqueeze(0)
            pose_b = torch.eye(4, device=theta.device).unsqueeze(0)
            trans_list = self.robot.get_transformations_each_link(pose_b, theta_b)
            T = trans_list[-1][0]
            # [Pos X, Pos Y, Pos Z, Z-axis X, Z-axis Y, Z-axis Z]
            return torch.cat([T[:3, 3], T[:3, 2]], dim=0)
        J = torch.func.vmap(torch.func.jacrev(ee_pose_6d))(q)
        return J 

    def setup_cuda_graph(self, batch_size=1, n_points=100):
        """ Capture la Jacobienne ET le Réseau RDF dans le graphe """
        print("⚡ Capture du Graphe CUDA (Jacobienne + RDF) en cours...")
        # Pré-allocation pour éviter les défragmentations
        torch.cuda.empty_cache()
        torch.cuda.memory.set_per_process_memory_fraction(0.3)
        self.static_q = torch.zeros((batch_size, 7), device='cuda', requires_grad=True)
        self.static_obs = torch.zeros((n_points, 3), device='cuda')
        self.static_min_idx = torch.zeros((batch_size,), dtype=torch.long, device='cuda')

        # Pré-allocation (6D)
        self.damped_I = 0.01 * torch.eye(6, device='cuda').unsqueeze(0)
        self.base_pose = torch.eye(4, device='cuda').unsqueeze(0)
        
        # Définition de la fonction de cinématique pour jacrev (6x7)
        def ee_pose_6d(theta):
            theta_b = theta.unsqueeze(0)
            trans_list = self.robot.get_transformations_each_link(self.base_pose, theta_b)
            T = trans_list[-1][0]
            return torch.cat([T[:3, 3], T[:3, 2]], dim=0)
        self.ee_pos_fn = ee_pose_6d
        
        # Warmup
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                J = torch.func.vmap(torch.func.jacrev(self.ee_pos_fn))(self.static_q)
                h, grad_h, min_idx = self.rdf_barrier(self.static_q, self.static_obs)
        torch.cuda.current_stream().wait_stream(s)

        # Capture globale (Sans torch.inverse)
        self.g_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_graph):
            self.static_J = torch.func.vmap(torch.func.jacrev(self.ee_pos_fn))(self.static_q)
            self.static_h_val, self.static_grad_h, self.static_min_idx = self.rdf_barrier(self.static_q, self.static_obs)

            
        self.use_graph = True
        print("⚡ Capture terminée ! Mode Temps Réel Extrême activé.")

    def apply(self, x_now, x_next_naive, q_now, obs_points, dt, t_now=None):
        B = q_now.size(0)
        dx_nom = (x_next_naive - x_now) / dt 
        start_evt = torch.cuda.Event(enable_timing=True)
        graph_done_evt = torch.cuda.Event(enable_timing=True)
        qp_done_evt = torch.cuda.Event(enable_timing=True)

        start_evt.record()
        # 1. & 2. Graphe CUDA (Jacobienne + RDF s'exécutent en un éclair C++)
        if self.use_graph:
            with torch.no_grad():
                self.static_q.copy_(q_now)
                self.static_obs.copy_(obs_points)
            self.g_graph.replay()
            J = self.static_J
            h_val = self.static_h_val
            grad_h = self.static_grad_h
            min_idx = self.static_min_idx
        else:
            # Fallback
            J = torch.func.vmap(torch.func.jacrev(self.ee_pos_fn))(q_now)
            h_val, grad_h, min_idx = self.rdf_barrier(q_now, obs_points)
        
        graph_done_evt.record()

        # 3. Pseudo-inverse mathématique (Hors graphe, mais ultra-rapide sur 3x3)
        A = J @ J.transpose(1, 2) + self.damped_I
        J_pinv = J.transpose(1, 2) @ torch.inverse(A)
        dq_nom = (J_pinv @ dx_nom.unsqueeze(-1)).squeeze(-1) 

        # 4. Solveur ProxSuite
        Q_batch = self.Q.expand(B, self.action_dim, self.action_dim)
        p_batch = -dq_nom
        C_batch = -grad_h.unsqueeze(1) 
        u_batch = (self.gamma * h_val).unsqueeze(1) 
        l_batch = torch.full_like(u_batch, -1e20)
        A_empty = torch.zeros((B, 0, self.action_dim), device='cuda')
        b_empty = torch.zeros((B, 0), device='cuda')
        
        # ⚡ CRITIQUE : Désactiver l'Autograd sur le solveur QP pour doubler sa vitesse
        with torch.no_grad():
            try:
                qp_result = QPFunction(eps=1e-4, maxIter=1000)(Q_batch, p_batch, A_empty, b_empty, C_batch, l_batch, u_batch)
                if isinstance(qp_result, tuple):
                    dq_safe = qp_result[0].to(q_now.device)
                else:
                    dq_safe = qp_result.to(q_now.device)
            except Exception as e:
                # QP Infeasible (Local Minima) : L'intersection des 100 contraintes est vide !
                # Au lieu de geler (0), on force une vitesse d'échappement vers la zone la plus sûre
                min_idx = torch.argmin(h_val)
                worst_grad = grad_h[min_idx] # Le gradient pointe vers la direction la plus sûre
                dq_safe = worst_grad * 10.0 # Échappement agressif !
                print("⚠️  QP Infeasible: Activation du mode Échappement (Anti-Local Minima)")
        
        qp_done_evt.record()
        # Calcul des temps
        torch.cuda.synchronize()
        time_rdf_graph_ms = start_evt.elapsed_time(graph_done_evt)
        time_qp_solver_ms = graph_done_evt.elapsed_time(qp_done_evt)
        # 5. Intégration Finale
        dx_safe = (J @ dq_safe.unsqueeze(-1)).squeeze(-1) # Sera 6D
        x_next_safe = x_now + dx_safe * dt

        q_next_safe = q_now + dq_safe * dt
        
        return x_next_safe, q_next_safe, dq_nom, h_val, min_idx