import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import time
import torch
from torch import nn
import torchdiffeq
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
from torchdyn.core import NeuralODE
from torch.distributions.normal import Normal
# import diffuser.utils as utils
import pdb
from .rdf_cbf import RDF_CBF
from .helpers import (
    cosine_beta_schedule,
    extract,
    apply_conditioning,
    Losses,
)

# For NLL
class SimpleWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model  # expects model(x, cond, t)

    def forward(self, x, t):
        t_batch = torch.full((x.shape[0],), t, device=x.device)
        return self.model(x, None, t_batch)

class CFM(nn.Module):
    def __init__(self, model, horizon, observation_dim, action_dim, n_timesteps=1000,
        loss_type='l1', clip_denoised=False, predict_epsilon=True,
        action_weight=1.0, loss_discount=1.0, loss_weights=None,
    ):
        super().__init__()
        self.horizon = horizon
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.transition_dim = observation_dim + action_dim
        self.model = model

        # CFM setting
        sigma = 0.0
        self.FM = ConditionalFlowMatcher(sigma=sigma)
        self.node = NeuralODE(model, solver="dopri5", sensitivity="adjoint", atol=1e-4, rtol=1e-4)

        # Get loss coefficients and initialize objective
        loss_weights = self.get_loss_weights(action_weight, loss_discount, loss_weights)
        self.loss_fn = Losses[loss_type](loss_weights, self.action_dim)

        # One-shot initialization
        self.one_shot_enabled = False

        # Safety
        self.safety_enabled = False
        self.cbf = None
        self.norm_mins = 0
        self.norm_maxs = 0
        self.safe1 = 0
        self.safe2 = 0

        # Settings for compatibility with diffusion models (Not important for CFM)
        betas = cosine_beta_schedule(n_timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, axis=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.n_timesteps = int(n_timesteps)
        self.clip_denoised = clip_denoised
        self.predict_epsilon = predict_epsilon

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance_clipped',
            torch.log(torch.clamp(posterior_variance, min=1e-20)))
        self.register_buffer('posterior_mean_coef1',
            betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
            (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))

    def get_loss_weights(self, action_weight, discount, weights_dict):
        '''
            sets loss coefficients for trajectory

            action_weight   : float
                coefficient on first action loss
            discount   : float
                multiplies t^th timestep of trajectory loss by discount**t
            weights_dict    : dict
                { i: c } multiplies dimension i of observation loss by c
        '''
        self.action_weight = action_weight

        dim_weights = torch.ones(self.transition_dim, dtype=torch.float32)

        # set loss coefficients for dimensions of observation
        if weights_dict is None: weights_dict = {}
        for ind, w in weights_dict.items():
            dim_weights[self.action_dim + ind] *= w

        # decay loss with trajectory timestep: discount**t
        discounts = discount ** torch.arange(self.horizon, dtype=torch.float)
        discounts = discounts / discounts.mean()
        loss_weights = torch.einsum('h,t->ht', discounts, dim_weights)

        # manually set a0 weight
        loss_weights[0, :self.action_dim] = action_weight
        return loss_weights

    #------------------------------------------ sampling ------------------------------------------#
    @torch.no_grad()
    def conditioned_ode_func_record(self, t, x, cond, trajectory_list):
        """
        ODE vector field function with conditioning applied at each step.
        
        t (float or tensor): Current time step in the ODE solver.
        x (tensor): Current state.
        cond (dict): Conditioning dictionary used to fix specific time steps or values.
        trajectory_list (list): List to accumulate the trajectory.
        
        vt (tensor): Vector field output from the model.
        """
        trajectory_list.append(x)  # Append the current state to the trajectory list

        # 1. Apply conditioning to the current state
        x_cond = apply_conditioning(x, cond, self.action_dim)
        
        # 2. Compute the vector field from the conditioned state
        t_batch = torch.full((x.shape[0],), t, device=x.device)
        vt = self.model(x_cond, None, t_batch)

        return vt

    @torch.no_grad()
    def conditioned_ode_func(self, t, x, cond):
        """
        Computes the ODE vector field with conditioning at each step
        """
        # 1. Apply condition to current state
        x_cond = apply_conditioning(x, cond, self.action_dim)
        
        # 2. Compute vector field on the conditioned state
        t_batch = torch.full((x.shape[0],), t, device=x.device)
        vt = self.model(x_cond, None, t_batch)
        
        return vt

    @torch.no_grad()
    def p_sample_loop(self, shape, cond, verbose=True, record_traj=False):
        """
        Generate samples by solving the conditional ODE
        """
        # Initial noise
        x0 = torch.randn(shape).to(self.device)
        
        # Apply condition to initial state
        x0 = apply_conditioning(x0, cond, self.action_dim)

        # Wrapper function for torchdiffeq.odeint (must accept only t and x as arguments)
        if record_traj:
            trajectory_list = []
            ode_fn = lambda t, x: self.conditioned_ode_func_record(t, x, cond, trajectory_list)
        else:
            ode_fn = lambda t, x: self.conditioned_ode_func(t, x, cond)
        
        iter_start = time.time()
        # Solve ODE using wrapper
        traj = torchdiffeq.odeint(
            ode_fn,
            x0,
            torch.linspace(0, 1, self.n_timesteps + 1).to(self.device),
            atol=1e-4,
            rtol=1e-4,
            method="euler",
        )
        iter_end = time.time()
        iter_time = iter_end - iter_start

        x1 = traj[-1]
        # Apply condition again at the end (for safety)
        x1 = apply_conditioning(x1, cond, self.action_dim)
        
        # pdb.set_trace()
        if record_traj:
            trajectory_list.append(x1) # append last step x
            return x1, torch.stack(trajectory_list, dim=1), [iter_time/self.n_timesteps]
        return x1
    
    @torch.no_grad()
    def p_sample_loop_ode_planning(self, x_init, q_init, obs_points, time_steps, **model_kwargs):
        """
        Intègre l'ODE du Flow Matching tout en appliquant la sécurité RDF.
        
        Paramètres:
            x_init : Tenseur cartésien initial [Batch, 3] (Position de l'effecteur)
            q_init : Tenseur articulaire initial [Batch, 7] (Angles des moteurs)
            obs_points : Nuage de points des obstacles [N, 3] provenant de SAM 3 / Caméra
            time_steps : Séquence temporelle de l'ODE (ex: de 0.0 à 1.0)
            model_kwargs : Arguments supplémentaires pour le réseau Flow Matching
            
        Retourne:
            x_traj : Historique complet de la trajectoire cartésienne
            q_traj : Historique complet de la trajectoire articulaire sécurisée
        """
        device = x_init.device
        x_now = x_init.clone()
        q_now = q_init.clone()
        
        # Initialisation des historiques de trajectoires
        x_traj = [x_now.clone()]
        q_traj = [q_now.clone()]
        
        # Boucle d'intégration ODE
        for i in range(len(time_steps) - 1):
            t_now = time_steps[i]
            t_next = time_steps[i+1]
            dt = t_next - t_now
            
            # 1. PRÉDICTION (L'IA Flow Matching génère le champ de vecteurs)
            # u_raw est la vitesse cartésienne désirée (dx/dt)
            u_raw = self.model(x_now, t_now, **model_kwargs)
            x_next_naive = x_now + u_raw * dt
            
            # 2. CORRECTION & SÉCURITÉ (Le Bouclier RDF)
            if self.safety_enabled and self.cbf is not None:
                
                # Cas A : Utilisation de notre architecture avancée (RDF + ProxSuite 6D)
                if isinstance(self.cbf, RDF_CBF):
                    
                    x_n = x_now.clone()
                    x_nn = x_next_naive.clone()
                    
                    # Automagic Padding : Si le modèle Flow Matcher n'était pas entraîné en 6D, on simule l'orientation fixe
                    if x_n.shape[-1] == 3:
                        pose_b = torch.eye(4, device=device).unsqueeze(0).expand(q_now.size(0), -1, -1)
                        trans_list = self.cbf.robot.get_transformations_each_link(pose_b, q_now)
                        z_now = trans_list[-1][:, :3, 2]
                        # On pad l'état et l'état suivant avec l'orientation actuelle (Rotation Velocité nulle)
                        x_n = torch.cat([x_n, z_now], dim=-1)
                        x_nn = torch.cat([x_nn, z_now], dim=-1)
                    
                    x_corr, q_corr = self.cbf.apply(x_n, x_nn, q_now, obs_points, dt)
                    
                    if x_now.shape[-1] == 3:
                        x_now = x_corr[:, :3] # On récupère juste la position 3D pour la suite de l'ODE
                    else:
                        x_now = x_corr
                        
                    q_now = q_corr
                    
                # Cas B : Fallback sur le vieux code du dépôt original (Jouet 2D)
                else:
                    x_corr, _ = self.cbf.apply(x_now, x_next_naive, t=t_now)
                    x_now = x_corr
                    # Avertissement silencieux: q_now n'est pas mis à jour ici
                    
            # 3. CINÉMATIQUE PURE (Si la sécurité est désactivée)
            else:
                dx_nom = (x_next_naive - x_now) / dt
                
                # On met à jour l'état des moteurs (q_now) via la Pseudo-Inverse
                # pour éviter la dérive d'état (State Drift)
                if isinstance(self.cbf, RDF_CBF):
                    J = self.cbf.get_jacobian(q_now)
                    lambd = 0.01 # Damped Least Squares (amortissement des singularités)
                    J_T = J.transpose(1, 2)
                    # Support automatique pour J en 3D ou en 6D
                    dim_J = J.shape[1]
                    J_pinv = J_T @ torch.inverse(J @ J_T + lambd * torch.eye(dim_J, device=device))
                    
                    dq_nom = (J_pinv @ dx_nom.unsqueeze(-1)).squeeze(-1)
                    q_now = q_now + dq_nom * dt
                
                # Mise à jour de l'état cartésien
                x_now = x_next_naive
                
            # Sauvegarde de l'état pour cette étape de l'ODE
            x_traj.append(x_now.clone())
            q_traj.append(q_now.clone())
            
        # On empile les listes pour retourner des tenseurs de forme [Batch, Horizon, Dim]
        return torch.stack(x_traj, dim=1), torch.stack(q_traj, dim=1)

    @torch.no_grad()
    def conditional_sample(self, cond, *args, horizon=None, record_traj=True, **kwargs):
        '''
        conditions : [ (time, state), ... ]
        '''
        # device = self.betas.device
        batch_size = len(cond[0])
        horizon = horizon or self.horizon
        shape = (batch_size, horizon, self.transition_dim)
        
        #if self.safety_enabled: # Planning
        if True: # Planning
            return self.p_sample_loop_ode_planning(shape, cond, record_traj=record_traj, *args, **kwargs)
        else: # Training or Planning without CBF #TODO: separate training and planning
            # return self.p_sample_loop_ode_planning(shape, cond, record_traj=record_traj, *args, **kwargs) # Planning without CBF
            return self.p_sample_loop(shape, cond, record_traj=record_traj, *args, **kwargs) # Training

    @property
    def device(self):
        """
        Get the device where the model's parameters are allocated
        """
        # Assumes the model's parameters are all on the same device.
        return next(self.parameters()).device
    
    #------------------------------------------ training ------------------------------------------#
    
    def loss(self, x, cond):
        x = x.to(self.device)
        batch_size = len(x)

        # t = torch.rand(batch_size, device=x.device)
        
        x1 = x.to(self.device)
        x0 = torch.randn_like(x1)

        # Generate xt and flow field ut at time t
        t, xt, ut = self.FM.sample_location_and_conditional_flow(x0, x1)

        # Apply condition
        xt = apply_conditioning(xt, cond, self.action_dim)

        # Compute vector field
        vt = self.model(xt, cond, t) # if there are cond, modify None -> cond

        # Compute loss
        loss, info = self.loss_fn(vt, ut)
        
        return loss, info

    # wthout segementing
    def forward(self, cond, n_diffusion_steps, *args, **kwargs): 
        self.n_timesteps = int(n_diffusion_steps)  # sphagetti code but quick fix
        
        x1, traj, iter_per_time =  self.conditional_sample(cond=cond, *args, **kwargs)

        safe_l, cbf_warn = self.cbf.cbf_nv(x1)
        
        return x1, traj, iter_per_time
