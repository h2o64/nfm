# Flow matching and flow maps on the linear interpolant, with their losses, samplers and log-densities

# Libraries
import math
from functools import partial
import torch
from torchdiffeq import odeint
from ..diffusion.noiser import EDMNoiser
from .losses import TMIN, squared_norm, flow_matching_loss, esd_loss, lsd_loss, falcon_loss, falcon_a_loss, f2d2_loss, \
    scallop_loss
from .networks import remove_mean


def divergence(net, x, t):
    """Exact divergence of a velocity field, as the trace of a per-sample reverse-mode Jacobian

    Args:
        * net (AtomDiT): Velocity field v(x, t)
        * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Positions
        * t (torch.Tensor of shape ()): Time

    Returns:
        * div (torch.Tensor of shape (batch_size,)): Divergence
    """
    def trace(x_i):
        jac = torch.func.jacrev(lambda z: net(z.unsqueeze(0), t.view(1)).flatten())(x_i)
        return jac.view(x_i.numel(), x_i.numel()).diagonal().sum()

    return torch.vmap(trace)(x)


class FlowMap(torch.nn.Module):
    """Transport of N(0, I) at t = 1 to the data at t = 0, made of steps x_t -> x_s with their log-determinants

    NOTE: The flow maps are mean-free: their data, prior and steps live on the centred configurations, where the
    log-density is evaluated. The velocity field of FlowMatching is the exception, with an ambient prior.
    """

    def __init__(self, net, loss_fn, mean_free=True):
        """Builds the model

        Args:
            * net (torch.nn.Module): Network
            * loss_fn (function): Maps (net, x0, x1) to the per-sample loss
            * mean_free (bool): Whether the data, the prior and the steps are centred (default is True)
        """
        super().__init__()
        self.net = net
        self.loss_fn = loss_fn
        self.mean_free = mean_free

    def time_grid(self, num_steps, device):
        """Returns the decreasing grid of times from the prior to the data"""
        raise NotImplementedError('time_grid is not implemented.')

    def step(self, x, t, s, return_log_det=False):
        """Maps x from time t to time s, with the log-determinant of the Jacobian if return_log_det"""
        raise NotImplementedError('step is not implemented.')

    def center(self, x):
        """Removes the centroid of x if the map is mean-free"""
        return remove_mean(x) if self.mean_free else x

    def loss(self, x0):
        """Per-sample loss of the data x0 of shape (batch_size, num_atoms, 3) against fresh prior draws"""
        return self.loss_fn(self.net, self.center(x0), self.center(torch.randn_like(x0)))

    def forward(self, x0):
        """Alias of loss, so that DistributedDataParallel sees the training computation"""
        return self.loss(x0)

    def log_prob_prior(self, x1):
        """Log-density of N(0, I), restricted to the centred configurations if the map is mean-free"""
        dim = x1[0].numel() - (x1.shape[-1] if self.mean_free else 0)
        return -0.5 * squared_norm(x1) - 0.5 * dim * math.log(2.0 * math.pi)

    @torch.no_grad()
    def sample(self, num_samples, num_steps, return_log_prob=False):
        """Maps prior draws to the data with num_steps steps

        Args:
            * num_samples (int): Number of samples
            * num_steps (int): Number of steps
            * return_log_prob (bool): Whether to return the log-density (default is False)

        Returns:
            * x0 (torch.Tensor of shape (num_samples, num_atoms, 3)): Samples
            if return_log_prob:
                * log_prob (torch.Tensor of shape (num_samples,)): Log-density, in fp32
        """
        # Draw the prior
        device = next(self.net.parameters()).device
        x = self.center(torch.randn((num_samples, self.net.num_atoms, 3), device=device))
        log_prob = self.log_prob_prior(x)
        # Run the steps
        ts = self.time_grid(num_steps, device)
        for t, s in zip(ts[:-1], ts[1:]):
            if return_log_prob:
                x, log_det = self.step(x, t, s, return_log_det=True)
                log_prob = log_prob - log_det
            else:
                x = self.step(x, t, s)
        # Return the samples
        if return_log_prob:
            return x, log_prob
        return x

    @torch.no_grad()
    def log_prob(self, x0, num_steps):
        """Log-density of data points, mapped to the prior by the steps of the reversed grid

        Args:
            * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Data points
            * num_steps (int): Number of steps

        Returns:
            * log_prob (torch.Tensor of shape (batch_size,)): Log-density, in fp32
        """
        x, log_prob = self.center(x0), torch.zeros(x0.shape[0], device=x0.device)
        ts = self.time_grid(num_steps, x0.device).flip(0)
        for t, s in zip(ts[:-1], ts[1:]):
            x, log_det = self.step(x, t, s, return_log_det=True)
            log_prob = log_prob + log_det
        return log_prob + self.log_prob_prior(x)


class FlowMatching(FlowMap):
    """Velocity field trained by antithetic flow matching, integrated by dopri5 with the exact divergence"""

    def __init__(self, net, rtol=1e-4, atol=1e-4, t_min=1e-5):
        """Builds the model

        Args:
            * net (AtomDiT): Velocity field
            * rtol (float): Relative tolerance of the solver (default is 1e-4)
            * atol (float): Absolute tolerance of the solver (default is 1e-4)
            * t_min (float): Time of the data end of the integration (default is 1e-5)
        """
        super().__init__(net, flow_matching_loss, mean_free=False)
        self.rtol = rtol
        self.atol = atol
        self.t_min = t_min

    def time_grid(self, num_steps, device):
        """Returns the two ends [1, t_min] of the integration, num_steps being unused by the adaptive solver"""
        return torch.tensor([1.0, self.t_min], device=device)

    def step(self, x, t, s, return_log_det=False):
        """Integrates the probability-flow ODE from t to s, the log-determinant being the integral of the divergence"""
        ts = torch.stack([t, s])
        if not return_log_det:
            return odeint(lambda t_, x_: self.net(x_, t_.expand(x_.shape[0])), x, ts, rtol=self.rtol, atol=self.atol,
                          method='dopri5')[-1]

        def dynamics(t_, state):
            return self.net(state[0], t_.expand(x.shape[0])), divergence(self.net, state[0], t_)

        xs, log_dets = odeint(dynamics, (x, torch.zeros(x.shape[0], device=x.device)), ts, rtol=self.rtol,
                              atol=self.atol, method='dopri5')
        return xs[-1], log_dets[-1]


class SingleHeadFlowMap(FlowMap):
    """Single-head flow map on FALCON's grid, whose log-determinants are computed from the exact Jacobian of every step"""

    def time_grid(self, num_steps, device):
        """Returns FALCON's grid, the Karras spacing of [1e-3, 1] with rho = 7 mapped affinely onto [TMIN, 1 - TMIN]"""
        sigma = EDMNoiser(sigma_min=1e-3, sigma_max=1.0).time_steps(num_steps + 1)[1:].to(device)
        return (TMIN + (1.0 - 2.0 * TMIN) * (sigma - 1e-3) / (1.0 - 1e-3)).flip(0)

    def step(self, x, t, s, return_log_det=False):
        """Steps to x_s = x_t + (s - t) u(x_t, t, s), with the log-determinant of the dense Jacobian in fp32"""
        t_, s_ = t.expand(x.shape[0]), s.expand(x.shape[0])
        xs = x + (s - t) * self.net(x, t_, s_).float()
        if not return_log_det:
            return xs

        def step_fn(x_i, t_i, s_i):
            x_i = x_i.view(1, *x.shape[1:])
            return (x_i + (s_i - t_i) * self.net(x_i, t_i.view(1), s_i.view(1))).flatten()

        jac = torch.vmap(torch.func.jacrev(step_fn))(x.flatten(1), t_, s_)
        return xs, torch.linalg.slogdet(jac.float())[1]


class DualHeadFlowMap(FlowMap):
    """Dual-head flow map on the uniform grid, whose log-determinants are read off the divergence head"""

    def time_grid(self, num_steps, device):
        """Returns the uniform grid from 1 - TMIN to TMIN"""
        return torch.linspace(1.0 - TMIN, TMIN, num_steps + 1, device=device)

    def step(self, x, t, s, return_log_det=False):
        """Steps to x_s = x_t + (s - t) u(x_t, t, s), the log-determinant being (t - s) times the summed divergence head"""
        t_, s_ = t.expand(x.shape[0]), s.expand(x.shape[0])
        if not return_log_det:
            return x + (s - t) * self.net(x, t_, s_).float()
        u, d = self.net(x, t_, s_, return_divergence=True)
        return x + (s - t) * u.float(), (t - s) * d.float().flatten(1).sum(dim=1)

    def invert_step(self, xs, t, s, num_iters=32, newton_iters=16, tol=1e-6):
        """Solves x_s = x_t + (s - t) u(x_t, t, s) for x_t, by fixed-point iterations and then Newton steps

        NOTE: Where the fixed point ends with a larger residual than x_s itself, it restarts from x_s. Every Newton
        step is halved per sample until the residual decreases.

        Args:
            * xs (torch.Tensor of shape (batch_size, num_atoms, 3)): Points at time s
            * t (torch.Tensor of shape ()): Earlier time, closer to the prior
            * s (torch.Tensor of shape ()): Later time, closer to the data
            * num_iters (int): Maximum number of fixed-point iterations (default is 32)
            * newton_iters (int): Maximum number of Newton steps (default is 16)
            * tol (float): Tolerance on the residual (default is 1e-6)

        Returns:
            * xt (torch.Tensor of the same shape as xs): Points at time t
        """
        # Run the fixed point
        t_, s_ = t.expand(xs.shape[0]), s.expand(xs.shape[0])
        xt = xs
        for _ in range(num_iters):
            xt_next = xs - (s - t) * self.net(xt, t_, s_).float()
            delta = (xt_next - xt).abs().max()
            xt = xt_next
            if delta < tol:
                break
        # Restart from x_s where the fixed point is worse
        res, res_id = self.step(xt, t, s) - xs, self.step(xs, t, s) - xs
        better = (squared_norm(res) <= squared_norm(res_id)).view(-1, 1, 1)
        xt, res = torch.where(better, xt, xs), torch.where(better, res, res_id)

        # Refine with Newton steps on the dense Jacobian of the step
        def residual_fn(x_i, xs_i, t_i, s_i):
            x_i = x_i.view(1, *xs.shape[1:])
            return (x_i + (s_i - t_i) * self.net(x_i, t_i.view(1), s_i.view(1))).flatten() - xs_i

        jac_fn = torch.vmap(torch.func.jacrev(residual_fn))
        eye = torch.eye(xs[0].numel(), device=xs.device)
        for _ in range(newton_iters):
            if res.abs().max() < tol:
                break
            jac = jac_fn(xt.flatten(1), xs.flatten(1), t_, s_).float()
            delta = torch.linalg.solve(jac + 1e-8 * eye, res.float().flatten(1).unsqueeze(-1)).view_as(xt)
            # Backtrack every sample until its residual decreases
            norm, scale = squared_norm(res), torch.ones(xs.shape[0], device=xs.device)
            xt_new, res_new = xt, res
            for _ in range(10):
                candidate = xt - scale.view(-1, 1, 1) * delta
                res_candidate = self.step(candidate, t, s) - xs
                improved = squared_norm(res_candidate) < norm
                xt_new = torch.where(improved.view(-1, 1, 1), candidate, xt_new)
                res_new = torch.where(improved.view(-1, 1, 1), res_candidate, res_new)
                if improved.all():
                    break
                scale = torch.where(improved, scale, 0.5 * scale)
            xt, res = xt_new, res_new
        return xt

    @torch.no_grad()
    def log_prob(self, x0, num_steps):
        """Log-density of data points, by inverting the steps one by one and replaying the divergence head

        Args:
            * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Data points
            * num_steps (int): Number of steps

        Returns:
            * log_prob (torch.Tensor of shape (batch_size,)): Log-density, in fp32
        """
        x, log_prob = self.center(x0), torch.zeros(x0.shape[0], device=x0.device)
        ts = self.time_grid(num_steps, x0.device)
        for t, s in zip(ts[:-1].flip(0), ts[1:].flip(0)):
            x = self.invert_step(x, t, s)
            log_prob = log_prob - self.step(x, t, s, return_log_det=True)[1]
        return log_prob + self.log_prob_prior(x)


class FALCON(SingleHeadFlowMap):
    """FALCON (Rehman et al., 2025), warm-started by ESD"""

    def __init__(self, net, teacher=None, pretrain=False):
        """Builds the model

        Args:
            * net (FlowMapDiT): Single-head network
            * teacher (AtomDiT): Frozen velocity field, needed for training only (default is None)
            * pretrain (bool): Whether to train with the ESD loss instead (default is False)
        """
        super().__init__(net, partial(esd_loss if pretrain else falcon_loss, teacher=teacher))


class FALCON_A(SingleHeadFlowMap):
    """FALCON-A (Rehman et al., 2025), warm-started by ESD"""

    def __init__(self, net, teacher=None, pretrain=False):
        """Builds the model

        Args:
            * net (FlowMapDiT): Single-head network
            * teacher (AtomDiT): Frozen velocity field, needed for training only (default is None)
            * pretrain (bool): Whether to train with the ESD loss instead (default is False)
        """
        super().__init__(net, partial(esd_loss if pretrain else falcon_a_loss, teacher=teacher))


class F2D2(DualHeadFlowMap):
    """F2D2 (Ai et al., 2026), warm-started by LSD"""

    def __init__(self, net, teacher=None, pretrain=False):
        """Builds the model

        Args:
            * net (DualHeadFlowMapDiT): Dual-head network
            * teacher (AtomDiT): Frozen velocity field, needed for training only (default is None)
            * pretrain (bool): Whether to train the velocity head alone with the LSD loss instead (default is False)
        """
        super().__init__(net, partial(lsd_loss if pretrain else f2d2_loss, teacher=teacher))


class SCALLOP(DualHeadFlowMap):
    """SCALLOP (Ouyang et al., 2026), warm-started by LSD"""

    def __init__(self, net, teacher=None, pretrain=False):
        """Builds the model

        Args:
            * net (DualHeadFlowMapDiT): Dual-head network
            * teacher (AtomDiT): Frozen velocity field, needed for training only (default is None)
            * pretrain (bool): Whether to train the velocity head alone with the LSD loss instead (default is False)
        """
        super().__init__(net, partial(lsd_loss if pretrain else scallop_loss, teacher=teacher))
