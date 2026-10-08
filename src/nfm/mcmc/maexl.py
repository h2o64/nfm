# Metropolis-adjusted exponential Langevin (MAExL) targeting p(x_0) N(x_t; alpha_t x_0, sigma_t^2 I)

# Libraries
import torch
from .step_size import geometric_step_size


def maexl_step(x, log_prob_x, grad_x, xt, alpha, sigma, target, omega, rho_max=0.99):
    """Step of MAExL: the Gaussian likelihood is integrated exactly, the prior score frozen over the step

    NOTE: The proposal noise scale is min(omega, rho_max * sigma / alpha), so omega itself is never clipped.

    Args:
        * x (torch.Tensor of shape (batch_size, *data_shape)): Current states
        * log_prob_x (torch.Tensor of shape (batch_size,)): Unnormalized log-posterior at x
        * grad_x (torch.Tensor of shape (batch_size, *data_shape)): Score of the prior at x
        * xt (torch.Tensor of shape (batch_size, *data_shape)): Noisy observations
        * alpha (torch.Tensor of shape ()): Signal scale alpha_t
        * sigma (torch.Tensor of shape ()): Noise scale sigma_t
        * target (object): Prior with a log_prob_and_grad method
        * omega (torch.Tensor of shape (batch_size, *data_shape_ones)): Proposal noise scales
        * rho_max (float): Cap of the noise scale relative to sigma / alpha (default is 0.99)

    Returns:
        * x (torch.Tensor of shape (batch_size, *data_shape)): Next states
        * log_prob_x (torch.Tensor of shape (batch_size,)): Unnormalized log-posterior at x
        * grad_x (torch.Tensor of shape (batch_size, *data_shape)): Score of the prior at x
        * accept_prob (torch.Tensor of shape (batch_size,)): Acceptance probabilities
        * capped (torch.Tensor of shape (batch_size, *data_shape_ones)): Whether the cap was active
    """
    # Compute the coefficients of the exponential integrator
    eps_cap = rho_max * sigma / alpha
    capped = omega >= eps_cap
    eps = torch.clamp(omega, max=eps_cap)
    c = torch.sqrt(torch.clamp(1.0 - torch.square(alpha / sigma * eps), min=0.0))
    phi = torch.square(eps) / (1.0 + c)
    b = alpha / torch.square(sigma) * xt
    # Make a proposal
    noise = torch.randn_like(x)
    x_prop = c * x + phi * (b + grad_x) + eps * noise
    log_prior_prop, grad_prop = target.log_prob_and_grad(x_prop)
    log_prob_prop = log_prior_prop - 0.5 * torch.square(xt - alpha * x_prop).flatten(1).sum(1) / torch.square(sigma)
    # Compute the Metropolis-Hastings ratio
    forward_sq = torch.square(eps.flatten()) * torch.square(noise).flatten(1).sum(1)
    reverse_sq = torch.square(x - c * x_prop - phi * (b + grad_prop)).flatten(1).sum(1)
    log_acc = log_prob_prop - log_prob_x + (forward_sq - reverse_sq) / (2.0 * torch.square(eps.flatten()))
    accept_prob = torch.exp(torch.clamp(torch.where(torch.isfinite(log_acc), log_acc, -torch.inf), max=0.0))
    # Accept or reject
    mask = torch.rand_like(accept_prob) < accept_prob
    x = torch.where(mask.view(omega.shape), x_prop, x)
    grad_x = torch.where(mask.view(omega.shape), grad_prop, grad_x)
    log_prob_x = torch.where(mask, log_prob_prop, log_prob_x)
    return x, log_prob_x, grad_x, accept_prob, capped


def maexl(x, xt, alpha, sigma, target, omega, num_steps, target_accept=0.574):
    """Runs MAExL targeting p_{0|t}(. | x_t) with geometric adaptation of a per-chain omega

    NOTE: Upward moves of omega are frozen while the cap is active, so that the adapted value is reused once
    the cap loosens at a larger t.

    Args:
        * x (torch.Tensor of shape (batch_size, *data_shape)): Initial states
        * xt (torch.Tensor of shape (batch_size, *data_shape)): Noisy observations
        * alpha (torch.Tensor of shape ()): Signal scale alpha_t
        * sigma (torch.Tensor of shape ()): Noise scale sigma_t
        * target (object): Prior with a log_prob_and_grad method
        * omega (float or torch.Tensor of shape (batch_size, *data_shape_ones)): Initial noise scales
        * num_steps (int): Number of steps
        * target_accept (float): Target acceptance (default is 0.574)

    Returns:
        * x (torch.Tensor of shape (batch_size, *data_shape)): Final states
        * omega (torch.Tensor of shape (batch_size, *data_shape_ones)): Adapted noise scales
    """
    data_shape_ones = (1,) * (x.ndim - 1)
    omega = torch.as_tensor(omega, device=x.device).expand((x.shape[0], *data_shape_ones)).clone()
    log_prior, grad = target.log_prob_and_grad(x)
    log_prob = log_prior - 0.5 * torch.square(xt - alpha * x).flatten(1).sum(1) / torch.square(sigma)
    for _ in range(num_steps):
        x, log_prob, grad, accept_prob, capped = maexl_step(x, log_prob, grad, xt, alpha, sigma, target, omega)
        omega_next = geometric_step_size(omega, accept_prob, target_accept)
        omega = torch.where(capped & (omega_next > omega), omega, omega_next)
    return x, omega
