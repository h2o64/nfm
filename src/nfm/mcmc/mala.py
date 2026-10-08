# Metropolis-adjusted Langevin algorithm (MALA) on a fixed target

# Libraries
import torch
from .step_size import geometric_step_size


def mala_step(x, log_prob_x, grad_x, target, tau):
    """Step of MALA with the proposal x + tau * grad log p(x) + sqrt(2 tau) * noise

    Args:
        * x (torch.Tensor of shape (batch_size, *data_shape)): Current states
        * log_prob_x (torch.Tensor of shape (batch_size,)): Target log-density at x
        * grad_x (torch.Tensor of shape (batch_size, *data_shape)): Target score at x
        * target (object): Target with a log_prob_and_grad method
        * tau (torch.Tensor of shape (batch_size, *data_shape_ones)): Step sizes

    Returns:
        * x (torch.Tensor of shape (batch_size, *data_shape)): Next states
        * log_prob_x (torch.Tensor of shape (batch_size,)): Target log-density at x
        * grad_x (torch.Tensor of shape (batch_size, *data_shape)): Target score at x
        * accept_prob (torch.Tensor of shape (batch_size,)): Acceptance probabilities
    """
    # Make a proposal
    noise = torch.sqrt(2.0 * tau) * torch.randn_like(x)
    x_prop = x + tau * grad_x + noise
    log_prob_prop, grad_prop = target.log_prob_and_grad(x_prop)
    # Compute the Metropolis-Hastings ratio
    forward_sq = torch.square(noise).flatten(1).sum(1)
    reverse_sq = torch.square(x - x_prop - tau * grad_prop).flatten(1).sum(1)
    log_acc = log_prob_prop - log_prob_x + (forward_sq - reverse_sq) / (4.0 * tau.flatten())
    accept_prob = torch.exp(torch.clamp(torch.where(torch.isfinite(log_acc), log_acc, -torch.inf), max=0.0))
    # Accept or reject
    mask = torch.rand_like(accept_prob) < accept_prob
    x = torch.where(mask.view(tau.shape), x_prop, x)
    grad_x = torch.where(mask.view(tau.shape), grad_prop, grad_x)
    log_prob_x = torch.where(mask, log_prob_prop, log_prob_x)
    return x, log_prob_x, grad_x, accept_prob


def mala(x, target, tau, num_steps, target_accept=0.574):
    """Runs MALA with geometric adaptation of a per-chain step size

    Args:
        * x (torch.Tensor of shape (batch_size, *data_shape)): Initial states
        * target (object): Target with a log_prob_and_grad method
        * tau (float or torch.Tensor of shape (batch_size, *data_shape_ones)): Initial step sizes
        * num_steps (int): Number of steps
        * target_accept (float): Target acceptance (default is 0.574)

    Returns:
        * x (torch.Tensor of shape (batch_size, *data_shape)): Final states
        * tau (torch.Tensor of shape (batch_size, *data_shape_ones)): Adapted step sizes
    """
    tau = torch.as_tensor(tau, device=x.device).expand((x.shape[0], *((1,) * (x.ndim - 1)))).clone()
    log_prob, grad = target.log_prob_and_grad(x)
    for _ in range(num_steps):
        x, log_prob, grad, accept_prob = mala_step(x, log_prob, grad, target, tau)
        tau = geometric_step_size(tau, accept_prob, target_accept)
    return x, tau
