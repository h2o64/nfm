# Per-chain step-size adaptations toward a target acceptance

# Libraries
import torch


def geometric_step_size(step_size, accept_prob, target_accept=0.574, lr_up=0.1, lr_down=0.5):
    """Asymmetric geometric update, quick to shrink a chain that rejects and slow to grow one that accepts

    Args:
        * step_size (torch.Tensor of shape (batch_size, *data_shape_ones)): Step sizes
        * accept_prob (torch.Tensor of shape (batch_size,)): Metropolis-Hastings acceptance probabilities
        * target_accept (float): Target acceptance (default is 0.574)
        * lr_up (float): Gain when the acceptance is above the target (default is 0.1)
        * lr_down (float): Gain when the acceptance is below the target (default is 0.5)

    Returns:
        * step_size (torch.Tensor of the same shape as step_size): Updated step sizes
    """
    delta = (accept_prob - target_accept).view(step_size.shape)
    lr = torch.where(delta > 0, lr_up, lr_down)
    return torch.clamp(step_size * torch.exp(lr * delta), min=1e-30)


def robbins_monro_step_size(step_size, accept_prob, iteration, target_accept=0.574, lr=0.05, t0=10.0, kappa=0.75):
    """Robbins-Monro update with the diminishing gain lr / (iteration + t0)^kappa

    Args:
        * step_size (torch.Tensor of shape (batch_size, *data_shape_ones)): Step sizes
        * accept_prob (torch.Tensor of shape (batch_size,)): Metropolis-Hastings acceptance probabilities
        * iteration (int): Iteration counter
        * target_accept (float): Target acceptance (default is 0.574)
        * lr (float): Initial gain (default is 0.05)
        * t0 (float): Offset of the counter (default is 10.0)
        * kappa (float): Decay exponent of the gain (default is 0.75)

    Returns:
        * step_size (torch.Tensor of the same shape as step_size): Updated step sizes
    """
    delta = (accept_prob - target_accept).view(step_size.shape)
    return torch.clamp(step_size * torch.exp(lr / (iteration + t0) ** kappa * delta), min=1e-30)
