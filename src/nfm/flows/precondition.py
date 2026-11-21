# Conditional density q(x_0 | x_t) of a flow fed with the preconditioned (x_t, t)

# Libraries
import torch
from .common import num_dims, standard_normal_log_prob


class PrecondFlow(torch.nn.Module):
    """Conditional normalizing flow q(x_0 | x_t) with a standard normal base and preconditioned inputs

    The flow sees (x_t - alpha_t mean_data) / sqrt(sigma_t^2 + alpha_t^2 sigma_data^2) and a quarter of the
    log-SNR of t, while x_0 is standardized by (mean_data, sigma_data).
    """

    def __init__(self, flow, noiser, num_atoms, sigma_data=1.0):
        """Builds the conditional density

        Args:
            * flow (torch.nn.Module): Conditional flow with condition, forward and reverse
            * noiser (Noiser): Noising process
            * num_atoms (int): Number of atoms, 1 for a mean shared by the atoms of every peptide
            * sigma_data (float): Standard deviation of the data (default is 1.0)
        """
        # Call the parent constructor
        super().__init__()
        self.flow = flow
        self.noiser = noiser
        # Register everything to the buffer
        self.register_buffer('sigma_data', torch.tensor(sigma_data))
        self.register_buffer('mean_data', torch.zeros((num_atoms, 3)))

    def condition(self, xt, t, **peptide):
        """Conditioning cache of x_t of shape (n, num_atoms, 3) at the times t of shape (n,), given the identity of
        the peptide for the transferable flows"""
        t = t.view(-1, *((1,) * (xt.ndim - 1)))
        noise_input, _, alpha_in, beta_in, _, _ = self.noiser.denoiser_precond_params(t, self.mean_data, self.sigma_data)
        return self.flow.condition((xt - beta_in) / alpha_in, noise_input.flatten(), **peptide)

    def log_prob(self, x0, cond, idx=None, mask=None):
        """Evaluates log q(x_0 | x_t) of x0 of shape (batch_size, num_atoms, 3), row b using row idx[b] of cond

        Args:
            * x0 (torch.Tensor of shape (batch_size, num_atoms, 3)): Clean samples
            * cond (dict): Conditioning cache
            * idx (torch.Tensor of shape (batch_size,)): Row of cond of every sample (default is None, row b)
            * mask (torch.Tensor of shape (batch_size, num_atoms)): Real atoms of padded peptides (default is None)

        Returns:
            * log_prob (torch.Tensor of shape (batch_size,)): Log-density
        """
        z, log_det = self.flow((x0 - self.mean_data) / self.sigma_data, cond, idx)
        return standard_normal_log_prob(z, mask) + log_det - num_dims(x0, mask) * torch.log(self.sigma_data)

    def sample(self, eps, cond, idx=None):
        """Maps the base noise eps of shape (batch_size, num_atoms, 3) to x_0 and returns its log-density"""
        x, log_det = self.flow.reverse(eps, cond, idx)
        log_prob = standard_normal_log_prob(eps) - log_det - eps[0].numel() * torch.log(self.sigma_data)
        return x * self.sigma_data + self.mean_data, log_prob
