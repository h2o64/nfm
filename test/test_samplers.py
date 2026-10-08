# Test NF2M-IS and NF2M-MIS on a Gaussian target with an overdispersed Gaussian posterior as the flow

# Libraries
import pytest
import torch
from nfm.diffusion.model import FlowPosteriorModel
from nfm.diffusion.noiser import EDMNoiser


class Gaussian:
    """Isotropic Gaussian N(mu, s^2 I)"""

    def __init__(self, mu, s):
        self.mu = mu
        self.s = s

    def log_prob(self, x):
        """Evaluates the log-density up to a constant"""
        return -0.5 * torch.square(x - self.mu).flatten(1).sum(1) / self.s ** 2

    def log_prob_and_grad(self, x):
        """Evaluates the log-density up to a constant and its gradient"""
        return self.log_prob(x), -(x - self.mu) / self.s ** 2


class GaussianPosterior(torch.nn.Module):
    """Posterior of N(mu, s^2 I) under the VE noising, with its std inflated by 1.5"""

    def __init__(self, noiser, mu, s):
        super().__init__()
        self.noiser = noiser
        self.mu = mu
        self.s = s

    def condition(self, xt, t):
        """Mean and std of the posterior at every row of xt"""
        var = torch.square(self.noiser.schedule(t)[1]).view(-1, 1, 1)
        mean = (self.s ** 2 * xt + var * self.mu) / (self.s ** 2 + var)
        return {'mean': mean, 'std': 1.5 * torch.sqrt(self.s ** 2 * var / (self.s ** 2 + var))}

    def log_prob(self, x0, cond, idx=None):
        """Evaluates the log-density, row b using row idx[b] of the cache"""
        mean, std = (cond['mean'], cond['std']) if idx is None else (cond['mean'][idx], cond['std'][idx])
        return -0.5 * torch.square((x0 - mean) / std).flatten(1).sum(1) - x0[0].numel() * torch.log(std.flatten())

    def sample(self, eps, cond, idx=None):
        """Maps the base noise to samples and returns their log-density"""
        mean, std = (cond['mean'], cond['std']) if idx is None else (cond['mean'][idx], cond['std'][idx])
        x0 = mean + std * eps
        return x0, self.log_prob(x0, cond, idx)


@pytest.mark.parametrize('sampler', ['is', 'mis'])
def test_sampler(sampler):
    """The centred samples have the mean and the variance of the centred target"""
    torch.manual_seed(0)
    num_samples, num_atoms, s = 2000, 4, 0.5
    mu = torch.randn(num_atoms, 3)
    mu = mu - mu.mean(0)
    noiser, target = EDMNoiser(), Gaussian(mu, s)
    model = FlowPosteriorModel(noiser, GaussianPosterior(noiser, mu, s))
    # Run the levels
    ts = noiser.time_steps(6)
    x, omega = model.sample_transition_seqis(noiser.sample_prior((1, num_atoms, 3)), ts[-1], ts[-2], target,
                                             8 * num_samples, num_samples=num_samples, maexl_steps=20,
                                             maexl_omega=torch.full((num_samples, 1, 1), 0.05))
    for k in range(5, 0, -1):
        if sampler == 'is':
            x, omega = model.sample_transition_seqis(x, ts[k], ts[k - 1], target, 8, block_size=8 * 500,
                                                     maexl_steps=20, maexl_omega=omega)
        else:
            x, omega = model.sample_transition_seqmis(x, ts[k], ts[k - 1], target, 2, 4, block_size=8 * 500,
                                                      maexl_steps=20, maexl_omega=omega)
    # Compare the centred moments
    x = x - x.mean(1, keepdim=True)
    torch.testing.assert_close(x.mean(0), mu, atol=0.05, rtol=0.0)
    torch.testing.assert_close(x.var(0).mean(), torch.tensor(s ** 2 * (1.0 - 1.0 / num_atoms)), atol=0.02, rtol=0.0)
