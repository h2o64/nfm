# Test MAExL on a Gaussian posterior

# Libraries
import torch
from nfm.mcmc.maexl import maexl


class Gaussian:
    """Isotropic Gaussian N(mu, s^2 I)"""

    def __init__(self, mu, s):
        self.mu = mu
        self.s = s

    def log_prob_and_grad(self, x):
        """Evaluates the log-density and its gradient"""
        return -0.5 * torch.square(x - self.mu).flatten(1).sum(1) / self.s ** 2, -(x - self.mu) / self.s ** 2


def test_maexl():
    """MAExL recovers the Gaussian posterior of a Gaussian prior and a Gaussian likelihood"""
    torch.manual_seed(0)
    mu, s, alpha, sigma = torch.randn(3, 3), 0.5, torch.tensor(0.8), torch.tensor(0.3)
    xt = torch.randn(1, 3, 3).expand(4000, -1, -1)
    # Run the chains from a poor initialization
    x, _ = maexl(torch.zeros(4000, 3, 3), xt, alpha, sigma, Gaussian(mu, s), 0.1, 300)
    precision = 1.0 / s ** 2 + alpha ** 2 / sigma ** 2
    mean = (mu / s ** 2 + alpha * xt[0] / sigma ** 2) / precision
    torch.testing.assert_close(x.mean(0), mean, atol=0.03, rtol=0.0)
    torch.testing.assert_close(x.var(0).mean(), 1.0 / precision, atol=0.01, rtol=0.0)

