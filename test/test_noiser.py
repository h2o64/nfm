# Test the DDPM kernel of the noisers against the conditional of the Gaussian pair (X_s, X_t) given X_0

# Libraries
import torch
from nfm.diffusion.noiser import VPNoiser, EDMNoiser, LinearNoiser


def test_ddpm_kernel():
    """The DDPM kernel is the Gaussian conditional of X_s given X_t and X_0"""
    torch.manual_seed(0)
    x0, xt = torch.randn(4, 5, 3), torch.randn(4, 5, 3)
    for noiser, t, s in [(VPNoiser(), 0.7, 0.3), (EDMNoiser(), 8.0, 0.5), (LinearNoiser(), 0.6, 0.2)]:
        t, s = torch.tensor(t), torch.tensor(s)
        alpha_t, sigma_t = noiser.schedule(t)
        alpha_s, sigma_s = noiser.schedule(s)
        # Covariance of X_s and X_t given X_0, with X_t = alpha_t / alpha_s X_s + noise
        cov = alpha_t / alpha_s * torch.square(sigma_s)
        mean_ref = alpha_s * x0 + cov / torch.square(sigma_t) * (xt - alpha_t * x0)
        std_ref = torch.sqrt(torch.square(sigma_s) - torch.square(cov) / torch.square(sigma_t))
        mean, std = noiser.ddpm_kernel(x0, xt, t, s)
        torch.testing.assert_close(mean, mean_ref)
        torch.testing.assert_close(std, std_ref)
