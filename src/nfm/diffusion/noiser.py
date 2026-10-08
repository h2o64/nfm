# Linear Gaussian noising processes X_t = alpha_t X_0 + sigma_t Z

# Libraries
import torch


class Noiser(torch.nn.Module):
    """Linear Gaussian noising process X_t = alpha_t X_0 + sigma_t Z

    NOTE: Every time t given to the methods must broadcast against the data, i.e. be a
    scalar tensor or a tensor of shape (batch_size, *data_shape_ones).
    """

    def __init__(self, tmin, tmax):
        """Builds the noiser

        Args:
            * tmin (float): Smallest time of the inference grid
            * tmax (float): Largest time of the inference grid
        """
        # Call the parent constructor
        super().__init__()
        # Register everything to the buffer
        self.register_buffer('tmin', torch.tensor(tmin), persistent=False)
        self.register_buffer('tmax', torch.tensor(tmax), persistent=False)

    def schedule(self, t):
        """Returns alpha_t and sigma_t"""
        raise NotImplementedError('schedule is not implemented.')

    def sample_prior(self, shape):
        """Samples the terminal distribution p_T of the given shape"""
        raise NotImplementedError('sample_prior is not implemented.')

    def log_snr(self, t):
        """Evaluates the log signal-to-noise ratio 2 log(alpha_t / sigma_t)"""
        alpha, sigma = self.schedule(t)
        return 2.0 * (torch.log(alpha) - torch.log(sigma))

    def noise(self, x0, t, eps=None):
        """Samples X_t given X_0 = x0

        Args:
            * x0 (torch.Tensor of shape (batch_size, *data_shape)): Clean samples
            * t (torch.Tensor of shape (batch_size, *data_shape_ones)): Times
            * eps (torch.Tensor of the same shape as x0): Gaussian noise (default is None)

        Returns:
            * xt (torch.Tensor of the same shape as x0): Noisy samples
        """
        alpha, sigma = self.schedule(t)
        if eps is None:
            eps = torch.randn_like(x0)
        return alpha * x0 + sigma * eps

    def sample_t(self, batch_size):
        """Samples the training times, uniformly on [tmin, tmax]"""
        return self.tmin + (self.tmax - self.tmin) * torch.rand((batch_size,), device=self.tmin.device)

    def time_steps(self, num_steps):
        """Returns the increasing inference grid [0, tmin, ..., tmax] of num_steps + 1 times"""
        ts = torch.linspace(self.tmin, self.tmax, num_steps, device=self.tmin.device)
        return torch.cat([torch.zeros((1,), device=ts.device), ts])

    def ddpm_kernel(self, x0, xt, t, s):
        """Mean and std of the Gaussian bridge X_s given X_t = xt and X_0 = x0 for s < t

        Args:
            * x0 (torch.Tensor of shape (batch_size, *data_shape)): Clean samples
            * xt (torch.Tensor of shape (batch_size, *data_shape)): Noisy samples at time t
            * t (torch.Tensor): Current time
            * s (torch.Tensor): Next time

        Returns:
            * mean (torch.Tensor of shape (batch_size, *data_shape)): Mean of X_s
            * std (torch.Tensor): Standard deviation of X_s
        """
        # Get the schedules
        alpha_t, sigma_t = self.schedule(t)
        alpha_s, sigma_s = self.schedule(s)
        alpha_ts = alpha_t / alpha_s
        sigma_sq_t, sigma_sq_s = torch.square(sigma_t), torch.square(sigma_s)
        sigma_sq_ts = sigma_sq_t - torch.square(alpha_ts) * sigma_sq_s
        # Compute the parameters of the bridge
        mean = (alpha_s * sigma_sq_ts * x0 + alpha_ts * sigma_sq_s * xt) / sigma_sq_t
        std = torch.sqrt(sigma_sq_ts * sigma_sq_s / sigma_sq_t)
        return mean, std

    def time_precond(self, t):
        """Returns the time fed to the networks, a quarter of the log-SNR"""
        return 0.25 * self.log_snr(t)

    def denoiser_precond_params(self, t, mean_data, sigma_data):
        """Returns the EDM-style preconditioning of a denoiser at time t

        Args:
            * t (torch.Tensor): Time
            * mean_data (torch.Tensor of shape (*data_shape)): Mean of the data
            * sigma_data (torch.Tensor of shape ()): Standard deviation of the data

        Returns:
            * noise_input (torch.Tensor): Preconditioned time
            * alpha_skip (torch.Tensor): Skip connection scale
            * alpha_in (torch.Tensor): Input scale
            * beta_in (torch.Tensor): Input shift
            * alpha_out (torch.Tensor): Output scale
            * beta_out (torch.Tensor): Output shift
        """
        alpha_t, sigma_t = self.schedule(t)
        sigma_sq_t, sigma_sq_data = torch.square(sigma_t), torch.square(sigma_data)
        alpha_in_sq = sigma_sq_t + torch.square(alpha_t) * sigma_sq_data
        alpha_in = torch.sqrt(alpha_in_sq)
        beta_in = alpha_t * mean_data
        alpha_out = sigma_t * sigma_data / alpha_in
        beta_out = sigma_sq_t * mean_data / alpha_in_sq
        alpha_skip = alpha_t * sigma_sq_data / alpha_in_sq
        return self.time_precond(t), alpha_skip, alpha_in, beta_in, alpha_out, beta_out


class VPNoiser(Noiser):
    """Variance preserving process with a linear beta schedule"""

    def __init__(self, beta_min=0.1, beta_max=20.0, tmin=1e-3, tmax=1.0):
        """Builds the VP noiser

        Args:
            * beta_min (float): Value of beta at t = 0 (default is 0.1)
            * beta_max (float): Value of beta at t = 1 (default is 20.0)
            * tmin (float): Smallest time of the inference grid (default is 1e-3)
            * tmax (float): Largest time of the inference grid (default is 1.0)
        """
        super().__init__(tmin, tmax)
        self.beta_min = beta_min
        self.beta_max = beta_max

    def schedule(self, t):
        """Returns alpha_t and sigma_t"""
        beta_bar = self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * torch.square(t)
        return torch.exp(-0.5 * beta_bar), torch.sqrt(-torch.expm1(-beta_bar))

    def sample_prior(self, shape):
        """Samples the terminal distribution N(0, I)"""
        return torch.randn(shape, device=self.tmin.device)


class EDMNoiser(Noiser):
    """Variance exploding process of Karras et al. (2022) with alpha_t = 1 and sigma_t = t"""

    def __init__(self, sigma_min=1e-3, sigma_max=40.0, rho=7.0):
        """Builds the EDM noiser

        Args:
            * sigma_min (float): Smallest noise level of the inference grid (default is 1e-3)
            * sigma_max (float): Largest noise level of the inference grid (default is 40.0)
            * rho (float): Exponent of the inference grid (default is 7.0)
        """
        super().__init__(sigma_min, sigma_max)
        self.rho = rho

    def schedule(self, t):
        """Returns alpha_t and sigma_t"""
        return torch.ones_like(t), t

    def sample_prior(self, shape):
        """Samples the terminal distribution N(0, sigma_max^2 I)"""
        return self.tmax * torch.randn(shape, device=self.tmax.device)

    def sample_t(self, batch_size):
        """Samples the training noise levels from the EDM log-normal, log t ~ N(-1.2, 1.2^2)"""
        return torch.exp(1.2 * torch.randn((batch_size,), device=self.tmin.device) - 1.2)

    def time_steps(self, num_steps):
        """Returns the increasing Karras grid [0, sigma_min, ..., sigma_max] of num_steps + 1 times"""
        frac = torch.arange(num_steps, device=self.tmin.device) / (num_steps - 1)
        ts = torch.pow(self.tmin ** (1 / self.rho) + frac * (self.tmax ** (1 / self.rho) - self.tmin ** (1 / self.rho)),
                       self.rho)
        # Pin the endpoints, which the rho round trip moves by a few ulp
        ts[0], ts[-1] = self.tmin, self.tmax
        return torch.cat([torch.zeros((1,), device=ts.device), ts])


class LinearNoiser(Noiser):
    """Linear interpolant X_t = (1 - t) X_0 + t Z used by flow matching"""

    def __init__(self, tmin=1e-4, tmax=1.0 - 1e-4):
        """Builds the linear noiser

        Args:
            * tmin (float): Smallest time (default is 1e-4)
            * tmax (float): Largest time (default is 1 - 1e-4)
        """
        super().__init__(tmin, tmax)

    def schedule(self, t):
        """Returns alpha_t and sigma_t"""
        return 1.0 - t, t

    def sample_prior(self, shape):
        """Samples the terminal distribution N(0, I)"""
        return torch.randn(shape, device=self.tmin.device)
