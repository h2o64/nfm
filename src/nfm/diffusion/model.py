# Denoising posterior q(x_0 | x_t) given by a conditional normalizing flow, and its denoising transitions

# Libraries
import torch
from ..flows.common import num_dims
from ..mcmc.maexl import maexl


def com_log_weight(x0):
    """Centre-of-mass correction of the importance weights: log N(c_0; 0, I / num_atoms) up to a constant

    NOTE: The flows are trained on data whose centroid is augmented with N(0, I / num_atoms). Multiplying the
    numerator of the weights, which holds the Boltzmann density and the full Gaussian likelihood of x_t, by
    this centroid density gives the lifted posterior of the paper's centre-of-mass appendix.

    Args:
        * x0 (torch.Tensor of shape (*batch_shape, num_atoms, 3)): Clean samples

    Returns:
        * log_weight (torch.Tensor of shape batch_shape): Correction of the log-weights
    """
    return -0.5 * x0.shape[-2] * torch.square(x0.mean(dim=-2)).sum(dim=-1)


def normalize_weights(log_w):
    """Normalizes the log-weights of every row, uniformly on the rows whose weights are all zero

    Args:
        * log_w (torch.Tensor of shape (n_rows, num_candidates)): Log-weights

    Returns:
        * weights (torch.Tensor of shape (n_rows, num_candidates)): Normalized weights
    """
    return torch.softmax(torch.where(torch.isneginf(log_w).all(dim=1, keepdim=True), 0.0, log_w), dim=1)


class FlowPosteriorModel(torch.nn.Module):
    """Denoising posterior q(x_0 | x_t) parametrized by a conditional normalizing flow"""

    def __init__(self, noiser, flow):
        """Builds the model

        Args:
            * noiser (Noiser): Noising process
            * flow (PrecondFlow): Conditional density with condition, log_prob and sample
        """
        super().__init__()
        self.noiser = noiser
        self.flow = flow

    def compute_loss(self, x0, **peptide):
        """Negative log-likelihood per dimension of x_0 under q(. | x_t), with t ~ sample_t and x_t ~ p_{t|0}(. | x_0)

        Args:
            * x0 (torch.Tensor of shape (batch_size, *data_shape)): Clean samples
            * peptide (dict): For the transferable flows, the encodings and the permutations of the padded peptides,
                and the mask of shape (batch_size, num_atoms) of their real atoms, which alone count as dimensions

        Returns:
            * loss (torch.Tensor of shape (batch_size,)): Loss
        """
        t = self.noiser.sample_t(x0.shape[0])
        xt = self.noiser.noise(x0, t.view(-1, *((1,) * (x0.ndim - 1))))
        mask = peptide.get('mask')
        return -self.flow.log_prob(x0, self.flow.condition(xt, t, **peptide), mask=mask) / num_dims(x0, mask)

    def forward(self, x0, **peptide):
        """Alias of compute_loss, so that DistributedDataParallel sees the training computation"""
        return self.compute_loss(x0, **peptide)

    def log_prob(self, x0, xt, t, idx=None, cond=None):
        """Evaluates log q(x_0 | x_t)

        Args:
            * x0 (torch.Tensor of shape (batch_size, *data_shape)): Clean samples
            * xt (torch.Tensor of shape (n_rows, *data_shape)): Noisy samples
            * t (torch.Tensor of shape ()): Time
            * idx (torch.Tensor of shape (batch_size,)): Row of xt conditioning each x0 (default is None, one per row)
            * cond (dict): Conditioning cache of xt (default is None, built here)

        Returns:
            * log_prob (torch.Tensor of shape (batch_size,)): Log-density
        """
        if cond is None:
            cond = self.flow.condition(xt, t.expand(xt.shape[0]))
        return self.flow.log_prob(x0, cond, idx)

    def sample(self, xt, t, idx=None, cond=None, eps=None, return_log_prob=False):
        """Samples x_0 ~ q(. | x_t)

        Args:
            * xt (torch.Tensor of shape (n_rows, *data_shape)): Noisy samples
            * t (torch.Tensor of shape ()): Time
            * idx (torch.Tensor of shape (batch_size,)): Row of xt conditioning each sample (default is None, one per row)
            * cond (dict): Conditioning cache of xt (default is None, built here)
            * eps (torch.Tensor of shape (batch_size, *data_shape)): Base noise (default is None, drawn here)
            * return_log_prob (bool): Whether to return the log-density (default is False)

        Returns:
            * x0 (torch.Tensor of shape (batch_size, *data_shape)): Samples
            if return_log_prob:
                * log_prob (torch.Tensor of shape (batch_size,)): Log-density
        """
        if cond is None:
            cond = self.flow.condition(xt, t.expand(xt.shape[0]))
        if eps is None:
            batch_size = xt.shape[0] if idx is None else idx.shape[0]
            eps = torch.randn((batch_size, *xt.shape[1:]), device=xt.device)
        x0, log_prob = self.flow.sample(eps, cond, idx)
        if return_log_prob:
            return x0, log_prob
        return x0

    def log_posterior(self, x0, xt, t, target):
        """Numerator of the importance weights: Boltzmann density, Gaussian likelihood of x_t and centroid correction

        Args:
            * x0 (torch.Tensor of shape (n_rows, num_candidates, *data_shape)): Candidates
            * xt (torch.Tensor of shape (n_rows, *data_shape)): Noisy samples
            * t (torch.Tensor of shape ()): Time
            * target (object): Boltzmann target with a log_prob method

        Returns:
            * log_posterior (torch.Tensor of shape (n_rows, num_candidates)): Unnormalized log-posterior
        """
        alpha, sigma = self.noiser.schedule(t)
        log_target = target.log_prob(x0.flatten(0, 1)).view(x0.shape[:2])
        log_likelihood = -0.5 * torch.square(xt[:, None] - alpha * x0).flatten(2).sum(2) / torch.square(sigma)
        return log_target + log_likelihood + com_log_weight(x0)

    def weigh_candidates(self, xt, t, target, num_candidates, block_size=None):
        """Draws num_candidates x_0 ~ q(. | x_t) per row and weighs them by the lifted posterior over q

        NOTE: The rows are processed by blocks of block_size candidates, so that the conditioning cache of the flow
        only spans one block. The base noise of every block is drawn at once, so that the block size leaves the
        random stream unchanged.

        Args:
            * xt (torch.Tensor of shape (n_rows, *data_shape)): Noisy samples
            * t (torch.Tensor of shape ()): Time
            * target (object): Boltzmann target with a log_prob method
            * num_candidates (int): Number of candidates per row
            * block_size (int): Number of candidates per block of rows (default is None, a single block)

        Returns:
            * x0 (torch.Tensor of shape (n_rows, num_candidates, *data_shape)): Candidates
            * log_w (torch.Tensor of shape (n_rows, num_candidates)): Log-weights
        """
        rows_per_block = xt.shape[0] if block_size is None else max(block_size // num_candidates, 1)
        eps = torch.randn((xt.shape[0], num_candidates, *xt.shape[1:]), device=xt.device)
        x0, log_w = [], []
        for xt_block, eps_block in zip(xt.split(rows_per_block), eps.split(rows_per_block)):
            idx = torch.arange(xt_block.shape[0], device=xt.device).repeat_interleave(num_candidates)
            x0_block, log_q = self.sample(xt_block, t, idx=idx, eps=eps_block.flatten(0, 1), return_log_prob=True)
            x0.append(x0_block.view_as(eps_block))
            log_w.append(self.log_posterior(x0[-1], xt_block, t, target) - log_q.view(eps_block.shape[:2]))
        return torch.cat(x0), torch.cat(log_w)

    def step(self, x0, xt, t, s, target, maexl_steps, maexl_omega):
        """Refines the selected x_0 with MAExL at time t, then samples the DDPM kernel to time s"""
        if maexl_steps > 0:
            alpha, sigma = self.noiser.schedule(t)
            x0, maexl_omega = maexl(x0, xt, alpha, sigma, target, maexl_omega, maexl_steps)
        mean, std = self.noiser.ddpm_kernel(x0, xt, t, s)
        return mean + std * torch.randn_like(mean), maexl_omega

    @torch.no_grad()
    def sample_transition_ddpm(self, xt, t, s):
        """Samples x_s ~ p_{s|t,0}(. | x_t, x_0) with a single x_0 ~ q(. | x_t)

        Args:
            * xt (torch.Tensor of shape (n_rows, *data_shape)): Current states
            * t (torch.Tensor of shape ()): Current time
            * s (torch.Tensor of shape ()): Next time

        Returns:
            * xs (torch.Tensor of shape (n_rows, *data_shape)): Next states
        """
        mean, std = self.noiser.ddpm_kernel(self.sample(xt, t), xt, t, s)
        return mean + std * torch.randn_like(mean)

    @torch.no_grad()
    def sample_transition_seqis(self, xt, t, s, target, num_candidates, num_samples=1, block_size=None, maexl_steps=0,
                                maexl_omega=None):
        """Step of NF2M-IS from time t to time s

        Each row draws num_candidates x_0 ~ q(. | x_t), weighs them by the lifted posterior over q and selects
        num_samples of them, which are refined with MAExL and propagated by the DDPM kernel. With a single row and
        num_samples = N, this is the first step shared by the N trajectories.

        Args:
            * xt (torch.Tensor of shape (n_rows, *data_shape)): Current states
            * t (torch.Tensor of shape ()): Current time
            * s (torch.Tensor of shape ()): Next time
            * target (object): Boltzmann target with log_prob and log_prob_and_grad methods
            * num_candidates (int): Number of candidates per row
            * num_samples (int): Number of next states per row (default is 1)
            * block_size (int): Number of candidates drawn per block of rows (default is None, a single block)
            * maexl_steps (int): Number of MAExL steps (default is 0)
            * maexl_omega (torch.Tensor of shape (n_rows * num_samples, *data_shape_ones)): MAExL noise scales of the
                selected candidates (default is None)

        Returns:
            * xs (torch.Tensor of shape (n_rows * num_samples, *data_shape)): Next states
            * maexl_omega (torch.Tensor of shape (n_rows * num_samples, *data_shape_ones)): Adapted MAExL noise scales
        """
        rows = torch.arange(xt.shape[0], device=xt.device)
        # Draw and weigh the candidates
        x0, log_w = self.weigh_candidates(xt, t, target, num_candidates, block_size)
        # Select them
        sel = torch.multinomial(normalize_weights(log_w), num_samples, replacement=True)
        x0 = x0[rows[:, None], sel].flatten(0, 1)
        return self.step(x0, xt.repeat_interleave(num_samples, dim=0), t, s, target, maexl_steps, maexl_omega)

    @torch.no_grad()
    def sample_transition_seqmis(self, xt, t, s, target, num_candidates, num_components, block_size=None,
                                 maexl_steps=0, maexl_omega=None):
        """Step of NF2M-MIS from time t to time s

        Row i proposes from the mixture of the posteriors q(. | x_t[c]) of num_components rows c, the first being
        i itself and the others drawn by posterior proximity. Every (source, occurrence) pair draws one batch of
        num_candidates shared by all the rows using it. The candidates are selected with weights proportional to
        the mixture weight times the lifted posterior over the mixture density.

        NOTE: When every component of every row is the row itself, the mixture is q(. | x_t) and the candidates are
        drawn by blocks of rows as in NF2M-IS. Otherwise, the conditioning cache of the flow spans every row.

        Args:
            * xt (torch.Tensor of shape (n_rows, *data_shape)): Current states
            * t (torch.Tensor of shape ()): Current time
            * s (torch.Tensor of shape ()): Next time
            * target (object): Boltzmann target with log_prob and log_prob_and_grad methods
            * num_candidates (int): Number of candidates per component
            * num_components (int): Number of mixture components
            * block_size (int): Number of candidates drawn per block of rows (default is None, a single block)
            * maexl_steps (int): Number of MAExL steps (default is 0)
            * maexl_omega (torch.Tensor of shape (n_rows, *data_shape_ones)): MAExL noise scales (default is None)

        Returns:
            * xs (torch.Tensor of shape (n_rows, *data_shape)): Next states
            * maexl_omega (torch.Tensor of shape (n_rows, *data_shape_ones)): Adapted MAExL noise scales
        """
        n_rows, data_shape = xt.shape[0], xt.shape[1:]
        num_total = num_components * num_candidates
        rows = torch.arange(n_rows, device=xt.device)
        # Draw the components by posterior proximity, a Gaussian KL with unit target variance
        alpha, sigma = self.noiser.schedule(t)
        alpha_sq, sigma_sq = torch.square(alpha), torch.square(sigma)
        kl = 0.5 * alpha_sq / ((alpha_sq + sigma_sq) * sigma_sq) * torch.square(torch.cdist(xt.flatten(1), xt.flatten(1)))
        comps = torch.cat([rows[:, None], torch.multinomial(torch.softmax(-kl, dim=1), num_components - 1, replacement=True)], dim=1)
        log_omega = torch.log_softmax(-kl.gather(1, comps), dim=1)
        if (comps == rows[:, None]).all():
            # Draw and weigh the candidates of the collapsed mixture by blocks of rows
            x0, log_w = self.weigh_candidates(xt, t, target, num_total, block_size)
        else:
            # Draw one batch of candidates per (source, occurrence) pair
            earlier = torch.ones((num_components, num_components), dtype=torch.bool, device=xt.device).tril(-1)
            occurrence = ((comps[:, :, None] == comps[:, None, :]) & earlier).sum(dim=2)
            keys, inverse = torch.unique((comps * num_components + occurrence).flatten(), return_inverse=True)
            cond = self.flow.condition(xt, t.expand(n_rows))
            x0, log_q_source = self.sample(xt, t, idx=(keys // num_components).repeat_interleave(num_candidates),
                                           cond=cond, return_log_prob=True)
            x0 = x0.view(-1, num_candidates, *data_shape)[inverse].view(n_rows, num_total, *data_shape)
            log_q_source = log_q_source.view(-1, num_candidates)[inverse].view(n_rows, num_total)
            # Evaluate the mixture density, the flow being called only where the component differs from the source
            sources = comps.repeat_interleave(num_candidates, dim=1)
            needs = comps[:, None, :] != sources[:, :, None]
            log_q = log_q_source[:, :, None].expand(-1, -1, num_components).clone()
            x0_pairs = x0[:, :, None].expand(-1, -1, num_components, *data_shape)[needs]
            idx_pairs = comps[:, None, :].expand(-1, num_total, -1)[needs]
            log_q[needs] = self.log_prob(x0_pairs, xt, t, idx=idx_pairs, cond=cond)
            log_w = self.log_posterior(x0, xt, t, target) - torch.logsumexp(log_omega[:, None, :] + log_q, dim=2)
        # Select the candidates with weights proportional to the mixture weight times the importance weight
        log_w = log_w + log_omega.repeat_interleave(num_candidates, dim=1)
        sel = torch.multinomial(normalize_weights(log_w), 1).squeeze(1)
        return self.step(x0[rows, sel], xt, t, s, target, maexl_steps, maexl_omega)
