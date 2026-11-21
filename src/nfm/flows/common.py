# Building blocks shared by the molecular TarFlow and StarFlow

# Libraries
import math
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transferable_samplers.nn.tarflow.adaptive_blocks import AdaptiveLayerNorm, AdaptiveLayerNormOutputScale, \
    Transition, TransitionADALN

# Pre-activation of the softplus such that a zero affine head is the identity
INV_SOFTPLUS_1 = 0.541324854612918


def efficient_attention(fn):
    """Runs fn with the memory-efficient attention kernel, flash attention failing on the large decoding batches"""
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])(fn)


def modulate(x, shift, scale):
    """AdaLN modulation"""
    return x * (1 + scale) + shift


def select(cond, idx):
    """Gathers the rows idx of every tensor of a conditioning cache (None keeps it as is)"""
    if idx is None or cond is None:
        return cond
    if isinstance(cond, torch.Tensor):
        return cond[idx]
    if isinstance(cond, dict):
        return {key: select(value, idx) for key, value in cond.items()}
    return [select(value, idx) for value in cond]


def permute(x, perm):
    """Gathers the tokens of x of shape (batch_size, num_atoms, ...) in the order perm

    Args:
        * x (torch.Tensor of shape (batch_size, num_atoms, ...)): Tokens
        * perm (torch.Tensor of shape (num_atoms,) or (batch_size, num_atoms)): Ordering, shared or per row

    Returns:
        * x (torch.Tensor of the same shape as x): Reordered tokens
    """
    if perm.ndim == 1:
        return x[:, perm]
    return torch.gather(x, 1, perm.view(*perm.shape, *((1,) * (x.ndim - 2))).expand_as(x))


def affine_head(h, soft_clip):
    """Turns the raw output of a block into the positive scale and the shift of the affine coupling

    Args:
        * h (torch.Tensor of shape (batch_size, num_tokens, 2 * in_channels)): Raw head output
        * soft_clip (float): Bound of the soft clipping

    Returns:
        * scale (torch.Tensor of shape (batch_size, num_tokens, in_channels)): Scale in fp32
        * shift (torch.Tensor of shape (batch_size, num_tokens, in_channels)): Shift in fp32
    """
    h = soft_clip * torch.tanh(h.float() / soft_clip)
    xa, xb = h.chunk(2, dim=-1)
    return F.softplus(xa + INV_SOFTPLUS_1), xb


def num_dims(x, mask=None):
    """Number of coordinates of every row of x, counting the atoms of mask of shape (batch_size, num_atoms) only"""
    return x[0].numel() if mask is None else x.shape[-1] * mask.sum(dim=1)


def standard_normal_log_prob(z, mask=None):
    """Log-density of N(0, I) summed over every non-batch dimension, or over the atoms of mask only"""
    if mask is not None:
        z = z * mask[..., None]
    return -0.5 * torch.square(z).flatten(1).sum(dim=1) - 0.5 * num_dims(z, mask) * math.log(2.0 * math.pi)


def rope_angles(num_tokens, head_dim, device):
    """Rotary angles of the positions 0, ..., num_tokens - 1, each frequency repeated for its pair of channels"""
    freqs = torch.pow(10000.0, -torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    return (torch.arange(num_tokens, device=device).float()[:, None] * freqs).repeat_interleave(2, dim=-1)


def rotate(x, angles):
    """Rotates the consecutive pairs of channels of x of shape (..., num_tokens, head_dim) by the angles"""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    return (x * angles.cos() + torch.stack([-x2, x1], dim=-1).flatten(-2) * angles.sin()).type_as(x)


def prefix_mask(num_tokens, prefix_len, device):
    """Boolean mask letting a causal sequence see every token of a prefix"""
    mask = torch.ones((num_tokens, prefix_len + num_tokens), dtype=torch.bool, device=device)
    mask[:, prefix_len:] = torch.tril(mask[:, prefix_len:])
    return mask


class KVCache:
    """Preallocated keys and values of one self-attention layer for autoregressive decoding"""

    def __init__(self, length):
        """Builds an empty cache, allocated at the first call with the shape and dtype of the keys

        Args:
            * length (int): Maximum number of cached tokens
        """
        self.length = length
        self.pos = 0

    def __call__(self, k, v):
        """Appends the new keys and values and returns all of them"""
        if self.pos == 0:
            self.k = k.new_empty((k.shape[0], k.shape[1], self.length, k.shape[3]))
            self.v = torch.empty_like(self.k)
        end = self.pos + k.shape[2]
        self.k[:, :, self.pos:end] = k
        self.v[:, :, self.pos:end] = v
        self.pos = end
        return self.k[:, :, :end], self.v[:, :, :end]


class TimestepEmbedder(torch.nn.Module):
    """Sinusoidal time embedding followed by a two-layer MLP (DiT)"""

    def __init__(self, channels):
        """Builds the embedder of 256 sinusoidal features

        Args:
            * channels (int): Output dimension
        """
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(256, channels),
            torch.nn.SiLU(),
            torch.nn.Linear(channels, channels),
        )

    def forward(self, t):
        """Embeds the times t of shape (batch_size,)"""
        freqs = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32, device=t.device) / 128)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class SelfAttention(torch.nn.Module):
    """Causal multi-head self-attention, with an optional input LayerNorm and RMS-normalized queries and keys"""

    def __init__(self, channels, head_dim, norm=False, qk_norm=False):
        """Builds the layer

        Args:
            * channels (int): Width
            * head_dim (int): Dimension of a head
            * norm (bool): Whether to normalize the input (default is False)
            * qk_norm (bool): Whether to normalize the queries and the keys of every head (default is False)
        """
        super().__init__()
        if norm:
            self.norm = torch.nn.LayerNorm(channels)
        self.qkv = torch.nn.Linear(channels, 3 * channels)
        self.proj = torch.nn.Linear(channels, channels)
        if qk_norm:
            self.query_norm = RMSNorm(head_dim)
            self.key_norm = RMSNorm(head_dim)
        self.num_heads = channels // head_dim

    def qkv_heads(self, x):
        """Returns the queries, keys and values of shape (batch_size, num_heads, num_tokens, head_dim)"""
        if hasattr(self, 'norm'):
            x = self.norm(x)
        batch_size, num_tokens, _ = x.shape
        q, k, v = self.qkv(x).reshape(batch_size, num_tokens, 3 * self.num_heads, -1).transpose(1, 2).chunk(3, dim=1)
        if hasattr(self, 'query_norm'):
            q, k = self.query_norm(q), self.key_norm(k)
        return q, k, v

    def forward(self, x, cache=None, prefix_kv=None, mask=None, return_kv=False, angles=None):
        """Applies the attention

        Args:
            * x (torch.Tensor of shape (batch_size, num_tokens, channels)): Input
            * cache (KVCache): Decoding cache, the new tokens attend to every cached one (default is None)
            * prefix_kv (tuple of torch.Tensor): Keys and values of a prefix seen through mask (default is None)
            * mask (torch.Tensor): Boolean attention mask used with prefix_kv (default is None)
            * return_kv (bool): Whether to return the keys and values of x (default is False)
            * angles (torch.Tensor of shape (num_tokens, head_dim)): Rotary angles of the tokens of x (default is None)

        Returns:
            * out (torch.Tensor of the same shape as x): Output
            if return_kv:
                * kv (tuple of torch.Tensor): Keys and values of x
        """
        batch_size, num_tokens, channels = x.shape
        q, k, v = self.qkv_heads(x)
        if angles is not None:
            q, k = rotate(q, angles), rotate(k, angles)
        kv = (k, v)
        if cache is not None:
            k, v = cache(k, v)
            out = F.scaled_dot_product_attention(q, k, v)
        elif prefix_kv is not None:
            k, v = torch.cat([prefix_kv[0], k], dim=2), torch.cat([prefix_kv[1], v], dim=2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.proj(out.transpose(1, 2).reshape(batch_size, num_tokens, channels))
        if return_kv:
            return out, kv
        return out


class CrossAttention(torch.nn.Module):
    """Multi-head cross-attention to conditioning tokens, with optional LayerNorms and RMS-normalized queries and keys
    (StarFlow)"""

    def __init__(self, channels, head_dim, norm=False, qk_norm=False):
        """Builds the layer

        Args:
            * channels (int): Width
            * head_dim (int): Dimension of a head
            * norm (bool): Whether to normalize the queries and the conditioning (default is False)
            * qk_norm (bool): Whether to normalize the queries and the keys of every head (default is False)
        """
        super().__init__()
        if norm:
            self.q_norm = torch.nn.LayerNorm(channels)
            self.kv_norm = torch.nn.LayerNorm(channels)
        self.q_proj = torch.nn.Linear(channels, channels)
        self.kv_proj = torch.nn.Linear(channels, 2 * channels)
        self.proj = torch.nn.Linear(channels, channels)
        if qk_norm:
            self.query_norm = RMSNorm(head_dim)
            self.key_norm = RMSNorm(head_dim)
        self.num_heads = channels // head_dim

    def project_kv(self, cond, angles=None):
        """Projects the conditioning tokens to keys and values of shape (batch_size, num_heads, num_tokens, head_dim)

        Args:
            * cond (torch.Tensor of shape (batch_size, num_tokens, channels)): Conditioning tokens
            * angles (torch.Tensor of shape (num_tokens, head_dim)): Rotary angles of the keys (default is None)

        Returns:
            * k (torch.Tensor of shape (batch_size, num_heads, num_tokens, head_dim)): Keys
            * v (torch.Tensor of shape (batch_size, num_heads, num_tokens, head_dim)): Values
        """
        if hasattr(self, 'kv_norm'):
            cond = self.kv_norm(cond)
        batch_size, num_tokens, _ = cond.shape
        k, v = self.kv_proj(cond).reshape(batch_size, num_tokens, 2, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        if hasattr(self, 'key_norm'):
            k = self.key_norm(k)
        if angles is not None:
            k = rotate(k, angles)
        return k, v

    def forward(self, x, kv, mask=None, angles=None):
        """Attends from x to the projected conditioning kv

        Args:
            * x (torch.Tensor of shape (batch_size, num_tokens, channels)): Queries
            * kv (tuple of torch.Tensor): Projected keys and values of the conditioning
            * mask (torch.Tensor of shape (batch_size, num_cond_tokens)): Valid keys (default is None, all of them)
            * angles (torch.Tensor of shape (num_tokens, head_dim)): Rotary angles of the queries (default is None)

        Returns:
            * out (torch.Tensor of the same shape as x): Output
        """
        if hasattr(self, 'q_norm'):
            x = self.q_norm(x)
        batch_size, num_tokens, channels = x.shape
        q = self.q_proj(x).reshape(batch_size, num_tokens, self.num_heads, -1).transpose(1, 2)
        if hasattr(self, 'query_norm'):
            q = self.query_norm(q)
        if angles is not None:
            q = rotate(q, angles)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=None if mask is None else mask[:, None, None])
        return self.proj(out.transpose(1, 2).reshape(batch_size, num_tokens, channels))


class MLP(torch.nn.Module):
    """Two-layer GELU MLP, with an optional input LayerNorm (StarFlow)"""

    def __init__(self, channels, expansion, norm=False):
        """Builds the MLP

        Args:
            * channels (int): Width
            * expansion (int): Width multiplier of the hidden layer
            * norm (bool): Whether to normalize the input (default is False)
        """
        super().__init__()
        if norm:
            self.norm = torch.nn.LayerNorm(channels)
        self.main = torch.nn.Sequential(
            torch.nn.Linear(channels, channels * expansion),
            torch.nn.GELU(),
            torch.nn.Linear(channels * expansion, channels),
        )

    def forward(self, x):
        """Applies the MLP"""
        if hasattr(self, 'norm'):
            x = self.norm(x)
        return self.main(x)


class RMSNorm(torch.nn.Module):
    """RMS normalization with a unit offset on the learned scale (StarFlow)"""

    def __init__(self, channels):
        """Builds the normalization

        Args:
            * channels (int): Width
        """
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        """Normalizes x in fp32"""
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return (out * (1 + self.weight.float())).type_as(x)


class ProseLayer(torch.nn.Module):
    """Layer of Prose: self-attention and MLP, optional cross-attention to x_t, SwiGLU transition (transferable flows)

    With a conditioning c, every sub-layer computes x + gate(c) * f(LayerNorm(x) * gamma(c) + beta(c)), c being the
    conditioning of the token, and the cross-attention starts at zero. Without, the layer is a pre-norm residual one.
    """

    def __init__(self, channels, self_attn, cross_attn=None, modulated=True):
        """Builds the layer

        Args:
            * channels (int): Width
            * self_attn (torch.nn.Module): Causal self-attention, which normalizes its input
            * cross_attn (CrossAttention): Cross-attention to x_t of the modulated layer (default is None)
            * modulated (bool): Whether the layer is modulated by a conditioning (default is True)
        """
        # Call the parent constructor
        super().__init__()
        # Build the self-attention and the MLP
        self.self_attn = self_attn
        self.mlp = MLP(channels, 4, norm=True)
        if not modulated:
            self.transition = Transition(channels, 4, layer_norm=True)
            return
        self.adaln = AdaptiveLayerNorm(channels=channels, channels_cond=channels)
        self.scale_output = AdaptiveLayerNormOutputScale(channels=channels, channels_cond=channels)
        # Build the cross-attention
        if cross_attn is not None:
            self.cross_adaln = AdaptiveLayerNorm(channels=channels, channels_cond=channels)
            self.cross_attn = cross_attn
            self.cross_scale_output = AdaptiveLayerNormOutputScale(channels=channels, channels_cond=channels)
            torch.nn.init.zeros_(self.cross_attn.proj.weight)
            torch.nn.init.zeros_(self.cross_attn.proj.bias)
        # Build the transition
        self.transition = TransitionADALN(channels, channels, expansion_factor=4)

    def modulation(self, c):
        """Scale, shift and gate of every sub-layer, concatenated along the channels

        Args:
            * c (torch.Tensor of shape (n, num_tokens, channels)): Conditioning of every token

        Returns:
            * mod (torch.Tensor of shape (n, num_tokens, 3 * num_sublayers * channels)): Modulation
        """
        sublayers = [(self.adaln, self.scale_output)]
        if hasattr(self, 'cross_attn'):
            sublayers.append((self.cross_adaln, self.cross_scale_output))
        sublayers.append((self.transition.adaln, self.transition.scale_output))
        mod = []
        for adaln, scale_output in sublayers:
            c_norm = adaln.norm_cond(c)
            mod += [adaln.to_gamma(c_norm), adaln.to_beta(c_norm), scale_output.to_adaln_zero_gamma(c)]
        return torch.cat(mod, dim=-1)

    def forward(self, x, mod, angles=None, cross_kv=None, cross_mask=None, cross_angles=None, cache=None):
        """Applies the layer

        Args:
            * x (torch.Tensor of shape (batch_size, num_tokens, channels)): Input
            * mod (torch.Tensor of shape (batch_size or 1, num_tokens, 3 * num_sublayers * channels)): Modulation,
                None for the layer without conditioning
            * angles (torch.Tensor of shape (num_tokens, head_dim)): Rotary angles of the self-attention (default is
                None)
            * cross_kv (tuple of torch.Tensor): Keys and values of x_t (default is None)
            * cross_mask (torch.Tensor of shape (batch_size, num_atoms)): Valid keys of x_t (default is None)
            * cross_angles (torch.Tensor of shape (num_tokens, head_dim)): Rotary angles of the cross-attention
                queries (default is None)
            * cache (KVCache): Decoding cache (default is None)

        Returns:
            * x (torch.Tensor of the same shape as x): Output
        """
        # Run the layer without conditioning
        if mod is None:
            h = x + self.self_attn(x, cache=cache, angles=angles)
            h = h + self.mlp(h)
            return h + self.transition.linear_out(self.transition.swish_linear(self.transition.ln(h)))
        mod = mod.chunk(mod.shape[-1] // x.shape[-1], dim=-1)
        # Run the self-attention and the MLP
        h = self.adaln.norm(x) * mod[0] + mod[1]
        h = h + self.self_attn(h, cache=cache, angles=angles)
        x = x + mod[2] * (h + self.mlp(h))
        # Run the cross-attention
        if hasattr(self, 'cross_attn'):
            h = self.cross_adaln.norm(x) * mod[3] + mod[4]
            x = x + mod[5] * self.cross_attn(h, cross_kv, cross_mask, cross_angles)
        # Run the transition
        h = self.transition.adaln.norm(x) * mod[-3] + mod[-2]
        return x + mod[-1] * self.transition.transition.linear_out(self.transition.transition.swish_linear(h))
