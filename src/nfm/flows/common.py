# Building blocks shared by the molecular TarFlow and StarFlow

# Libraries
import math
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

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


def standard_normal_log_prob(z):
    """Log-density of N(0, I) summed over every non-batch dimension"""
    dim = z[0].numel()
    return -0.5 * torch.square(z).flatten(1).sum(dim=1) - 0.5 * dim * math.log(2.0 * math.pi)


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
    """Causal multi-head self-attention, with an optional input LayerNorm (StarFlow)"""

    def __init__(self, channels, head_dim, norm=False):
        """Builds the layer

        Args:
            * channels (int): Width
            * head_dim (int): Dimension of a head
            * norm (bool): Whether to normalize the input (default is False)
        """
        super().__init__()
        if norm:
            self.norm = torch.nn.LayerNorm(channels)
        self.qkv = torch.nn.Linear(channels, 3 * channels)
        self.proj = torch.nn.Linear(channels, channels)
        self.num_heads = channels // head_dim

    def qkv_heads(self, x):
        """Returns the queries, keys and values of shape (batch_size, num_heads, num_tokens, head_dim)"""
        if hasattr(self, 'norm'):
            x = self.norm(x)
        batch_size, num_tokens, _ = x.shape
        return self.qkv(x).reshape(batch_size, num_tokens, 3 * self.num_heads, -1).transpose(1, 2).chunk(3, dim=1)

    def forward(self, x, cache=None, prefix_kv=None, mask=None, return_kv=False):
        """Applies the attention

        Args:
            * x (torch.Tensor of shape (batch_size, num_tokens, channels)): Input
            * cache (KVCache): Decoding cache, the new tokens attend to every cached one (default is None)
            * prefix_kv (tuple of torch.Tensor): Keys and values of a prefix seen through mask (default is None)
            * mask (torch.Tensor): Boolean attention mask used with prefix_kv (default is None)
            * return_kv (bool): Whether to return the keys and values of x (default is False)

        Returns:
            * out (torch.Tensor of the same shape as x): Output
            if return_kv:
                * kv (tuple of torch.Tensor): Keys and values of x
        """
        batch_size, num_tokens, channels = x.shape
        q, k, v = self.qkv_heads(x)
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
    """Multi-head cross-attention to conditioning tokens, with optional LayerNorms (StarFlow)"""

    def __init__(self, channels, head_dim, norm=False):
        """Builds the layer

        Args:
            * channels (int): Width
            * head_dim (int): Dimension of a head
            * norm (bool): Whether to normalize the queries and the conditioning (default is False)
        """
        super().__init__()
        if norm:
            self.q_norm = torch.nn.LayerNorm(channels)
            self.kv_norm = torch.nn.LayerNorm(channels)
        self.q_proj = torch.nn.Linear(channels, channels)
        self.kv_proj = torch.nn.Linear(channels, 2 * channels)
        self.proj = torch.nn.Linear(channels, channels)
        self.num_heads = channels // head_dim

    def project_kv(self, cond):
        """Projects the conditioning tokens to keys and values of shape (batch_size, num_heads, num_tokens, head_dim)"""
        if hasattr(self, 'kv_norm'):
            cond = self.kv_norm(cond)
        batch_size, num_tokens, _ = cond.shape
        kv = self.kv_proj(cond).reshape(batch_size, num_tokens, 2, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        return kv[0], kv[1]

    def forward(self, x, kv):
        """Attends from x of shape (batch_size, num_tokens, channels) to the projected conditioning kv"""
        if hasattr(self, 'q_norm'):
            x = self.q_norm(x)
        batch_size, num_tokens, channels = x.shape
        q = self.q_proj(x).reshape(batch_size, num_tokens, self.num_heads, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1])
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
