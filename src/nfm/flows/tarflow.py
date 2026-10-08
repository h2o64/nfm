# Conditional molecular TarFlow attending to x_t through cross-attention in every block

# Libraries
import torch
from .common import efficient_attention, TimestepEmbedder, SelfAttention, CrossAttention, MLP, KVCache, modulate, \
    select, affine_head


class AttentionBlock(torch.nn.Module):
    """TarFlow layer with AdaLN-Zero time modulation and an optional cross-attention to x_t"""

    def __init__(self, channels, cross_attention):
        """Builds the layer

        Args:
            * channels (int): Width
            * cross_attention (bool): Whether the layer attends to x_t
        """
        # Call the parent constructor
        super().__init__()
        # Build the attentions and the MLP
        self.self_attn = SelfAttention(channels, 64)
        self.mlp = MLP(channels, 4)
        self.norm_msa = torch.nn.LayerNorm(channels)
        self.norm_mlp = torch.nn.LayerNorm(channels)
        if cross_attention:
            self.cross_attn = CrossAttention(channels, 64)
            self.norm_cross = torch.nn.LayerNorm(channels)
            self.norm_cond = torch.nn.LayerNorm(channels)
        # Build the zero-initialized modulation
        self.adaLN_modulation = torch.nn.Sequential(
            torch.nn.SiLU(),
            torch.nn.Linear(channels, (9 if cross_attention else 6) * channels),
        )
        torch.nn.init.zeros_(self.adaLN_modulation[-1].weight)
        torch.nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def modulation(self, c):
        """Shifts, scales and gates of the layer, each of shape (batch_size, 1, channels)"""
        mod = self.adaLN_modulation(c).unsqueeze(1)
        return mod.chunk(mod.shape[-1] // c.shape[-1], dim=-1)

    def forward(self, x, mod, cross_kv=None, cache=None):
        """Applies the layer to x of shape (batch_size, num_tokens, channels)"""
        if hasattr(self, 'cross_attn'):
            shift_msa, scale_msa, gate_msa, shift_cross, scale_cross, gate_cross, shift_mlp, scale_mlp, gate_mlp = mod
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod
        x = x + gate_msa * self.self_attn(modulate(self.norm_msa(x), shift_msa, scale_msa), cache=cache)
        if hasattr(self, 'cross_attn'):
            x = x + gate_cross * self.cross_attn(modulate(self.norm_cross(x), shift_cross, scale_cross), cross_kv)
        return x + gate_mlp * self.mlp(modulate(self.norm_mlp(x), shift_mlp, scale_mlp))


class MetaBlock(torch.nn.Module):
    """Autoregressive affine coupling over the atoms, where the parameters of atom i depend on atoms < i"""

    def __init__(self, num_atoms, channels, num_layers, flip, cross_attn_every):
        """Builds the block

        Args:
            * num_atoms (int): Number of atoms, i.e. of tokens
            * channels (int): Width
            * num_layers (int): Number of attention layers
            * flip (bool): Whether the block reverses the atom order
            * cross_attn_every (int): Period of the layers attending to x_t, starting at the first one
        """
        # Call the parent constructor
        super().__init__()
        self.flip = flip
        # Build the projections
        self.proj_in = torch.nn.Linear(3, channels)
        self.cond_proj = torch.nn.Linear(3, channels)
        self.pos_embed = torch.nn.Parameter(1e-2 * torch.randn(num_atoms, channels))
        self.attn_blocks = torch.nn.ModuleList([
            AttentionBlock(channels, i % cross_attn_every == 0) for i in range(num_layers)
        ])
        # Build the zero-initialized output head
        self.norm_proj = torch.nn.LayerNorm(channels)
        self.adaLN_modulation = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(channels, 2 * channels))
        self.proj_out = torch.nn.Linear(channels, 6)
        for layer in [self.adaLN_modulation[-1], self.proj_out]:
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def permute(self, x, dim=1):
        """Applies the atom ordering of the block (an involution)"""
        return x.flip(dim) if self.flip else x

    def condition(self, xt):
        """Cross-attention keys and values of every layer (None for the layers without cross-attention)"""
        cond = self.cond_proj(self.permute(xt)) + self.permute(self.pos_embed, dim=0)
        return [
            layer.cross_attn.project_kv(layer.norm_cond(cond)) if hasattr(layer, 'cross_attn') else None
            for layer in self.attn_blocks
        ]

    def head_modulation(self, c):
        """Shift and scale of the output head, each of shape (batch_size, 1, channels)"""
        return self.adaLN_modulation(c).unsqueeze(1).chunk(2, dim=-1)

    def head(self, h, mod):
        """Turns the hidden states into the raw affine parameters, given the modulation of the head"""
        return self.proj_out(modulate(self.norm_proj(h), *mod))

    def forward(self, x, c, kv):
        """Maps x to z = (x - shift) / scale

        Args:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Input
            * c (torch.Tensor of shape (batch_size, channels)): Time embedding
            * kv (list): Cross-attention keys and values of every layer

        Returns:
            * z (torch.Tensor of shape (batch_size, num_atoms, 3)): Output
            * log_det (torch.Tensor of shape (batch_size,)): Log-determinant of the Jacobian
        """
        x = self.permute(x)
        h = self.proj_in(x) + self.permute(self.pos_embed, dim=0)
        for layer, kv_layer in zip(self.attn_blocks, kv):
            h = layer(h, layer.modulation(c), cross_kv=kv_layer)
        h = self.head(h, self.head_modulation(c))
        # Shift the parameters by one atom, the first atom being left unchanged
        h = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        scale, shift = affine_head(h, 4.0)
        return self.permute((x - shift) / scale), -torch.log(scale).sum(dim=(1, 2))

    def reverse(self, z, c, kv):
        """Maps z to x = z * scale + shift atom by atom

        Args:
            * z (torch.Tensor of shape (batch_size, num_atoms, 3)): Input
            * c (torch.Tensor of shape (batch_size, channels)): Time embedding
            * kv (list): Cross-attention keys and values of every layer

        Returns:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Output
            * log_det (torch.Tensor of shape (batch_size,)): Log-determinant of the Jacobian
        """
        z = self.permute(z)
        x = z.clone()
        num_atoms = z.shape[1]
        pos_embed = self.permute(self.pos_embed, dim=0)
        mods = [layer.modulation(c) for layer in self.attn_blocks]
        head_mod = self.head_modulation(c)
        caches = [KVCache(num_atoms) for _ in self.attn_blocks]
        log_det = torch.zeros(z.shape[0], device=z.device)
        for i in range(num_atoms - 1):
            h = self.proj_in(x[:, i:i + 1]) + pos_embed[i:i + 1]
            for layer, mod, kv_layer, cache in zip(self.attn_blocks, mods, kv, caches):
                h = layer(h, mod, cross_kv=kv_layer, cache=cache)
            scale, shift = affine_head(self.head(h, head_mod), 4.0)
            x[:, i + 1:i + 2] = z[:, i + 1:i + 2] * scale + shift
            log_det += torch.log(scale).sum(dim=(1, 2))
        return self.permute(x), log_det


class ConditionalTarFlow(torch.nn.Module):
    """Conditional molecular TarFlow mapping x_0 to N(0, I) given (x_t, t)"""

    def __init__(self, num_atoms, channels, num_blocks, layers_per_block, cross_attn_every):
        """Builds the flow

        Args:
            * num_atoms (int): Number of atoms
            * channels (int): Width
            * num_blocks (int): Number of autoregressive blocks
            * layers_per_block (int): Number of attention layers per block
            * cross_attn_every (int): Period of the layers attending to x_t
        """
        super().__init__()
        self.t_embedder = TimestepEmbedder(channels)
        self.blocks = torch.nn.ModuleList([
            MetaBlock(num_atoms, channels, layers_per_block, i % 2 == 1, cross_attn_every) for i in range(num_blocks)
        ])

    def condition(self, xt, t):
        """Conditioning cache of x_t of shape (n, num_atoms, 3) at the times t of shape (n,)"""
        return {'c': self.t_embedder(t), 'kv': [block.condition(xt) for block in self.blocks]}

    def forward(self, x, cond, idx=None):
        """Maps x to the latent space, row b being conditioned by row idx[b] of the cache (default is row b)"""
        cond = select(cond, idx)
        log_det = 0.0
        for block, kv in zip(self.blocks, cond['kv']):
            x, block_log_det = block(x, cond['c'], kv)
            log_det = log_det + block_log_det
        return x, log_det

    @efficient_attention
    def reverse(self, z, cond, idx=None):
        """Maps z to the data space, row b being conditioned by row idx[b] of the cache (default is row b)"""
        cond = select(cond, idx)
        log_det = 0.0
        for block, kv in zip(reversed(self.blocks), reversed(cond['kv'])):
            z, block_log_det = block.reverse(z, cond['c'], kv)
            log_det = log_det + block_log_det
        return z, log_det
