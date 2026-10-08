# Molecular StarFlow, unconditional and conditional on (x_t, t)

# Libraries
import torch
from .common import efficient_attention, TimestepEmbedder, SelfAttention, CrossAttention, MLP, RMSNorm, KVCache, modulate, select, \
    affine_head, prefix_mask


class AttentionBlock(torch.nn.Module):
    """StarFlow layer: pre-norm attention and MLP, with optional AdaLN-Zero time modulation and cross-attention"""

    def __init__(self, channels, time_cond, cross_attention):
        """Builds the layer

        Args:
            * channels (int): Width
            * time_cond (bool): Whether the layer is modulated by the time
            * cross_attention (bool): Whether the layer attends to x_t
        """
        # Call the parent constructor
        super().__init__()
        # Build the attentions and the MLP
        self.self_attn = SelfAttention(channels, 64, norm=True)
        self.mlp = MLP(channels, 4, norm=True)
        if cross_attention:
            self.cross_attn = CrossAttention(channels, 64, norm=True)
        # Build the zero-initialized modulation
        if time_cond:
            self.adaLN_modulation = torch.nn.Sequential(
                torch.nn.SiLU(),
                torch.nn.Linear(channels, (9 if cross_attention else 6) * channels),
            )
            torch.nn.init.zeros_(self.adaLN_modulation[-1].weight)
            torch.nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def modulation(self, c):
        """Shifts, scales and gates of the layer, each of shape (batch_size, 1, channels), or None without time"""
        if not hasattr(self, 'adaLN_modulation'):
            return None
        mod = self.adaLN_modulation(c).unsqueeze(1)
        return mod.chunk(mod.shape[-1] // c.shape[-1], dim=-1)

    def forward(self, x, mod, cross_kv=None, prefix_kv=None, mask=None, cache=None, return_kv=False):
        """Applies the layer to x of shape (batch_size, num_tokens, channels)

        Args:
            * x (torch.Tensor of shape (batch_size, num_tokens, channels)): Input
            * mod (tuple of torch.Tensor): Modulation, None without time conditioning
            * cross_kv (tuple of torch.Tensor): Keys and values of x_t for the cross-attention (default is None)
            * prefix_kv (tuple of torch.Tensor): Keys and values of the x_t prefix (default is None)
            * mask (torch.Tensor): Attention mask used with the prefix (default is None)
            * cache (KVCache): Decoding cache (default is None)
            * return_kv (bool): Whether to return the self-attention keys and values (default is False)

        Returns:
            * x (torch.Tensor of the same shape as x): Output
            if return_kv:
                * kv (tuple of torch.Tensor): Self-attention keys and values
        """
        if mod is None:
            x = x + self.self_attn(x, cache=cache)
            return x + self.mlp(x)
        if hasattr(self, 'cross_attn'):
            shift_msa, scale_msa, gate_msa, shift_cross, scale_cross, gate_cross, shift_mlp, scale_mlp, gate_mlp = mod
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod
        attn = self.self_attn(modulate(x, shift_msa, scale_msa), cache=cache, prefix_kv=prefix_kv, mask=mask,
                              return_kv=return_kv)
        if return_kv:
            attn, kv = attn
        x = x + gate_msa * attn
        if hasattr(self, 'cross_attn'):
            x = x + gate_cross * self.cross_attn(modulate(x, shift_cross, scale_cross), cross_kv)
        x = x + gate_mlp * self.mlp(modulate(x, shift_mlp, scale_mlp))
        if return_kv:
            return x, kv
        return x


class MetaBlock(torch.nn.Module):
    """Autoregressive affine coupling over the atoms, started by a learned token"""

    def __init__(self, num_atoms, channels, num_layers, flip, time_cond, conditioning=None, cross_attn_every=1):
        """Builds the block

        Args:
            * num_atoms (int): Number of atoms, i.e. of tokens
            * channels (int): Width
            * num_layers (int): Number of attention layers
            * flip (bool): Whether the block reverses the atom order
            * time_cond (bool): Whether the layers are modulated by the time
            * conditioning (str): How x_t enters, 'crossatt', 'prefix' or None (default is None)
            * cross_attn_every (int): Period of the cross-attention layers (default is 1)
        """
        # Call the parent constructor
        super().__init__()
        self.flip = flip
        self.conditioning = conditioning
        # Build the projections
        self.proj_in = torch.nn.Linear(3, channels)
        self.sos_embed = torch.nn.Parameter(torch.randn(1, 1, 3))
        self.pos_embed = torch.nn.Parameter(1e-2 * torch.randn(num_atoms, channels))
        if conditioning is not None:
            self.cond_proj = torch.nn.Linear(3, channels)
        self.attn_blocks = torch.nn.ModuleList([
            AttentionBlock(channels, time_cond, conditioning == 'crossatt' and i % cross_attn_every == 0)
            for i in range(num_layers)
        ])
        # Build the output head, whose zero weight makes the block an affine map at initialization
        self.final_norm = RMSNorm(channels)
        self.proj_out = torch.nn.Linear(channels, 6)
        torch.nn.init.zeros_(self.proj_out.weight)

    def permute(self, x, dim=1):
        """Applies the atom ordering of the block (an involution)"""
        return x.flip(dim) if self.flip else x

    def condition(self, xt, c):
        """Keys and values of x_t for every layer: cross-attention ones, or self-attention ones of the prefix

        Args:
            * xt (torch.Tensor of shape (n, num_atoms, 3)): Noisy samples
            * c (torch.Tensor of shape (n, channels)): Time embedding

        Returns:
            * kv (list): Keys and values of every layer (None for the layers without cross-attention)
        """
        cond = self.cond_proj(self.permute(xt)) + self.permute(self.pos_embed, dim=0)
        if self.conditioning == 'crossatt':
            return [
                layer.cross_attn.project_kv(cond) if hasattr(layer, 'cross_attn') else None
                for layer in self.attn_blocks
            ]
        # Run the prefix through the causal layers
        prefix = cond + c.unsqueeze(1)
        kv = []
        for layer in self.attn_blocks:
            prefix, kv_layer = layer(prefix, layer.modulation(c), return_kv=True)
            kv.append(kv_layer)
        return kv

    def forward(self, x, c=None, kv=None):
        """Maps x to z = (x - shift) / scale

        Args:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Input
            * c (torch.Tensor of shape (batch_size, channels)): Time embedding (default is None)
            * kv (list): Keys and values of x_t for every layer (default is None)

        Returns:
            * z (torch.Tensor of shape (batch_size, num_atoms, 3)): Output
            * log_det (torch.Tensor of shape (batch_size,)): Log-determinant of the Jacobian
        """
        x = self.permute(x)
        num_atoms = x.shape[1]
        h = torch.cat([self.sos_embed.expand(x.shape[0], -1, -1), x[:, :-1]], dim=1)
        h = self.proj_in(h) + self.permute(self.pos_embed, dim=0)
        kv = kv if kv is not None else [None] * len(self.attn_blocks)
        mask = prefix_mask(num_atoms, num_atoms, x.device) if self.conditioning == 'prefix' else None
        for layer, kv_layer in zip(self.attn_blocks, kv):
            if self.conditioning == 'prefix':
                h = layer(h, layer.modulation(c), prefix_kv=kv_layer, mask=mask)
            else:
                h = layer(h, layer.modulation(c), cross_kv=kv_layer)
        scale, shift = affine_head(self.proj_out(self.final_norm(h)), 4.0)
        return self.permute((x - shift) / scale), -torch.log(scale).sum(dim=(1, 2))

    def reverse(self, z, c=None, kv=None, idx=None):
        """Maps z to x = z * scale + shift atom by atom

        NOTE: The prefix keys and values of the rows idx are gathered into the decoding caches one layer at a time, to
        save memory.

        Args:
            * z (torch.Tensor of shape (batch_size, num_atoms, 3)): Input
            * c (torch.Tensor of shape (batch_size, channels)): Time embedding (default is None)
            * kv (list): Keys and values of x_t for every layer, one row per conditioning (default is None)
            * idx (torch.Tensor of shape (batch_size,)): Row of kv conditioning every row of z (default is None)

        Returns:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Output
            * log_det (torch.Tensor of shape (batch_size,)): Log-determinant of the Jacobian
        """
        z = self.permute(z)
        x = torch.empty_like(z)
        batch_size, num_atoms, _ = z.shape
        pos_embed = self.permute(self.pos_embed, dim=0)
        mods = [layer.modulation(c) for layer in self.attn_blocks]
        # Prefill the caches with the prefix, or gather the cross-attention keys and values
        caches = [KVCache(2 * num_atoms if self.conditioning == 'prefix' else num_atoms) for _ in self.attn_blocks]
        if self.conditioning == 'prefix':
            for cache, kv_layer in zip(caches, kv):
                cache(*select(kv_layer, idx))
        cross_kv = select(kv, idx) if self.conditioning == 'crossatt' else [None] * len(self.attn_blocks)
        log_det = torch.zeros(batch_size, device=z.device)
        for i in range(num_atoms):
            h = self.sos_embed.expand(batch_size, -1, -1) if i == 0 else x[:, i - 1:i]
            h = self.proj_in(h) + pos_embed[i:i + 1]
            for layer, mod, kv_layer, cache in zip(self.attn_blocks, mods, cross_kv, caches):
                h = layer(h, mod, cross_kv=kv_layer, cache=cache)
            scale, shift = affine_head(self.proj_out(self.final_norm(h)), 4.0)
            x[:, i:i + 1] = z[:, i:i + 1] * scale + shift
            log_det += torch.log(scale).sum(dim=(1, 2))
        return self.permute(x), log_det


class StarFlow(torch.nn.Module):
    """Unconditional molecular StarFlow mapping x to N(0, I), with the interface of the transferable TarFlow"""

    def __init__(self, num_atoms, channels, layers_per_block):
        """Builds the flow

        Args:
            * num_atoms (int): Number of atoms
            * channels (int): Width
            * layers_per_block (list of int): Number of attention layers of every block
        """
        super().__init__()
        self.blocks = torch.nn.ModuleList([
            MetaBlock(num_atoms, channels, num_layers, i % 2 == 1, False) for i, num_layers in enumerate(layers_per_block)
        ])

    def forward(self, x):
        """Maps x to the latent space and returns the log-determinant"""
        log_det = 0.0
        for block in self.blocks:
            x, block_log_det = block(x)
            log_det = log_det + block_log_det
        return x, log_det

    @efficient_attention
    def reverse(self, z, return_logdet=False):
        """Maps z to the data space"""
        log_det = 0.0
        for block in reversed(self.blocks):
            z, block_log_det = block.reverse(z)
            log_det = log_det + block_log_det
        if return_logdet:
            return z, log_det
        return z


class ConditionalStarFlow(torch.nn.Module):
    """Conditional molecular StarFlow: time-modulated bottom blocks and a top block conditioned on x_t"""

    def __init__(self, num_atoms, channels, layers_per_block, conditioning, cross_attn_every=1):
        """Builds the flow

        Args:
            * num_atoms (int): Number of atoms
            * channels (int): Width
            * layers_per_block (list of int): Number of attention layers of every block, the last one being the top
            * conditioning (str): How x_t enters the top block, 'crossatt' or 'prefix'
            * cross_attn_every (int): Period of the cross-attention layers (default is 1)
        """
        super().__init__()
        self.t_embedder = TimestepEmbedder(channels)
        self.t_embedder_bottom = TimestepEmbedder(channels)
        num_blocks = len(layers_per_block)
        self.blocks = torch.nn.ModuleList([
            MetaBlock(num_atoms, channels, layers_per_block[i], i % 2 == 1, True) for i in range(num_blocks - 1)
        ] + [
            MetaBlock(num_atoms, channels, layers_per_block[-1], (num_blocks - 1) % 2 == 1, True, conditioning,
                      cross_attn_every)
        ])

    def condition(self, xt, t):
        """Conditioning cache of x_t of shape (n, num_atoms, 3) at the times t of shape (n,)"""
        c = self.t_embedder(t)
        return {'c': c, 'c_bottom': self.t_embedder_bottom(t), 'kv': self.blocks[-1].condition(xt, c)}

    def forward(self, x, cond, idx=None):
        """Maps x to the latent space, row b being conditioned by row idx[b] of the cache (default is row b)"""
        cond = select(cond, idx)
        log_det = 0.0
        for block in self.blocks[:-1]:
            x, block_log_det = block(x, cond['c_bottom'])
            log_det = log_det + block_log_det
        x, block_log_det = self.blocks[-1](x, cond['c'], cond['kv'])
        return x, log_det + block_log_det

    @efficient_attention
    def reverse(self, z, cond, idx=None):
        """Maps z to the data space, row b being conditioned by row idx[b] of the cache (default is row b)"""
        z, log_det = self.blocks[-1].reverse(z, select(cond['c'], idx), cond['kv'], idx)
        c_bottom = select(cond['c_bottom'], idx)
        for block in reversed(self.blocks[:-1]):
            z, block_log_det = block.reverse(z, c_bottom)
            log_det = log_det + block_log_det
        return z, log_det
