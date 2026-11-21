# Conditional TarFlow of Prose over peptides of any length, attending to x_t in every block

# Libraries
import torch
from transferable_samplers.nn.embedder import ConditionalEmbedder, SinusoidalEmbedding
from .common import efficient_attention, TimestepEmbedder, SelfAttention, CrossAttention, KVCache, ProseLayer, select, \
    affine_head, rope_angles, permute


class ProseSelfAttention(SelfAttention):
    """Causal self-attention of the Prose TarFlow, whose queries and keys are layer-normalized over all the heads"""

    def __init__(self, channels, head_dim):
        """Builds the layer

        Args:
            * channels (int): Width
            * head_dim (int): Dimension of a head
        """
        super().__init__(channels, head_dim, norm=True)
        self.q_layer_norm = torch.nn.LayerNorm(channels)
        self.k_layer_norm = torch.nn.LayerNorm(channels)

    def qkv_heads(self, x):
        """Returns the queries, keys and values of shape (batch_size, num_heads, num_tokens, head_dim)"""
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        q, k = self.q_layer_norm(q), self.k_layer_norm(k)
        return [y.unflatten(-1, (self.num_heads, -1)).transpose(1, 2) for y in [q, k, v]]


def cross_attention(channels):
    """Cross-attention of the Prose TarFlow, which normalizes x_t only"""
    cross_attn = CrossAttention(channels, 64)
    cross_attn.kv_norm = torch.nn.LayerNorm(channels)
    return cross_attn


class MetaBlock(torch.nn.Module):
    """Autoregressive affine coupling over the atoms of a peptide in one of its orderings, where the parameters of
    atom i depend on the atoms < i"""

    def __init__(self, channels, num_layers, ordering, cross_attn_every):
        """Builds the block

        Args:
            * channels (int): Width
            * num_layers (int): Number of layers
            * ordering (str): Key of the ordering of the atoms in the permutations of a peptide
            * cross_attn_every (int): Period of the layers attending to x_t, starting at the first one
        """
        # Call the parent constructor
        super().__init__()
        self.ordering = ordering
        # Build the projections
        self.proj_in = torch.nn.Linear(3, channels)
        self.pos_embed = SinusoidalEmbedding(channels, 10000.0)
        self.pos_embed_scale = torch.nn.Parameter(1e-2 * torch.ones(1))
        self.proj_cond = torch.nn.Sequential(
            torch.nn.Linear(2 * channels, channels),
            torch.nn.GELU(),
            torch.nn.Linear(channels, channels),
        )
        self.attn_blocks = torch.nn.ModuleList([
            ProseLayer(channels, ProseSelfAttention(channels, 64),
                       cross_attention(channels) if i % cross_attn_every == 0 else None)
            for i in range(num_layers)
        ])
        # Build the output head, whose weight starts at zero
        self.proj_out = torch.nn.Linear(channels, 6)
        torch.nn.init.zeros_(self.proj_out.weight)

    def condition(self, tokens, identity, c, permutations):
        """Conditioning of the block: ordering, modulations and keys and values of x_t

        NOTE: Slot i is modulated by the identity of the atoms i and i + 1 of the ordering and by the time. The keys of
        x_t are rotated by their slot in the ordering and the queries of slot i by i + 1, the slot of the atom whose
        affine parameters it produces, so that a query meets the key of its own atom at offset 0.

        Args:
            * tokens (torch.Tensor of shape (n, num_atoms, channels)): Projected x_t plus the identity of every atom
            * identity (torch.Tensor of shape (n or 1, num_atoms, channels)): Identity of every atom
            * c (torch.Tensor of shape (n or 1, channels)): Time embedding
            * permutations (dict): Orderings of the atoms, of shape (num_atoms,) or (n, num_atoms)

        Returns:
            * cond (dict): 'perm', 'mods' and 'kv' (None for the layers without cross-attention), one per layer
        """
        perm = permutations[self.ordering]
        identity = permute(identity, perm)
        lookahead = torch.cat([identity[:, 1:], torch.zeros_like(identity[:, :1])], dim=1)
        c = self.proj_cond(torch.cat([identity, lookahead], dim=-1)) + c[:, None]
        tokens = permute(tokens, perm)
        angles = rope_angles(tokens.shape[1], 64, tokens.device)
        return {
            'perm': perm,
            'mods': [layer.modulation(c) for layer in self.attn_blocks],
            'kv': [layer.cross_attn.project_kv(tokens, angles) if hasattr(layer, 'cross_attn') else None
                   for layer in self.attn_blocks],
        }

    def positions(self, num_atoms, device):
        """Scaled sinusoidal embedding of the slots 0, ..., num_atoms - 1"""
        return self.pos_embed(torch.arange(num_atoms, device=device)) * self.pos_embed_scale

    def forward(self, x, cond, kv, mask=None):
        """Maps x to z = (x - shift) / scale

        Args:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Input
            * cond (dict): Conditioning of the block
            * kv (list): Keys and values of x_t of every layer, one row per row of x
            * mask (torch.Tensor of shape (batch_size, num_atoms)): Real atoms, the padded ones being last in every
                ordering (default is None, all of them)

        Returns:
            * z (torch.Tensor of shape (batch_size, num_atoms, 3)): Output, zero on the padded atoms
            * log_det (torch.Tensor of shape (batch_size,)): Log-determinant of the Jacobian
        """
        perm = cond['perm']
        x = permute(x, perm)
        mask = None if mask is None else permute(mask, perm)
        num_atoms = x.shape[1]
        h = self.proj_in(x) + self.positions(num_atoms, x.device)
        angles = rope_angles(num_atoms + 1, 64, x.device)[1:]
        for layer, mod, kv_layer in zip(self.attn_blocks, cond['mods'], kv):
            h = layer(h, mod, cross_kv=kv_layer, cross_mask=mask, cross_angles=angles)
        h = self.proj_out(h)
        # Shift the parameters by one atom, the first atom being left unchanged
        h = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], dim=1)
        scale, shift = affine_head(h, 4.0)
        z, log_scale = (x - shift) / scale, torch.log(scale)
        if mask is not None:
            z, log_scale = z * mask[..., None], log_scale * mask[..., None]
        return permute(z, perm.argsort(dim=-1)), -log_scale.sum(dim=(1, 2))

    def reverse(self, z, cond, kv):
        """Maps z to x = z * scale + shift atom by atom

        Args:
            * z (torch.Tensor of shape (batch_size, num_atoms, 3)): Input
            * cond (dict): Conditioning of the block
            * kv (list): Keys and values of x_t of every layer, one row per row of z

        Returns:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Output
            * log_det (torch.Tensor of shape (batch_size,)): Log-determinant of the Jacobian
        """
        perm = cond['perm']
        z = permute(z, perm)
        x = z.clone()
        batch_size, num_atoms, _ = z.shape
        pos_embed = self.positions(num_atoms, z.device)
        angles = rope_angles(num_atoms, 64, z.device)
        caches = [KVCache(num_atoms) for _ in self.attn_blocks]
        log_det = torch.zeros(batch_size, device=z.device)
        for i in range(num_atoms - 1):
            h = self.proj_in(x[:, i:i + 1]) + pos_embed[i:i + 1]
            for layer, mod, kv_layer, cache in zip(self.attn_blocks, cond['mods'], kv, caches):
                h = layer(h, mod[:, i:i + 1], cross_kv=kv_layer, cross_angles=angles[i + 1:i + 2], cache=cache)
            scale, shift = affine_head(self.proj_out(h), 4.0)
            x[:, i + 1:i + 2] = z[:, i + 1:i + 2] * scale + shift
            log_det += torch.log(scale).sum(dim=(1, 2))
        return permute(x, perm.argsort(dim=-1)), log_det


class ConditionalTransferableTarFlow(torch.nn.Module):
    """Conditional TarFlow of Prose mapping x_0 to N(0, I) given (x_t, t) and the identity of the peptide

    The identity of every atom (atom type, residue type and position, number of residues) and the time modulate every
    layer of every block, and every cross_attn_every-th layer of every block attends to x_t. Positions are sinusoidal,
    so that the flow takes peptides of any length.
    """

    def __init__(self, channels, layers_per_block, orderings, cross_attn_every):
        """Builds the flow

        Args:
            * channels (int): Width
            * layers_per_block (int): Number of layers of every block
            * orderings (list of str): Ordering of the atoms of every block
            * cross_attn_every (int): Period of the layers attending to x_t
        """
        super().__init__()
        self.cond_embed = ConditionalEmbedder(channels, channels, sinusoid_div_value=1000.0)
        self.t_embedder = TimestepEmbedder(channels)
        self.x_cond_proj = torch.nn.Linear(3, channels)
        self.blocks = torch.nn.ModuleList([
            MetaBlock(channels, layers_per_block, ordering, cross_attn_every) for ordering in orderings
        ])

    def condition(self, xt, t, encodings, permutations, mask=None):
        """Conditioning cache of x_t of shape (n, num_atoms, 3) at the times t of shape (n,)

        NOTE: Unbatched encodings and permutations describe one peptide shared by every row, the rows then sharing the
        time t[0] too, as in sampling. The modulations are then computed once and broadcast over the rows.

        Args:
            * xt (torch.Tensor of shape (n, num_atoms, 3)): Preconditioned noisy samples
            * t (torch.Tensor of shape (n,)): Preconditioned times
            * encodings (dict): Identity of the atoms, of shape (num_atoms,) or (n, num_atoms), and the number of
                residues
            * permutations (dict): Orderings of the atoms, of shape (num_atoms,) or (n, num_atoms)
            * mask (torch.Tensor of shape (n, num_atoms)): Real atoms of padded peptides (default is None, all of them)

        Returns:
            * cond (dict): Mask and conditioning of every block
        """
        if encodings['atom_type'].ndim == 1:
            encodings, t = {key: value[None] for key, value in encodings.items()}, t[:1]
        identity, c = self.cond_embed(**encodings, mask=mask), self.t_embedder(t)
        tokens = self.x_cond_proj(xt) + identity
        return {'mask': mask, 'blocks': [block.condition(tokens, identity, c, permutations) for block in self.blocks]}

    def forward(self, x, cond, idx=None):
        """Maps x to the latent space, row b being conditioned by x_t of row idx[b] of the cache (default is row b)"""
        log_det = 0.0
        for block, block_cond in zip(self.blocks, cond['blocks']):
            x, block_log_det = block(x, block_cond, select(block_cond['kv'], idx), cond['mask'])
            log_det = log_det + block_log_det
        return x, log_det

    @efficient_attention
    def reverse(self, z, cond, idx=None):
        """Maps z to the data space, row b being conditioned by x_t of row idx[b] of the cache (default is row b)"""
        log_det = 0.0
        for block, block_cond in zip(reversed(self.blocks), reversed(cond['blocks'])):
            z, block_log_det = block.reverse(z, block_cond, select(block_cond['kv'], idx))
            log_det = log_det + block_log_det
        return z, log_det
