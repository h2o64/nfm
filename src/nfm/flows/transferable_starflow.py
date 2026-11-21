# StarFlows of Prose over peptides of any length, unconditional and conditional on x_t

# Libraries
import torch
from transferable_samplers.nn.embedder import ConditionalEmbedder
from .common import efficient_attention, TimestepEmbedder, SelfAttention, CrossAttention, RMSNorm, KVCache, \
    ProseLayer, select, affine_head, rope_angles, permute


class MetaBlock(torch.nn.Module):
    """Autoregressive affine coupling over the atoms of a peptide in one of its orderings, started by a learned token"""

    def __init__(self, channels, num_layers, ordering, modulated=True, cross_attn_every=None):
        """Builds the block

        Args:
            * channels (int): Width
            * num_layers (int): Number of layers
            * ordering (str): Key of the ordering of the atoms in the permutations of a peptide
            * modulated (bool): Whether the layers are modulated by a conditioning (default is True)
            * cross_attn_every (int): Period of the layers attending to x_t, starting at the first one (default is
                None, no attention to x_t)
        """
        # Call the parent constructor
        super().__init__()
        self.ordering = ordering
        # Build the projections
        self.proj_in = torch.nn.Linear(3, channels)
        self.sos_embed = torch.nn.Parameter(torch.randn(1, 1, 3))
        if cross_attn_every is not None:
            self.x_cond_proj = torch.nn.Linear(3, channels)
            self.proj_cond = torch.nn.Linear(channels, channels)
        self.layers = torch.nn.ModuleList([
            ProseLayer(
                channels, SelfAttention(channels, 64, norm=True, qk_norm=True),
                CrossAttention(channels, 64, norm=True, qk_norm=True)
                if cross_attn_every is not None and i % cross_attn_every == 0 else None,
                modulated,
            )
            for i in range(num_layers)
        ])
        # Build the zero-initialized output head
        self.final_norm = RMSNorm(channels)
        self.proj_out = torch.nn.Linear(channels, 6)
        torch.nn.init.zeros_(self.proj_out.weight)
        torch.nn.init.zeros_(self.proj_out.bias)

    def condition(self, permutations, identity=None, c=None, xt=None):
        """Conditioning of the block: ordering, modulations and keys and values of x_t

        NOTE: The keys of x_t are the projected noisy atom plus its projected identity, rotated by their slot in the
        ordering of the block. A query meets the key of its own atom at offset 0, which tells apart the atoms that
        share an identity.

        Args:
            * permutations (dict): Orderings of the atoms, of shape (num_atoms,) or (n, num_atoms)
            * identity (torch.Tensor of shape (n or 1, num_atoms, channels)): Identity of every atom (default is None)
            * c (torch.Tensor of shape (n or 1, channels)): Time embedding (default is None)
            * xt (torch.Tensor of shape (n, num_atoms, 3)): Preconditioned noisy samples, for the block attending to
                x_t (default is None)

        Returns:
            * cond (dict): 'perm', 'mods' (one per layer, None without conditioning) and, with the attention to x_t,
                'kv' (None for the layers without it)
        """
        perm = permutations[self.ordering]
        cond = {'perm': perm, 'mods': [None] * len(self.layers)}
        # Modulate the layers by the identity of every atom, the time shared by the atoms, or both
        if identity is not None:
            identity = permute(identity, perm)
            tokens = identity if c is None else identity + c[:, None]
            cond['mods'] = [layer.modulation(tokens) for layer in self.layers]
        elif c is not None:
            cond['mods'] = [layer.modulation(c[:, None]) for layer in self.layers]
        # Project x_t
        if hasattr(self, 'x_cond_proj'):
            tokens = self.x_cond_proj(permute(xt, perm)) + self.proj_cond(identity)
            angles = rope_angles(xt.shape[1], 64, xt.device)
            cond['kv'] = [
                layer.cross_attn.project_kv(tokens, angles) if hasattr(layer, 'cross_attn') else None
                for layer in self.layers
            ]
        return cond

    def forward(self, x, cond, kv=None, mask=None):
        """Maps x to z = (x - shift) / scale

        Args:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Input
            * cond (dict): Conditioning of the block
            * kv (list): Keys and values of x_t of every layer, one row per row of x (default is None)
            * mask (torch.Tensor of shape (batch_size, num_atoms)): Real atoms, the padded ones being last in every
                ordering (default is None, all of them)

        Returns:
            * z (torch.Tensor of shape (batch_size, num_atoms, 3)): Output, zero on the padded atoms
            * log_det (torch.Tensor of shape (batch_size,)): Log-determinant of the Jacobian
        """
        perm = cond['perm']
        x = permute(x, perm)
        mask = None if mask is None else permute(mask, perm)
        h = self.proj_in(torch.cat([self.sos_embed.expand(x.shape[0], -1, -1), x[:, :-1]], dim=1))
        angles = rope_angles(x.shape[1], 64, x.device)
        kv = kv if kv is not None else [None] * len(self.layers)
        for layer, mod, kv_layer in zip(self.layers, cond['mods'], kv):
            h = layer(h, mod, angles, cross_kv=kv_layer, cross_mask=mask, cross_angles=angles)
        scale, shift = affine_head(self.proj_out(self.final_norm(h)), 4.0)
        z, log_scale = (x - shift) / scale, torch.log(scale)
        if mask is not None:
            z, log_scale = z * mask[..., None], log_scale * mask[..., None]
        return permute(z, perm.argsort(dim=-1)), -log_scale.sum(dim=(1, 2))

    def reverse(self, z, cond, kv=None):
        """Maps z to x = z * scale + shift atom by atom

        Args:
            * z (torch.Tensor of shape (batch_size, num_atoms, 3)): Input
            * cond (dict): Conditioning of the block
            * kv (list): Keys and values of x_t of every layer, one row per row of z (default is None)

        Returns:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Output
            * log_det (torch.Tensor of shape (batch_size,)): Log-determinant of the Jacobian
        """
        perm = cond['perm']
        z = permute(z, perm)
        x = torch.empty_like(z)
        batch_size, num_atoms, _ = z.shape
        angles = rope_angles(num_atoms, 64, z.device)
        kv = kv if kv is not None else [None] * len(self.layers)
        caches = [KVCache(num_atoms) for _ in self.layers]
        log_det = torch.zeros(batch_size, device=z.device)
        for i in range(num_atoms):
            h = self.proj_in(self.sos_embed.expand(batch_size, -1, -1) if i == 0 else x[:, i - 1:i])
            # Run the layers, a modulation shared by the atoms having a single token
            for layer, mod, kv_layer, cache in zip(self.layers, cond['mods'], kv, caches):
                mod = mod if mod is None or mod.shape[1] == 1 else mod[:, i:i + 1]
                h = layer(h, mod, angles[i:i + 1], cross_kv=kv_layer, cross_angles=angles[i:i + 1], cache=cache)
            scale, shift = affine_head(self.proj_out(self.final_norm(h)), 4.0)
            x[:, i:i + 1] = z[:, i:i + 1] * scale + shift
            log_det += torch.log(scale).sum(dim=(1, 2))
        return permute(x, perm.argsort(dim=-1)), log_det


class TransferableStarFlow(torch.nn.Module):
    """Unconditional StarFlow of Prose mapping x to N(0, I) given the identity of the peptide

    The identity of every atom (atom type, residue type and position, number of residues) modulates the layers of the
    top block, the first one when sampling, the other blocks being plain StarFlow blocks. The interface is the one of
    the transferable TarFlow of transferable_samplers, except that unbatched encodings and permutations describe one
    peptide shared by every row, whose modulations are computed once and broadcast over the rows.
    """

    def __init__(self, channels, layers_per_block, orderings):
        """Builds the flow

        Args:
            * channels (int): Width
            * layers_per_block (list of int): Number of layers of every block, the last one being the top
            * orderings (list of str): Ordering of the atoms of every block
        """
        super().__init__()
        self.cond_embed = ConditionalEmbedder(channels, channels, sinusoid_div_value=1000.0)
        num_blocks = len(layers_per_block)
        self.blocks = torch.nn.ModuleList([
            MetaBlock(channels, layers_per_block[i], orderings[i], i == num_blocks - 1) for i in range(num_blocks)
        ])

    def condition(self, encodings, permutations, mask=None):
        """Conditioning of every block, the identity of the atoms going to the top one"""
        if encodings['atom_type'].ndim == 1:
            encodings = {key: value[None] for key, value in encodings.items()}
        identity = self.cond_embed(**encodings, mask=mask)
        return [block.condition(permutations, identity if block is self.blocks[-1] else None) for block in self.blocks]

    def forward(self, x, permutations, encodings, mask=None):
        """Maps x to the latent space

        Args:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Input
            * permutations (dict): Orderings of the atoms, of shape (num_atoms,) or (batch_size, num_atoms)
            * encodings (dict): Identity of the atoms, of shape (num_atoms,) or (batch_size, num_atoms), and the number
                of residues
            * mask (torch.Tensor of shape (batch_size, num_atoms)): Real atoms of padded peptides (default is None)

        Returns:
            * z (torch.Tensor of shape (batch_size, num_atoms, 3)): Output, zero on the padded atoms
            * log_det (torch.Tensor of shape (batch_size,)): Log-determinant of the Jacobian
        """
        log_det = 0.0
        for block, cond in zip(self.blocks, self.condition(encodings, permutations, mask)):
            x, block_log_det = block(x, cond, mask=mask)
            log_det = log_det + block_log_det
        return x, log_det

    @efficient_attention
    def reverse(self, z, permutations, encodings, return_logdet=False):
        """Maps z to the data space, with the permutations and the encodings of an unpadded peptide"""
        log_det = 0.0
        for block, cond in zip(reversed(self.blocks), reversed(self.condition(encodings, permutations))):
            z, block_log_det = block.reverse(z, cond)
            log_det = log_det + block_log_det
        if return_logdet:
            return z, log_det
        return z


class ConditionalTransferableStarFlow(torch.nn.Module):
    """Conditional StarFlow of Prose mapping x_0 to N(0, I) given (x_t, t) and the identity of the peptide

    The time and the identity of every atom (atom type, residue type and position, number of residues) modulate every
    layer, the identity reaching every block or only the top one, the first one when sampling, where x_t enters by
    cross-attention. Positions are rotary, so that the flow takes peptides of any length.
    """

    def __init__(self, channels, layers_per_block, orderings, cross_attn_every, identity_blocks='all'):
        """Builds the flow

        Args:
            * channels (int): Width
            * layers_per_block (list of int): Number of layers of every block, the last one being the top
            * orderings (list of str): Ordering of the atoms of every block
            * cross_attn_every (int): Period of the layers of the top block attending to x_t
            * identity_blocks (str): Blocks modulated by the identity, 'all' or 'top' (default is 'all')
        """
        assert identity_blocks in ['all', 'top']
        super().__init__()
        self.identity_blocks = identity_blocks
        self.cond_embed = ConditionalEmbedder(channels, channels, sinusoid_div_value=1000.0)
        self.t_embedder = TimestepEmbedder(channels)
        num_blocks = len(layers_per_block)
        self.blocks = torch.nn.ModuleList([
            MetaBlock(channels, layers_per_block[i], orderings[i]) for i in range(num_blocks - 1)
        ] + [
            MetaBlock(channels, layers_per_block[-1], orderings[num_blocks - 1], cross_attn_every=cross_attn_every)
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
        top = self.blocks[-1]
        return {'mask': mask, 'blocks': [
            block.condition(permutations, identity if self.identity_blocks == 'all' or block is top else None, c, xt)
            for block in self.blocks
        ]}

    def forward(self, x, cond, idx=None):
        """Maps x to the latent space, row b being conditioned by x_t of row idx[b] of the cache of an unbatched
        peptide (default is row b)"""
        log_det = 0.0
        for block, block_cond in zip(self.blocks, cond['blocks']):
            x, block_log_det = block(x, block_cond, select(block_cond.get('kv'), idx), cond['mask'])
            log_det = log_det + block_log_det
        return x, log_det

    @efficient_attention
    def reverse(self, z, cond, idx=None):
        """Maps z to the data space, row b being conditioned by x_t of row idx[b] of the cache of an unbatched
        peptide (default is row b)"""
        log_det = 0.0
        for block, block_cond in zip(reversed(self.blocks), reversed(cond['blocks'])):
            z, block_log_det = block.reverse(z, block_cond, select(block_cond.get('kv'), idx))
            log_det = log_det + block_log_det
        return z, log_det
