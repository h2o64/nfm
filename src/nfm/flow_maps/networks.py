# DiTs over the atoms, with a bond-graph attention bias, for the velocity field and the flow maps

# Libraries
import math
import torch
import torch.nn.functional as F


def remove_mean(x):
    """Removes the centroid of x of shape (batch_size, num_atoms, 3)"""
    return x - x.mean(dim=1, keepdim=True)


def sinusoidal_embedding(t, dim):
    """Embeds the times t of shape (batch_size,) with dim cosines and sines of geometric frequencies"""
    freqs = 10000 ** (-torch.arange(dim // 2, device=t.device, dtype=torch.float32) / (dim // 2))
    args = torch.outer(t.float(), freqs)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def modulate(x, shift, scale):
    """AdaLN modulation of tokens of shape (batch_size, num_tokens, channels)"""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AttentionWithTopoBias(torch.nn.Module):
    """Self-attention whose logits are biased per head by the bond-graph distances"""

    def __init__(self, d_model, nhead):
        """Builds the layer

        Args:
            * d_model (int): Width
            * nhead (int): Number of heads
        """
        super().__init__()
        self.nhead = nhead
        self.q_proj = torch.nn.Linear(d_model, d_model)
        self.k_proj = torch.nn.Linear(d_model, d_model)
        self.v_proj = torch.nn.Linear(d_model, d_model)
        self.out_proj = torch.nn.Linear(d_model, d_model)

    def forward(self, x, topo_bias):
        """Attends over the atoms, topo_bias being of shape (num_atoms, num_atoms, nhead)"""
        batch_size, num_atoms, d_model = x.shape
        q = self.q_proj(x).view(batch_size, num_atoms, self.nhead, -1)
        k = self.k_proj(x).view(batch_size, num_atoms, self.nhead, -1)
        v = self.v_proj(x).view(batch_size, num_atoms, self.nhead, -1)
        logits = torch.einsum('bnhd,bmhd->bhnm', q, k) / math.sqrt(d_model // self.nhead)
        attn = torch.softmax((logits + topo_bias.permute(2, 0, 1).unsqueeze(0)).float(), dim=-1).to(v.dtype)
        return self.out_proj(torch.einsum('bhnm,bmhd->bnhd', attn, v).reshape(batch_size, num_atoms, d_model))


class DiTBlock(torch.nn.Module):
    """AdaLN-Zero block of the velocity field, with affine LayerNorms"""

    def __init__(self, d_model, nhead):
        """Builds the block

        Args:
            * d_model (int): Width
            * nhead (int): Number of heads
        """
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.attn = AttentionWithTopoBias(d_model, nhead)
        self.norm2 = torch.nn.LayerNorm(d_model)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(d_model, 4 * d_model),
            torch.nn.GELU(approximate='tanh'),
            torch.nn.Linear(4 * d_model, d_model),
        )
        self.adaLN_modulation = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(d_model, 6 * d_model))
        torch.nn.init.zeros_(self.adaLN_modulation[-1].weight)
        torch.nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, c, topo_bias):
        """Applies the block to x of shape (batch_size, num_atoms, d_model) given the time embedding c"""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), topo_bias)
        return x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))


class AtomDiT(torch.nn.Module):
    """Velocity field v(x_t, t) of flow matching, mean-free in and out"""

    def __init__(self, atom_types, bond_distances, d_model, num_blocks, nhead, time_embedding_dim):
        """Builds the network

        Args:
            * atom_types (torch.Tensor of shape (num_atoms,)): Element index of every atom
            * bond_distances (torch.Tensor of shape (num_atoms, num_atoms)): Bond-graph distances
            * d_model (int): Width
            * num_blocks (int): Number of blocks
            * nhead (int): Number of heads
            * time_embedding_dim (int): Number of sinusoidal time features
        """
        # Call the parent constructor
        super().__init__()
        self.num_atoms = atom_types.shape[0]
        self.time_embedding_dim = time_embedding_dim
        # Register everything to the buffer
        self.register_buffer('atom_type_labels_arr', atom_types)
        self.register_buffer('topo_dist_arr', bond_distances)
        # Build the embeddings
        self.emb_t_linear = torch.nn.Linear(time_embedding_dim, time_embedding_dim)
        self.time_mlp = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(time_embedding_dim, d_model))
        self.atom_embedder = torch.nn.Embedding(int(atom_types.max()) + 1, d_model)
        self.topo_embedder = torch.nn.Embedding(100, nhead)
        self.x_embedder = torch.nn.Linear(3, d_model)
        # Build the blocks and the zero-initialized readout
        self.blocks = torch.nn.ModuleList([DiTBlock(d_model, nhead) for _ in range(num_blocks)])
        self.final_norm = torch.nn.LayerNorm(d_model)
        self.final_modulation = torch.nn.Linear(d_model, 2 * d_model)
        self.final_linear = torch.nn.Linear(d_model, 3)
        for layer in [self.final_modulation, self.final_linear]:
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        """Evaluates the velocity at x of shape (batch_size, num_atoms, 3) and times t of shape (batch_size,)"""
        c = self.time_mlp(self.emb_t_linear(sinusoidal_embedding(t, self.time_embedding_dim)))
        h = self.x_embedder(remove_mean(x)) + self.atom_embedder(self.atom_type_labels_arr).unsqueeze(0)
        topo_bias = self.topo_embedder(self.topo_dist_arr)
        for block in self.blocks:
            h = block(h, c, topo_bias)
        shift, scale = self.final_modulation(F.silu(c)).chunk(2, dim=-1)
        return remove_mean(self.final_linear(modulate(self.final_norm(h), shift, scale)))


class AtomTokens(torch.nn.Module):
    """Atom tokens of the flow maps: projected coordinates plus a learned element embedding"""

    def __init__(self, atom_types, bond_distances, d_model, nhead):
        """Builds the tokenizer

        Args:
            * atom_types (torch.Tensor of shape (num_atoms,)): Element index of every atom
            * bond_distances (torch.Tensor of shape (num_atoms, num_atoms)): Bond-graph distances
            * d_model (int): Width
            * nhead (int): Number of heads of the attention bias
        """
        super().__init__()
        self.x_embedder = torch.nn.Linear(3, d_model)
        self.atom_embedder = torch.nn.Embedding(int(atom_types.max()) + 1, d_model)
        self.topo_embedder = torch.nn.Embedding(100, nhead)
        self.register_buffer('atom_type_labels_arr', atom_types)
        self.register_buffer('topo_dist_arr', bond_distances)

    def forward(self, x):
        """Tokenizes x of shape (batch_size, num_atoms, 3)"""
        return self.x_embedder(x) + self.atom_embedder(self.atom_type_labels_arr).unsqueeze(0)

    def topo_bias(self):
        """Attention bias of shape (num_atoms, num_atoms, nhead)"""
        return self.topo_embedder(self.topo_dist_arr)


class TwoTimeEmbedder(torch.nn.Module):
    """Embeds two times as SiLU-Linear of the normalized sum of their linear sinusoidal embeddings"""

    def __init__(self, d_model, time_embedding_dim):
        """Builds the embedder

        Args:
            * d_model (int): Output dimension
            * time_embedding_dim (int): Number of sinusoidal features per time
        """
        super().__init__()
        self.time_embedding_dim = time_embedding_dim
        self.linear_a = torch.nn.Linear(time_embedding_dim, time_embedding_dim)
        self.linear_b = torch.nn.Linear(time_embedding_dim, time_embedding_dim)
        self.mlp = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(time_embedding_dim, d_model))

    def forward(self, a, b):
        """Embeds the times a and b of shape (batch_size,)"""
        emb_a = self.linear_a(sinusoidal_embedding(a, self.time_embedding_dim))
        emb_b = self.linear_b(sinusoidal_embedding(b, self.time_embedding_dim))
        return self.mlp((emb_a + emb_b) / math.sqrt(2.0))


class ManualSelfAttention(torch.nn.Module):
    """Self-attention written with elementary operations, so that torch.func.jvp goes through it"""

    def __init__(self, d_model, nhead):
        """Builds the layer

        Args:
            * d_model (int): Width
            * nhead (int): Number of heads
        """
        super().__init__()
        self.nhead = nhead
        self.qkv_proj = torch.nn.Linear(d_model, 3 * d_model)
        self.out_proj = torch.nn.Linear(d_model, d_model)

    def forward(self, x, topo_bias):
        """Attends over the atoms, topo_bias being of shape (num_atoms, num_atoms, nhead)"""
        batch_size, num_atoms, d_model = x.shape
        q, k, v = [y.view(batch_size, num_atoms, self.nhead, -1).transpose(1, 2) for y in self.qkv_proj(x).chunk(3, dim=-1)]
        logits = (q @ k.transpose(-1, -2) / math.sqrt(d_model // self.nhead)).float()
        attn = torch.softmax(logits + topo_bias.permute(2, 0, 1).unsqueeze(0).float(), dim=-1).to(q.dtype)
        return self.out_proj((attn @ v).transpose(1, 2).reshape(batch_size, num_atoms, d_model))


class FlowMapBlock(torch.nn.Module):
    """AdaLN-Zero block of the flow maps, with fp32 non-affine LayerNorms"""

    def __init__(self, d_model, nhead):
        """Builds the block

        Args:
            * d_model (int): Width
            * nhead (int): Number of heads
        """
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = ManualSelfAttention(d_model, nhead)
        self.norm2 = torch.nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(d_model, 4 * d_model),
            torch.nn.GELU(approximate='tanh'),
            torch.nn.Linear(4 * d_model, d_model),
        )
        self.adaln_modulation = torch.nn.Linear(d_model, 6 * d_model)
        torch.nn.init.zeros_(self.adaln_modulation.weight)
        torch.nn.init.zeros_(self.adaln_modulation.bias)

    def forward(self, x, c, topo_bias):
        """Applies the block to x of shape (batch_size, num_atoms, d_model) given the time embedding c"""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_modulation(F.silu(c)).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), topo_bias)
        return x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))


class ReadoutHead(torch.nn.Module):
    """Zero-initialized readout of the velocity, modulated by the time embedding"""

    def __init__(self, d_model):
        """Builds the head

        Args:
            * d_model (int): Width
        """
        super().__init__()
        self.norm = torch.nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.modulation = torch.nn.Linear(d_model, 2 * d_model)
        self.linear = torch.nn.Linear(d_model, 3)
        for layer in [self.modulation, self.linear]:
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def forward(self, h, c):
        """Reads the tokens h of shape (batch_size, num_atoms, d_model) out to shape (batch_size, num_atoms, 3)"""
        shift, scale = self.modulation(F.silu(c)).chunk(2, dim=-1)
        return self.linear(modulate(self.norm(h), shift, scale))


class DivergenceHead(torch.nn.Module):
    """Zero-initialized readout of the divergence, whose blocks already carry the time conditioning"""

    def __init__(self, d_model):
        """Builds the head

        Args:
            * d_model (int): Width
        """
        super().__init__()
        self.norm = torch.nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.linear = torch.nn.Linear(d_model, 3)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, h):
        """Reads the tokens h of shape (batch_size, num_atoms, d_model) out to shape (batch_size, num_atoms, 3)"""
        return self.linear(self.norm(h))


class FlowMapDiT(torch.nn.Module):
    """Mean-free average velocity u(x_t, t, s) of the single-head flow maps (ESD, FALCON, FALCON-A)"""

    def __init__(self, atom_types, bond_distances, d_model, num_blocks, nhead, time_embedding_dim):
        """Builds the network

        Args:
            * atom_types (torch.Tensor of shape (num_atoms,)): Element index of every atom
            * bond_distances (torch.Tensor of shape (num_atoms, num_atoms)): Bond-graph distances
            * d_model (int): Width
            * num_blocks (int): Number of blocks
            * nhead (int): Number of heads
            * time_embedding_dim (int): Number of sinusoidal features per time
        """
        super().__init__()
        self.num_atoms = atom_types.shape[0]
        self.tokens = AtomTokens(atom_types, bond_distances, d_model, nhead)
        self.time_embedder = TwoTimeEmbedder(d_model, time_embedding_dim)
        self.blocks = torch.nn.ModuleList([FlowMapBlock(d_model, nhead) for _ in range(num_blocks)])
        self.head = ReadoutHead(d_model)

    def forward(self, x, t, s):
        """Evaluates the average velocity at x of shape (batch_size, num_atoms, 3) between the times t and s"""
        c = self.time_embedder(t, s)
        h = self.tokens(remove_mean(x))
        topo_bias = self.tokens.topo_bias()
        for block in self.blocks:
            h = block(h, c, topo_bias)
        return remove_mean(self.head(h, c))


class DualHeadFlowMapDiT(torch.nn.Module):
    """Mean-free average velocity u(x_t, t, s) and divergence D(x_t, t, s) of the dual-head flow maps (LSD, F2D2, SCALLOP)

    NOTE: The divergence head stacks num_blocks // 2 blocks on the shared trunk. Its output is left in ambient
    coordinates, its sum being the divergence term.
    """

    def __init__(self, atom_types, bond_distances, d_model, num_blocks, nhead, time_embedding_dim):
        """Builds the network

        Args:
            * atom_types (torch.Tensor of shape (num_atoms,)): Element index of every atom
            * bond_distances (torch.Tensor of shape (num_atoms, num_atoms)): Bond-graph distances
            * d_model (int): Width
            * num_blocks (int): Number of shared blocks
            * nhead (int): Number of heads
            * time_embedding_dim (int): Number of sinusoidal features per time
        """
        super().__init__()
        self.num_atoms = atom_types.shape[0]
        self.tokens = AtomTokens(atom_types, bond_distances, d_model, nhead)
        self.time_embedder = TwoTimeEmbedder(d_model, time_embedding_dim)
        self.trunk = torch.nn.ModuleList([FlowMapBlock(d_model, nhead) for _ in range(num_blocks)])
        self.d_blocks = torch.nn.ModuleList([FlowMapBlock(d_model, nhead) for _ in range(num_blocks // 2)])
        self.u_head = ReadoutHead(d_model)
        self.d_head = DivergenceHead(d_model)

    def forward(self, x, t, s, return_divergence=False):
        """Evaluates the heads at x between the anchor time t and the target time s, embedded as (t, s - t)

        Args:
            * x (torch.Tensor of shape (batch_size, num_atoms, 3)): Positions at time t
            * t (torch.Tensor of shape (batch_size,)): Anchor times
            * s (torch.Tensor of shape (batch_size,)): Target times
            * return_divergence (bool): Whether to evaluate the divergence head (default is False)

        Returns:
            * u (torch.Tensor of shape (batch_size, num_atoms, 3)): Average velocity
            if return_divergence:
                * d (torch.Tensor of shape (batch_size, num_atoms, 3)): Per-coordinate divergence term
        """
        c = self.time_embedder(t, s - t)
        h = self.tokens(remove_mean(x))
        topo_bias = self.tokens.topo_bias()
        for block in self.trunk:
            h = block(h, c, topo_bias)
        u = remove_mean(self.u_head(h, c))
        if not return_divergence:
            return u
        for block in self.d_blocks:
            h = block(h, c, topo_bias)
        return u, self.d_head(h)
