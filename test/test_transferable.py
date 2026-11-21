# Test the transferable StarFlows and TarFlow: round trip, cached conditioning and padding

# Libraries
import pytest
import torch
from transferable_samplers.data.transforms.padding import PaddingTransform
from nfm.flows.transferable_starflow import TransferableStarFlow, ConditionalTransferableStarFlow
from nfm.flows.transferable_tarflow import ConditionalTransferableTarFlow

# Small conditional flows
CONDITIONAL_FLOWS = [
    lambda: ConditionalTransferableStarFlow(64, [1, 1, 2], ['a', 'b', 'c'], 2),
    lambda: ConditionalTransferableStarFlow(64, [1, 1, 2], ['a', 'b', 'c'], 2, identity_blocks='top'),
    lambda: ConditionalTransferableTarFlow(64, 3, ['a', 'b', 'c'], 2),
]


def build_peptide(num_atoms):
    """Random identity and orderings of a peptide of three residues"""
    encodings = {
        'atom_type': torch.randint(1, 128, (num_atoms,)),
        'aa_type': torch.randint(1, 64, (num_atoms,)),
        'aa_pos': torch.randint(1, 4, (num_atoms,)),
        'seq_len': torch.tensor([3]),
    }
    permutations = {key: torch.randperm(num_atoms) for key in ['a', 'b', 'c']}
    return encodings, permutations


def perturb(flow):
    """Moves the zero-initialized layers of a flow off the identity"""
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return flow


@pytest.mark.parametrize('build', CONDITIONAL_FLOWS)
def test_round_trip(build):
    """The reverse map inverts the forward map, and gathering the cache matches conditioning on repeated rows"""
    torch.manual_seed(0)
    flow = perturb(build())
    encodings, permutations = build_peptide(7)
    x, xt, t = torch.randn(6, 7, 3), torch.randn(3, 7, 3), torch.full((3,), 0.3)
    idx = torch.arange(3).repeat_interleave(2)
    # Invert the map
    cond = flow.condition(xt, t, encodings, permutations)
    z, log_det = flow(x, cond, idx)
    x_, log_det_ = flow.reverse(z, cond, idx)
    torch.testing.assert_close(x_, x, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(log_det_, -log_det, atol=1e-4, rtol=1e-4)
    # Condition on the repeated rows
    z_, log_det_ = flow(x, flow.condition(xt[idx], t[idx], encodings, permutations))
    torch.testing.assert_close(z_, z, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(log_det_, log_det, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('build', CONDITIONAL_FLOWS)
def test_padding(build):
    """A batch of peptides padded as in training maps their real atoms as each peptide alone"""
    torch.manual_seed(0)
    flow = perturb(build())
    padding = PaddingTransform(9)
    t = torch.tensor([0.3, -0.5])
    padded, zs, log_dets = [], [], []
    for b, num_atoms in enumerate([7, 5]):
        encodings, permutations = build_peptide(num_atoms)
        x, xt = torch.randn(num_atoms, 3), torch.randn(num_atoms, 3)
        # Map the peptide alone
        z, log_det = flow(x[None], flow.condition(xt[None], t[b:b + 1], encodings, permutations))
        zs.append(z[0])
        log_dets.append(log_det[0])
        # Pad it, the padded atoms of x_t being noisy as in training
        padded.append({**padding({'x': x, 'encodings': encodings, 'permutations': permutations}),
                       'xt': torch.cat([xt, torch.randn(9 - num_atoms, 3)])})
    # Map the padded batch
    batch = {key: torch.stack([p[key] for p in padded]) for key in ['x', 'xt', 'mask']}
    encodings, permutations = [{key: torch.stack([p[name][key] for p in padded]) for key in padded[0][name]}
                               for name in ['encodings', 'permutations']]
    z, log_det = flow(batch['x'], flow.condition(batch['xt'], t, encodings, permutations, batch['mask']))
    for b, num_atoms in enumerate([7, 5]):
        torch.testing.assert_close(z[b, :num_atoms], zs[b], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(log_det[b], log_dets[b], atol=1e-5, rtol=1e-5)
    assert (z[~batch['mask']] == 0).all()


def test_unconditional():
    """The reverse map inverts the forward map, and padding leaves the real atoms unchanged"""
    torch.manual_seed(0)
    flow = perturb(TransferableStarFlow(64, [1, 1, 2], ['a', 'b', 'c']))
    encodings, permutations = build_peptide(7)
    x = torch.randn(4, 7, 3)
    # Invert the map
    z, log_det = flow(x, permutations, encodings)
    x_, log_det_ = flow.reverse(z, permutations, encodings, return_logdet=True)
    torch.testing.assert_close(x_, x, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(log_det_, -log_det, atol=1e-4, rtol=1e-4)
    # Pad the peptide
    padded = PaddingTransform(9)({'x': x[0], 'encodings': encodings, 'permutations': permutations})
    batch = lambda value: value[None].expand(4, *value.shape)
    z_, log_det_ = flow(torch.stack([PaddingTransform(9).pad_data(row) for row in x]),
                        {key: batch(value) for key, value in padded['permutations'].items()},
                        {key: batch(value) for key, value in padded['encodings'].items()}, batch(padded['mask']))
    torch.testing.assert_close(z_[:, :7], z, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(log_det_, log_det, atol=1e-5, rtol=1e-5)
