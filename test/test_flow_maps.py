# Test that every flow-matching and flow-map loss backpropagates

# Libraries
import pytest
import torch
from nfm.flow_maps.model import FlowMatching, FALCON, FALCON_A, F2D2, SCALLOP
from nfm.flow_maps.networks import AtomDiT, FlowMapDiT, DualHeadFlowMapDiT


def build(network, num_atoms=5):
    """Builds a small network moved off its zero initialization"""
    atom_types = torch.tensor([0, 1, 1, 2, 0])[:num_atoms]
    bond_distances = (torch.arange(num_atoms)[:, None] - torch.arange(num_atoms)[None]).abs()
    net = network(atom_types, bond_distances, 32, 2, 2, 8)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return net


@pytest.mark.parametrize('name', ['flow_matching', 'esd', 'falcon', 'falcon_a', 'lsd', 'f2d2', 'scallop'])
def test_loss(name):
    """The loss is finite and reaches the parameters"""
    torch.manual_seed(0)
    teacher = build(AtomDiT).requires_grad_(False)
    model = {
        'flow_matching': lambda: FlowMatching(build(AtomDiT)),
        'esd': lambda: FALCON(build(FlowMapDiT), teacher, pretrain=True),
        'falcon': lambda: FALCON(build(FlowMapDiT), teacher),
        'falcon_a': lambda: FALCON_A(build(FlowMapDiT), teacher),
        'lsd': lambda: F2D2(build(DualHeadFlowMapDiT), teacher, pretrain=True),
        'f2d2': lambda: F2D2(build(DualHeadFlowMapDiT), teacher),
        'scallop': lambda: SCALLOP(build(DualHeadFlowMapDiT), teacher),
    }[name]()
    loss = model(torch.randn(16, 5, 3))
    loss.mean().backward()
    assert loss.shape == (16,) and torch.isfinite(loss).all()
    assert all(p.grad is not None for p in model.net.trunk.parameters()) if name == 'lsd' else \
        all(p.grad is not None for p in model.parameters())

