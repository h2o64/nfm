# Test the conditional flows: round trip, log-determinants and cached conditioning

# Libraries
import pytest
import torch
from nfm.flows.tarflow import ConditionalTarFlow
from nfm.flows.starflow import ConditionalStarFlow


def perturb(flow):
    """Moves the zero-initialized layers of a flow off the identity"""
    with torch.no_grad():
        for p in flow.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return flow


@pytest.mark.parametrize('build', [
    lambda: ConditionalTarFlow(5, 64, 2, 2, 2),
    lambda: ConditionalStarFlow(5, 64, [1, 1, 2], 'crossatt'),
    lambda: ConditionalStarFlow(5, 64, [1, 1, 2], 'prefix'),
])
def test_conditional_flow(build):
    """The reverse map inverts the forward map, and gathering the cache matches conditioning on repeated rows"""
    torch.manual_seed(0)
    flow = perturb(build())
    x, xt, t = torch.randn(6, 5, 3), torch.randn(3, 5, 3), torch.rand(3)
    idx = torch.arange(3).repeat_interleave(2)
    # Invert the map
    cond = flow.condition(xt, t)
    z, log_det = flow(x, cond, idx)
    x_, log_det_ = flow.reverse(z, cond, idx)
    torch.testing.assert_close(x_, x, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(log_det_, -log_det, atol=1e-4, rtol=1e-4)
    # Condition on the repeated rows
    z_, log_det_ = flow(x, flow.condition(xt[idx], t[idx]))
    torch.testing.assert_close(z_, z, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(log_det_, log_det, atol=1e-5, rtol=1e-5)

