"""Tests of rlm3d/pair_large.py against the dense form of pair_cubic.py in dd_truncated.py."""
import numpy as np
import pytest

from rlm3d.dd_channels import breakup_energies, channel_state, scattering_params, shells
from rlm3d.dd_truncated import Evolution, parse
from rlm3d.pair_large import LargePairs


@pytest.mark.parametrize("field", ["none", "second", "both"])
@pytest.mark.parametrize("a, L", [(3.0, 3), (4.0, 2)])
def test_correlators(a, L, field):
    p = scattering_params(a, L, 2)
    dd, (keys, E) = shells(p, "dd"), breakup_energies(p)
    final = np.array([channel_state(p, "dd", s).ravel() for s in dd] + [channel_state(p, "dpn", k).ravel() for k in keys])
    P = LargePairs(p, 0.01, field)
    found = P.correlators([0, 1, 2], 20, 5)
    exact = Evolution(p, 2, parse(f"pair:2:{field}"), "deuteron", dd[:3], 0.01, 20, every=5, final=final).states.transpose(0, 2, 1)
    assert np.abs(found - exact).max() < 1e-12
    assert np.abs(exact[-1] - exact[0]).max() > 0.01
    assert np.allclose(P.energies(), np.concatenate([[s.energy for s in dd], E]))
    assert np.allclose(P.correlators([1], 5, 5, breakup=False)[:, :, 0], found[:2, :len(dd), 1], atol=1e-12)
