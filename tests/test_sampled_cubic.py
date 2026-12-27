"""Sampled densities for a product of pair functions (rlm3d/sampled_cubic.py)."""
import numpy as np

from rlm3d.alpha_cubic import Alpha, jastrow_state
from rlm3d.cubic import CubicParams
from rlm3d.probe_cubic import NucleusResponse, determinant_energy, hartree_fock, one_body, probe_operators
from rlm3d.sampled_cubic import SampledState


def test_sampled_densities():
    """The averages converge to the sums over all positions as the inverse square root of the number of samples."""
    X = Alpha(CubicParams(2.0, 2, 0.0, 0.0), (-20.0, -5.0))
    g, q = jastrow_state(X)[1], (0, 1, 1)
    R = NucleusResponse(X, g, q)
    _, right, J = probe_operators(X.p, q, R.h)
    state = SampledState(X.p, X.pair_function)
    errors = []
    for samples in (4000, 256000):
        positions, rate = state.sample(samples, 3)
        assert 0.1 < rate < 0.9
        rho = state.density(positions)
        out = state.expectations(positions, np.diag(right), J)
        assert abs(np.trace(rho) - 1) < 1e-12
        errors.append([np.linalg.norm(a - b)/np.linalg.norm(b) for a, b in [(rho, R.rho)] + [(getattr(x, k), getattr(y, k)) for x, y in zip(out, R.values["exact"]) for k in ("one", "two")]])
    errors = np.array(errors)
    assert errors[1].max() < 0.02 and np.all(errors[1] < errors[0]/3)


def test_hartree_fock():
    """For a filled shell the energy is a minimum with respect to small changes of the orbitals."""
    p, rng = CubicParams(2.0, 3, 0.0, 0.0), np.random.default_rng(0)
    h, V, c = one_body(p), Alpha(p, (5.0, -20.0)).V, np.array(p.coordinates())
    x = (c + 1) % 3 - 1
    s = np.exp(-(x**2).sum(axis=1)/2)
    for n in (1, 4):
        q = np.linalg.qr(np.array([s, x[:, 0]*s, x[:, 1]*s, x[:, 2]*s][:n]).T)[0]
        phi, E = hartree_fock(h, V, n, q @ q.T)
        assert np.abs(phi.T @ phi - np.eye(n)).max() < 1e-12
        for _ in range(5):
            other = np.linalg.qr(phi + 1e-3*rng.normal(size=phi.shape))[0]
            assert determinant_energy(h, V, other @ other.T) > E - 1e-7
