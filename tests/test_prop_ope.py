"""The propagation with one pion exchange against the exact references."""
from dataclasses import replace

import numpy as np
import pytest
import scipy.linalg as la

from rlm3d.basis import Params
from rlm3d.exact2b import PairBasis
from rlm3d.exact_ope import CoupledBasis
from rlm3d.hamiltonian import two_body_terms
from rlm3d.majorana import commutes
from rlm3d.ope_estimator import OpeReference, tuned_references
from rlm3d.prop_numba import NucleonBasis, propagate
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.trotter import two_body_factors

P = Params(a=1.1, n_r=2, l_max=2, omega=4.0, c_s=(-350.0, -420.0), c_t=(-20.0, 15.0), r_0=1.2)


def dense(d, n):
    m = np.zeros((n, n))
    for (a, b), x in d.items():
        m[a, b] = x
    return m


@pytest.mark.parametrize("name", list(CHANNELS))
def test_sources_in_the_modes(name):
    """The point source is that of sources.py, and the vectors keep their overlaps and the spectrum."""
    B = CoupledBasis(P, name)
    phi = np.array([0.3, 0.2])
    point = B.mode_source(B.point_vector(phi))
    old = pair_source(P, CHANNELS[name], b=1.0)
    from rlm3d.sources import cm_wavefunction
    new = B.mode_source(B.point_vector(cm_wavefunction(B.r, 1.0)))
    n = P.n_modes
    assert np.abs(dense(old, n) - dense(new, n)).max() < 1e-13
    V = np.concatenate([B.point_vector(phi)[:, None], B.pion_vectors([0.2, 0.6], b=1.5)], axis=1)
    V = np.concatenate([V, np.random.default_rng(1).normal(size=(B.dim, 2))], axis=1)
    N = NucleonBasis(P, next(iter(point)))
    W = np.array([N.vector(B.mode_source(v)) for v in V.T]).T
    assert np.allclose(W.T @ W, V.T @ V, atol=1e-12*np.abs(V.T @ V).max())
    H = N.hamiltonian()
    c = CHANNELS[name].coupling(P)
    h = B.dense(c)
    for x, y in ((W.T @ (H @ W), V.T @ h @ V), (W.T @ (H @ (H @ W)), V.T @ h @ (h @ V))):
        assert np.abs(x - y).max() < 1e-11*np.abs(y).max()


@pytest.mark.parametrize("name", list(CHANNELS))
@pytest.mark.parametrize("l_max,n_r", [(1, 3), (2, 2)])
def test_against_the_pair_evolution(name, l_max, n_r):
    """The same Trotter circuit, without a restriction to a sector in the reference."""
    p = replace(P, l_max=l_max, n_r=n_r, c_s=-300.0, c_t=20.0)
    B = CoupledBasis(p, name)
    s = [B.mode_source(v) for v in (B.point_vector(np.ones(n_r)), *B.pion_vectors([0.4]).T)]
    N, F = NucleonBasis(p, next(iter(s[0]))), PairBasis(p)
    v, w = (np.array([X.vector(q) for q in s]) for X in (N, F))
    x, _ = propagate(N.step(0.01), v[1], 12, sinks=v)
    y = F.trotter_correlator(w[1], w, 0.01, 12)
    assert np.abs(x - y).max() < 1e-11*np.abs(y).max()


def test_factors_with_one_pion_exchange():
    """The monomials of every grouped factor commute."""
    for f in two_body_factors(two_body_terms(replace(P, l_max=1)), "grouped"):
        Q = [q for q, _ in f.rotations]
        assert all(commutes(a, b) for i, a in enumerate(Q) for b in Q[:i])


def test_trotter_error_and_couplings():
    """The error of the correlators decreases as dt^2 with the tuned couplings of both channels."""
    p, refs = tuned_references(replace(P, a=1.0, n_r=5, l_max=1, c_s=0, c_t=0))
    for name, R in refs.items():
        assert np.allclose(CHANNELS[name].coupling(p), R.c, rtol=1e-12)
        s = [R.basis.mode_source(v) for v in R.vectors.T]
        N = NucleonBasis(p, next(iter(s[0])))
        v = np.array([N.vector(q) for q in s])
        e, u = la.eigh(R.basis.dense(R.c))
        a = u.T @ R.vectors
        exact = a.T @ (np.exp(-1j*0.08*e)[:, None]*a[:, [1]])
        err = [np.abs(propagate(N.step(0.08/n), v[1], n, sinks=v)[0][-1] - exact[:, 0]).max()
               for n in (32, 64, 128)]
        assert np.allclose(np.log2(np.divide(err[:-1], err[1:])), 2, atol=0.15)
