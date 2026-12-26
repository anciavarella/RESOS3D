"""Pair operators with a mean field from the other pair on the cubic lattice (rlm3d/pair_cubic.py)."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply

from rlm3d.cubic import hamiltonian_terms, lattice_params, quantum_number_codes
from rlm3d.pair_cubic import PairField, TwoDeuterons, correlator, momentum_correlator, value
from rlm3d.pair_field import PairRankThree
from rlm3d.prop_numba import NucleonBasis
from rlm3d.separate_field import SparseSectors, derivative


@pytest.fixture(scope="module")
def system():
    p = lattice_params(3.0, 2)
    D = TwoDeuterons(p)
    F = np.exp(-(D.distances() - 3)**2/8)
    modes = [j for j in range(p.n_modes) if j % 4 < 2]
    index = {j: i for i, j in enumerate(modes)}
    terms = [t._replace(cre=tuple(index[j] for j in t.cre), ann=tuple(index[j] for j in t.ann)) for t in hamiltonian_terms(p) if all(j in index for j in t.cre + t.ann)]
    S = SparseSectors(terms, len(modes), 4)
    return p, D, F, D.source(F), S, PairRankThree(S, modes, SimpleNamespace(l_max=0, modes_per_radius=4))


def with_kinetic(E, t, x, y, rho):
    a, b = E.derivative(x, y, rho)
    a = a - 1j*(t @ x + x @ t.T)
    if y is not None:
        b = b + 1j*(np.einsum("bk,kijm->bijm", t, y) - np.einsum("ai,kajm->kijm", t, y) - np.einsum("aj,kiam->kijm", t, y) - np.einsum("am,kija->kijm", t, y))
    return a, b


def test_equation_of_motion(system):
    """The equations agree with those of pair_field.py for rank 3 and with the general form of separate_field.py for rank 2."""
    p, D, _, _, S, Q = system
    N, rng = D.N, np.random.default_rng(0)
    random = lambda *n: rng.normal(size=n) + 1j*rng.normal(size=n)
    x, y, r = random(N, N), random(N, N, N, N), random(N, N)
    x, y, r = x + x.T, y - y.transpose(0, 2, 1, 3), (r + r.conj().T)/3
    E = PairField(D, 0.01)
    for rho in (None, r):
        Q.set(rho, (0, 0))
        for a, b in zip(with_kinetic(E, Q.t, x, y, rho), Q.derivative(x, y)):
            assert np.abs(a - b).max() < 1e-12*np.abs(b).max()
        full = None if rho is None else np.where(Q.species[:, None] == Q.species, r[np.ix_(Q.orbital, Q.orbital)], 0)
        ref = derivative(S, 2, {2: Q.tensors(x, 0*y)[2]}, 2, 2 if rho is None else 3, full)[2]
        assert np.abs(Q.tensors(with_kinetic(E, Q.t, x, None, rho)[0], 0*y)[2] - ref).max() < 1e-12*np.abs(ref).max()


def test_deuterons(system):
    p, D, _, _, _, Q = system
    N = D.N
    x = D.bra((0, 0, 0))
    e, u = np.linalg.eigh(np.kron(Q.t, np.eye(N)) + np.kron(np.eye(N), Q.t) + D.g*np.diag(np.eye(N).ravel()))
    assert np.abs(((x.ravel() @ u)*np.exp(-0.3j*e) @ u.T).reshape(N, N) - D.bra((0, 0, 0), 0.3)).max() < 1e-12
    assert np.abs(x - x.T).max() < 1e-14 and np.sum(np.abs(x)**2) == pytest.approx(1)
    assert np.abs(D.bra((0, 1, 1), 0.2) - D.shift(D.bra((0, 0, 0), 0.2), (0, 1, 1))).max() < 1e-14
    assert sum(n for _, n in D.orbits()) == N


def test_correlator(system):
    """The exact reference against the state of four nucleons, and the order in time of the error with and without the field."""
    p, D, F, source, _, _ = system
    terms = {}
    for (i, j, m, n), v in np.ndenumerate(source):
        if i < j and m < n and abs(v) > 1e-14:
            modes = [4*i, 4*j, 4*m + 1, 4*n + 1]
            swaps = sum(modes[a] > modes[b] for a in range(4) for b in range(a + 1, 4))
            terms[tuple(sorted(modes))] = (-1)**swaps*v
    B = NucleonBasis(p, next(iter(terms)), codes=quantum_number_codes(p))
    v, times = B.vector(terms), np.linspace(0, 0.04, 3)
    ref = expm_multiply(-1j*B.hamiltonian(hamiltonian_terms(p)), v.astype(complex), start=0, stop=0.04, num=3) @ v
    exact = D.exact(source, times, 8)
    assert np.abs(exact - ref/ref[0]).max() < 1e-6
    assert D.norm(F, source) == pytest.approx(correlator(D, F, 2, "none", 0.01, 0, source=source, relative=False)[0].real)
    err = {f: np.abs(correlator(D, F, 3, f, 0.005, 8, 4, source) - exact) for f in ("none", "second", "both")}
    assert err["none"][2] > 0.03 and err["second"][2] < 0.1*err["none"][2] and err["both"][2] < err["none"][2]
    assert err["second"][2] > 2.5*err["second"][1]                  # the error starts at the order t^2
    single = correlator(D, F, 3, "second", 0.005, 8, 4, source, dtype=np.complex64)
    assert np.abs(np.abs(single - exact) - err["second"]).max() < 1e-5
    assert np.abs(value(D.bra((0, 0, 0)), D.bra((0, 0, 1)), None, source)) > 0


def test_momentum_form(system):
    """A deuteron with a definite momentum is stationary with a uniform density, and the correlator without a field is that of the sum over the positions."""
    p, D, _, _, _, _ = system
    for P in ((0, 0, 0), (0, 1, 1)):
        x, y = D.momentum_bra(P), D.momentum_bra(P, 0.3)
        assert np.abs(y - np.exp(-0.3j*D.energy[P])*x).max() < 1e-14 and np.sum(np.abs(x)**2) == pytest.approx(1)
        assert np.allclose(np.diag(x @ x.conj().T).real, 1/D.N)
    F = np.ones(D.N)
    for rank in (2, 3):
        a = momentum_correlator(D, (0, 0, 0), rank, "none", 0.01, 4)
        assert np.abs(a - correlator(D, F, rank, "none", 0.01, 4)).max() < 1e-12
    exact = D.exact(D.source(F), 0.01*np.arange(5), 4)
    error = {f: np.abs(momentum_correlator(D, (0, 0, 0), 3, f, 0.01, 4) - exact)[-1] for f in ("none", "second", "both")}
    assert error["second"] < error["none"]
