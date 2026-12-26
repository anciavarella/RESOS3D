"""Two deuterons from separately evolved operators c(t) (rlm3d/dd_separate.py), compared with the operators in the Fock basis and with the exact evolution."""
import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply

from rlm3d.dd_propagation import interaction_terms, pair_source
from rlm3d.dd_separate import SeparateDeuterons
from rlm3d.exact4b import TwoDeuterons
from rlm3d.hamiltonian import one_body_terms
from rlm3d.separate_field import Sectors, SparseSectors, cluster, derivative, fast_derivative
from tests.test_exact4b import setup, wave


def exact(T, F, times):
    H = np.array([T.apply(T.project(x)) for x in np.eye(T.dim)]).T
    e, u = np.linalg.eigh((H + H.T)/2)
    return np.array([2*((F @ u)*np.exp(-1j*e*t)) @ (u.T @ np.array([T.project(x) for x in F]).T) for t in times])


def operators(p, c, rank, dt, n_steps):
    """<0| O(t) O^dag |0> with the tensors of c(t) up to a rank, where the operators act in the order p1, n1, p2, n2."""
    S, d = pair_source(p, c), p.modes_per_radius
    modes = [j for j in range(p.n_modes) if j % 4 < 2]
    index = {j: i for i, j in enumerate(modes)}
    terms = [t for t in one_body_terms(p) if t.cre[0] in index] + interaction_terms(p, c, ((0, 1),))
    terms = [t._replace(cre=tuple(index[j] for j in t.cre), ann=tuple(index[j] for j in t.ann)) for t in terms]
    B = SparseSectors(terms, len(modes), 4)
    one = [cluster(B, (i,), rank) for i in range(len(modes))]
    O = lambda n, k, kind: index[n*d + 4*k + kind]
    pairs = {}                  # the bra with the pair (p1, n1) for the operators p2 and n2
    for n, a, b, m, x, y in np.argwhere(np.abs(S) > 1e-14).tolist():
        psi = pairs.setdefault((O(m, x, 0), O(m, y, 1)), np.zeros(B.dim[2], complex))
        psi += S[n, a, b, m, x, y]*B.multiply(1, B.multiply(1, np.ones(1, complex), 0, {1: one[O(n, a, 0)][1]}), 1, {1: one[O(n, b, 1)][1]})

    def bra(x, t):
        by_last = {}
        for (i, j), psi in pairs.items():
            psi = expm_multiply(-1j*t*B.h[2], psi)
            by_last[j] = by_last.get(j, 0) + B.multiply(1, psi, 2, x[i])
        return sum(B.multiply(1, psi, 3, x[j]) for j, psi in by_last.items())
    start = bra(one, 0.0)
    for _ in range(n_steps):
        for i, y in enumerate(one):
            add = lambda h, z: {r: y[r] + h*z[r] for r in y}
            k1 = fast_derivative(B, y, rank)
            k2 = fast_derivative(B, add(dt/2, k1), rank)
            k3 = fast_derivative(B, add(dt/2, k2), rank)
            k4 = fast_derivative(B, add(dt, k3), rank)
            one[i] = {r: y[r] + dt/6*(k1[r] + 2*k2[r] + 2*k3[r] + k4[r]) for r in y}
    return bra(one, dt*n_steps) @ start/(start @ start)


def pair_operator(p, c, rank, t, n_steps=10):
    """The same for the product c(p2) c(n2) (t) as one operator up to a rank, with the exact bra of the pair (p1, n1). The value at t = 0 is also returned."""
    S, d = pair_source(p, c), p.modes_per_radius
    modes = [j for j in range(p.n_modes) if j % 4 < 2]
    index = {j: i for i, j in enumerate(modes)}
    terms = [t for t in one_body_terms(p) if t.cre[0] in index] + interaction_terms(p, c, ((0, 1),))
    terms = [t._replace(cre=tuple(index[j] for j in t.cre), ann=tuple(index[j] for j in t.ann)) for t in terms]
    B, O = Sectors(terms, len(modes), 4), lambda n, k, kind: index[n*d + 4*k + kind]
    pairs = {}
    for n, a, b, m, x, y in np.argwhere(np.abs(S) > 1e-14).tolist():
        psi = pairs.setdefault((O(m, x, 0), O(m, y, 1)), np.zeros(B.dim[2], complex))
        psi[:] += S[n, a, b, m, x, y]*cluster(B, (O(n, a, 0), O(n, b, 1)), 2)[2][0]
    start, end = 0, 0
    dt = t/n_steps
    for (i, j), psi in pairs.items():
        y = cluster(B, (i, j), rank)
        start = start + B.multiply(2, psi, 2, y)
        for _ in range(n_steps):
            add = lambda h, z: {r: y[r] + h*z[r] for r in y}
            k1 = derivative(B, 2, y, rank, rank, None)
            k2 = derivative(B, 2, add(dt/2, k1), rank, rank, None)
            k3 = derivative(B, 2, add(dt/2, k2), rank, rank, None)
            k4 = derivative(B, 2, add(dt, k3), rank, rank, None)
            y = {r: y[r] + dt/6*(k1[r] + 2*k2[r] + 2*k3[r] + k4[r]) for r in y}
        end = end + B.multiply(2, expm_multiply(-1j*t*B.h[2], psi), 2, y)
    return 1.0, end @ start/(start @ start)


@pytest.mark.parametrize("omega", [0.0, 4.0])
def test_correlators_agree_with_the_operators(omega):
    p, c = setup(2, 1, omega)
    T = TwoDeuterons(p, c)
    F = T.source(T.multipoles(wave()))[None]
    t = 0.04
    five, three, four = SeparateDeuterons(T, F).correlators([0.0, t])
    e = exact(T, F, [0.0, t])
    norm = e[0, 0, 0]
    assert max(abs(x[0, 0, 0] - norm) for x in (five, three, four)) < 1e-12*norm
    assert abs(pair_operator(p, c, 3, t)[1] - four[1, 0, 0]/norm) < 1e-5
    truncated = {R: operators(p, c, R, t/n, n) for R, n in (((2, 20), (3, 20), (4, 8)) if omega else ((2, 20), (3, 20)))}
    assert abs(truncated[2] - three[1, 0, 0]/norm) < 1e-5
    assert abs(truncated[3] - five[1, 0, 0]/norm) < 1e-5
    assert not omega or abs(truncated[4] - e[1, 0, 0]/norm) < 1e-5               # weight 7 is exact
    assert abs(five[1, 0, 0] - e[1, 0, 0]) > 1e-4*norm             # the truncation has an error that is resolved by this test


def test_weight_5_is_exact_for_deuterons_that_do_not_exchange_nucleons():
    """Without the contact interaction and with the penalty only between two nucleons, all evolutions are products."""
    p, c = setup(2, 2, 1e-6)
    T = TwoDeuterons(p, 0*c)
    F = np.array([T.source(TwoDeuterons(p, c).multipoles(wave()))]) + np.random.default_rng(0).normal(size=(2, T.dim))
    F = np.array([T.project(x, False) for x in F])
    times = [0.1, 0.4]
    e = exact(T, F, times)
    for x in SeparateDeuterons(T, F).correlators(times):
        assert np.abs(x - e).max() < 1e-9*np.abs(e).max()


def test_disconnected_correlator_is_exact_without_the_penalty():
    errors = {}
    for omega in (1e-5, 4.0):
        p, c = setup(2, 1, omega)
        T = TwoDeuterons(p, c)
        F = T.source(T.multipoles(wave()))[None]
        H = np.array([T.apply(T.project(x, False), True) for x in np.eye(T.dim)]).T
        times = [0.0, 0.05, 0.3]
        e = np.array([F @ expm_multiply(-1j*t*(H + H.T)/2, F.T.astype(complex)) for t in times])
        errors[omega] = [np.abs(x - e).max()/e[0, 0, 0].real for x in SeparateDeuterons(T, F).disconnected(times)]
    assert max(errors[1e-5]) < 1e-9
    assert 1e-6 < errors[4.0][0] < 1e-2
