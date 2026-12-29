"""Truncated evolution of the probe with the metric of the nucleus (rlm3d/probe_projection.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_projection import GENERATORS, OperatorVectors, ProjectedProbe, SymmetricSpace, generators, operators
from .helpers import Fock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
Q, G = (0, 0.79, 0.79), (20.0, -15.654)


def build(shape, n, name, g=G, psi=None):
    """The nucleus, its state, the exact response, the vectors, the matrices, and theta(0)."""
    box = OpenBox(shape, 2.0, g)
    X = ExactNucleus(box, n)
    E, state = X.ground_state()
    chi = X.act(X.one_body(box.probe(Q)[1]), state)
    e, w = X.response(chi - np.sum(state*chi)*state)
    V = OperatorVectors(SymmetricSpace(X), state if psi is None else psi(X, state), operators(name, box.x))
    theta = np.zeros(len(V.ops), complex)
    theta[:box.N**2] = box.probe(Q)[0].ravel()
    return X, (e - E, w), V, V.matrices(), theta


def distorted(X, state):
    """A symmetric state that is not an eigenstate."""
    psi = state*np.exp(0.02*X.potential)
    return psi/np.linalg.norm(psi)


@pytest.mark.parametrize("name", ["P1", "P2n", "P2", "P3"])
def test_against_the_fock_space(name):
    """S and both forms of K with 4 nucleons on 3 sites against matrices of all 12 modes, and the replacement of a removed term, written as an operator, against the generator commutator."""
    F, N = Fock(12), 3
    X, _, V, m, _ = build((3, 1, 1), 1, name, (12.0, -40.0), distorted)
    box = X.box
    E = {(k, l): sum(F.cd[4*k + s] @ F.c[4*l + s] for s in range(4)) for k in range(N) for l in range(N)}
    number = [F.cd[j] @ F.c[j] for j in range(12)]
    H = sum(box.h[k, l]*E[k, l] for k in range(N) for l in range(N))
    H = H + sum(box.V[i//4, j//4]*(number[i] @ number[j]) for i in range(12) for j in range(i + 1, 12))
    # the state with one nucleon of each component at the sites a, b, c, d
    full = np.zeros(2**12, complex)
    psi = distorted(X, X.ground_state()[1])
    for a in np.ndindex(psi.shape):
        v = F.vac
        for s in (3, 2, 1, 0):
            v = F.cd[4*X.sets[a[s]][0] + s] @ v
        full += psi[a]*v
    ops = []
    for o in V.ops:
        M = E[o[0], o[1]]
        for x in o[2:]:
            M = M @ E[x, x]
        ops.append(M)
    centered = lambda v: v - np.vdot(full, v)*full
    b = np.array([centered(M.conj().T @ full) for M in ops])
    energy = np.vdot(full, H @ full).real
    S, K = generators(m)
    assert V.energy == pytest.approx(energy)
    assert np.abs(b.conj() @ b.T - S).max() < 1e-9
    hb = np.array([H @ v - energy*v for v in b])
    assert np.abs(b.conj() @ hb.T - K["hamiltonian"]).max() < 1e-8
    # z = i [H, O_j], and the coefficients c of the operator sum_i c_i O_i with the smallest distance of O^dag |Psi> from z^dag |Psi>
    z = np.array([centered((1j*(H @ M - M @ H)).conj().T @ full) for M in ops])
    c = np.linalg.lstsq(b.T, z.T, rcond=1e-10)[0].conj()
    assert np.abs(S @ c + 1j*K["commutator"]).max() < 1e-7
    assert np.abs(K["commutator"] - K["hamiltonian"]).max() > 1e-3


def test_complete_set():
    """For 4 nucleons on 8 sites P2 contains all states that are coupled to the probe, so that the correlator is exact, and the residual vanishes."""
    X, (e, w), V, m, theta = build((2, 2, 2), 1, "P2")
    S, K = generators(m)
    P, t = ProjectedProbe(S, K["hamiltonian"]), 0.01*np.arange(151)
    y = np.array(list(P.evolve(theta, 0.01, 150)))
    assert np.abs(P.correlator(y, theta) - np.exp(-1j*np.outer(t, e)) @ w).max() < 1e-9*w.sum()
    assert P.gap[0] > 1e-10 and P.gap[1] < 1e-14
    assert V.residual(P, y[::30]).max() < 1e-4


@pytest.mark.parametrize("name, exact", [("P1", 4), ("P2n", 4), ("P2", 6)])
def test_moments(name, exact):
    """The moments m_0 to m_3 are exact for P1 and P2n and m_0 to m_5 for P2, for 8 nucleons on 6 sites. The generators agree for an eigenstate."""
    X, (e, w), V, m, theta = build((3, 2, 1), 2, name)
    S, K = generators(m)
    assert np.abs(K["hamiltonian"] - K["commutator"]).max() < 1e-5
    y, v = ProjectedProbe(S, K["hamiltonian"]).response(theta)
    ratio = np.array([np.sum(v*y**k)/np.sum(w*e**k) for k in range(exact + 1)])
    assert np.abs(ratio[:exact] - 1).max() < 1e-6 and abs(ratio[exact] - 1) > 1e-5
    assert v.min() > -1e-12


def test_residual_and_norm():
    """The residual is that of the vectors, its integral bounds the error for an eigenstate, and hamiltonian conserves the norm for a state that is not an eigenstate, where commutator does not."""
    X, (e, w), V, m, theta = build((3, 2, 1), 2, "P2n")
    S, K = generators(m)
    P, t = ProjectedProbe(S, K["hamiltonian"]), 0.002*np.arange(201)
    y = np.array(list(P.evolve(theta, 0.002, 200)))
    r = V.residual(P, y)
    B = V.block(slice(None))
    B = B - np.outer(V.psi, V.psi @ B)
    v = B @ y[100].conj()
    assert np.abs(V.vectors(y[100:101])[:, 0] - v).max() < 1e-10
    u = V.space.H @ v - V.energy*v
    assert np.linalg.norm(u - B @ np.linalg.lstsq(B, u, rcond=1e-7)[0]) == pytest.approx(r[100], rel=1e-5)
    bound = np.concatenate([[0], np.cumsum((r[1:] + r[:-1])/2*0.002)])*np.sqrt(w.sum())
    error = np.abs(P.correlator(y, theta) - np.exp(-1j*np.outer(t, e)) @ w)
    assert np.all(error <= bound*(1 + 1e-3) + 1e-9) and error.max() > 1e-3*w.sum()
    X, _, V, m, theta = build((3, 2, 1), 2, "P2n", psi=distorted)
    S, K = generators(m)
    norms = {}
    for g in GENERATORS:
        y = np.array(list(ProjectedProbe(S, K[g]).evolve(theta, 0.05, 10)))
        norms[g] = np.einsum("ti,ij,tj->t", y, S, y.conj()).real
    assert np.ptp(norms["hamiltonian"]) < 1e-9*norms["hamiltonian"][0] and np.ptp(norms["commutator"]) > 1e-3*norms["commutator"][0]


def test_runge_kutta():
    """The error of the Runge-Kutta evolution decreases with the fourth power of the step."""
    _, _, _, m, theta = build((3, 2, 1), 2, "P2n", psi=distorted)
    S, K = generators(m)
    P = ProjectedProbe(S, K["hamiltonian"])
    C = lambda dt, method: P.correlator(list(P.evolve(theta, dt, round(0.2/dt), method=method)), theta)[-1]
    exact = C(0.2, "exponential")
    error = [abs(C(dt, "rk4") - exact) for dt in (0.002, 0.001, 0.0005)]
    assert error[0]/error[1] == pytest.approx(16, rel=0.15) and error[1]/error[2] == pytest.approx(16, rel=0.15)


@pytest.mark.parametrize("state", ["exact", "correlated"])
def test_against_the_diagonalization(state):
    """The response at infinite time against that of scripts/measure_closure.py for the rank 1."""
    from measure_closure import closure
    from measure_truncation import Case, W
    from rlm3d.alpha_cubic import averaged_response
    case = Case((2, 2, 2), 4, 2.0, G, Q)
    s = case.state(state)
    e, w, _ = closure(case, s, 1)
    V = OperatorVectors(SymmetricSpace(case.X), s["psi"], operators("P1", case.box.x))
    S, K = generators(V.matrices())
    y, v = ProjectedProbe(S, K["hamiltonian"]).response(case.theta.ravel())
    assert np.abs(averaged_response(y, v, W, 5) - averaged_response(e, w, W, 5)).max() < 1e-7


def test_periodic_box():
    """The vectors with the momentum q for the periodic box with L = 2 against sums of operators on the full state of four nucleons, both generators, and the response of a complete set."""
    from rlm3d.alpha_cubic import Alpha
    from rlm3d.cubic import CubicParams
    from rlm3d.projected_alpha import MomentumVectors
    X, q = Alpha(CubicParams(2.0, 2, 0.0, 0.0), (10.0, -12.0)), (0, 1, 1)
    E, f = X.ground_state()
    distorted = f*np.exp(0.01*X.pairs)
    distorted = distorted/np.linalg.norm(distorted)
    V, N = MomentumVectors(X, distorted, q, "P2"), 8
    m = V.matrices()
    psi, c = X.full(distorted), np.array(list(np.ndindex(2, 2, 2)))
    wave, number = np.exp(1j*np.pi*(c @ np.array(q))), np.zeros((N,)*5)
    for j in range(4):
        number += np.eye(N).reshape([N if i in (j, 4) else 1 for i in range(5)])
    def dagger(o, psi):
        # O^dag = sum_x exp(i q x) n_(x+d+e) E_(x+d),x
        out = np.zeros_like(psi, complex)
        for x in range(N):
            new = V.plus[x, o[0]]
            for j in range(4):
                part = np.zeros_like(out)
                at = lambda s: tuple(s if i == j else slice(None) for i in range(4))
                part[at(new)] = wave[x]*psi[at(x)]
                out += part*(number[..., V.plus[new, o[1]]] if len(o) > 1 else 1)
        return out.ravel()
    e = X.e[1]
    def H(v):
        v = v.reshape((N,)*4)
        out = sum(X.V[tuple(np.ogrid[:N, :N, :N, :N][i] for i in pair)] for pair in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))*v
        T = np.array([[sum(X.e[k]*np.exp(1j*np.pi*k*(a[i] - b[i]))*np.prod([a[r] == b[r] for r in range(3) if r != i]) for i in range(3) for k in range(2))/2 for b in c] for a in c])
        return (out + sum(np.moveaxis(np.tensordot(T, v, (1, j)), 0, j) for j in range(4))).ravel()
    assert e > 0
    chosen = [0, 3, 9, 20, 37, 71]
    b = np.array([dagger(V.ops[i], psi) for i in chosen])
    pick = np.ix_(chosen, chosen)
    assert np.abs(b.conj() @ b.T - m["S"][pick]).max() < 1e-10
    hb = np.array([H(v) - V.energy*v for v in b])
    assert np.abs(b.conj() @ hb.T - m["hamiltonian"][pick]).max() < 1e-8
    defect = (H(psi.ravel()) - V.energy*psi.ravel()).reshape(psi.shape)
    kb = hb - np.array([dagger(V.ops[i], defect) for i in chosen])
    assert np.abs(b.conj() @ kb.T - m["commutator"][pick]).max() < 1e-8
    # the exact state, for which the sets have exact moments and the generators agree
    V = MomentumVectors(X, f, q, "P2")
    m = V.matrices()
    y, w = X.response(f, q)
    for name, exact in (("P1", 4), ("P2n", 4), ("P2", 6)):
        use = V.subset(name)
        assert np.abs((m["commutator"] - m["hamiltonian"])[np.ix_(use, use)]).max() < 1e-6
        P, theta = ProjectedProbe(m["S"][np.ix_(use, use)], m["hamiltonian"][np.ix_(use, use)]), np.eye(len(use))[0].astype(complex)
        a, v = P.response(theta)
        assert P.rank <= V.dim
        # theta(t) against the evolution of the vector Theta^dag |Psi> in the space of the |b_j>
        t, B = np.linspace(0, 0.3, 4), V.B[:, use]
        thetas = np.array([next(P.evolve(theta, 1.0, 0))] + [list(P.evolve(theta, x, 1))[1] for x in t[1:]])
        Qb = np.linalg.qr(B @ P.x.conj())[0]
        h, z = np.linalg.eigh(Qb.conj().T @ V.image(Qb))
        for x, y1 in zip(t, thetas):
            assert np.abs(B @ y1.conj() - Qb @ (z @ (np.exp(1j*h*x)*(z.conj().T @ (Qb.conj().T @ B[:, 0]))))).max() < 1e-7
        assert np.abs(P.correlator(thetas, theta) - np.exp(-1j*np.outer(t, a)) @ v).max() < 1e-9*v.sum()
        for k in range(exact):
            assert np.sum(v*a**k) == pytest.approx(np.sum(w*(y - E)**k), rel=1e-7)
        assert V.residual(P, theta[None], use)[0] < 1e-5


@pytest.mark.parametrize("n", [1, 2])
def test_generator_of_rank_two_in_the_metric(n):
    """The order of the elements of the generator of Probe and the relation of O and O^dag, from the first step of the evolution, in which no term is removed. The evolution with the matrix of the generator agrees with Probe.evolve, and the Hermitian part has no growing modes."""
    from rlm3d.probe_cubic import Probe, generator_matrix
    from rlm3d.probe_projection import hermitian_part, rank_two_vectors
    box = OpenBox((2, 2, 1), 2.0, G)
    X = ExactNucleus(box, n)
    E, psi = X.ground_state()
    space = SymmetricSpace(X)
    B = rank_two_vectors(space, psi)
    P = Probe(box.h, box.V, X.density(psi), 2, X.expectation(psi, psi).two.real)
    M, N = generator_matrix(P), 4
    S, K = B.T @ B, B.T @ (space.H @ B - E*B)
    assert np.abs((S @ (1j*M)[:, :N*N]) - K[:, :N*N]).max() < 1e-6
    assert np.abs((S @ (1j*M)[:, N*N:]) - K[:, N*N:]).max() > 1e-2
    # an operator that is not symmetric under the exchange of k and k'
    theta = np.random.default_rng(0).normal(size=(N, N)) + 0j
    x = np.concatenate([theta.ravel(), np.zeros(N**4)])
    from scipy.linalg import expm
    a, b = list(P.evolve(theta, 0.001, 50, 50))[1]
    assert np.abs(expm(0.05*M) @ x - np.concatenate([a.ravel(), b.ravel()])).max() < 1e-6
    Q = ProjectedProbe(S, hermitian_part(S, M))
    assert Q.hermitian and Q.growth() == 0
