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
