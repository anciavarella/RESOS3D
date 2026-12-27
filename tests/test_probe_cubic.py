"""Evolution of a one-body operator with a mean field and the response of four nucleons (rlm3d/probe_cubic.py and rlm3d/alpha_cubic.py)."""
import numpy as np
import pytest

from rlm3d.alpha_cubic import Alpha, jastrow_state, pair_coupling, potential
from rlm3d.cubic import CubicParams
from rlm3d.hamiltonian import FermionTerm
from rlm3d.probe_cubic import NucleusResponse, Probe, determinant, error_estimate, probe_operators, stopping_time, symmetric_state
from rlm3d.separate_field import Sectors, derivative


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("field", [False, True])
def test_derivative(rank, field):
    """The equations against the general form of separate_field.py for two sites with four components and random numbers."""
    N, rng = 2, np.random.default_rng(0)
    random = lambda *n: rng.normal(size=n) + 1j*rng.normal(size=n)
    h, V, rho = rng.normal(size=(N, N)), rng.normal(size=(N, N)), random(N, N)/5
    h, V, rho = h + h.T, V + V.T, rho + rho.conj().T
    M = 4*N
    terms = [FermionTerm(h[i, j], (4*i + s,), (4*j + s,)) for s in range(4) for i in range(N) for j in range(i, N)]
    terms += [FermionTerm(V[a//4, b//4], (a, b), (a, b)) for a in range(M) for b in range(a + 1, M)]
    S = Sectors(terms, M, 3)
    same = np.arange(M)[:, None] % 4 == np.arange(M) % 4
    site = np.arange(M)//4

    def tensors(theta, Y):
        out = {0: np.zeros((1, 1), complex), 1: np.where(same, theta[np.ix_(site, site)], 0)}
        if Y is not None:
            s = np.array(S.sets[2])
            a, b, c, d = s[:, None, 0], s[:, None, 1], s[None, :, 0], s[None, :, 1]
            out[2] = Y[a//4, b//4, c//4, d//4]*same[a, c]*same[b, d] - Y[a//4, b//4, d//4, c//4]*same[a, d]*same[b, c]
        return out
    theta, Y = random(N, N), random(N, N, N, N)
    Y = Y + Y.transpose(1, 0, 3, 2) if rank == 2 else None
    a, b = Probe(h, V, rho if field else None, rank).derivative(theta, Y)
    a = a + 1j*(h @ theta - theta @ h)
    if rank == 2:
        b = b + 1j*(np.einsum("ak,kbcd->abcd", h, Y) + np.einsum("bk,akcd->abcd", h, Y) - np.einsum("abkd,kc->abcd", Y, h) - np.einsum("abck,kd->abcd", Y, h))
    ref = derivative(S, 0, tensors(theta, Y), rank, rank + field, np.where(same, rho[np.ix_(site, site)], 0) if field else None)
    out = tensors(a, b)
    for r in range(1, rank + 1):
        assert np.abs(out[r] - ref[r]).max() < 1e-12*max(1, np.abs(ref[r]).max())


@pytest.fixture(scope="module")
def nucleus():
    X = Alpha(CubicParams(2.0, 2, 0.0, 0.0), (-20.0, -5.0))
    E, f = X.ground_state()
    return X, E, f


def test_exact_state(nucleus):
    """The ground state and the response (eigenvalue equation, symmetry, sum rule, and energy-weighted sum rule)."""
    X, E, f = nucleus
    assert np.abs(X.apply(f, X.kinetic((0, 0, 0))) - E*f).max() < 1e-8
    psi = X.full(f)
    assert np.sum(psi**2) == pytest.approx(1) and np.abs(psi - psi.transpose(1, 0, 2, 3)).max() < 1e-10
    q = (0, 1, 1)
    e, w = X.response(f, q)
    phase = np.exp(1j*np.pi*(np.array(X.p.coordinates()) @ np.array(q)))
    chi = psi*(phase[:, None, None, None] + phase[:, None, None] + phase[:, None] + phase)
    assert w.sum() == pytest.approx(np.sum(np.abs(chi)**2))
    # <[Theta, [H, Theta^dag]]> contains only the kinetic term
    n = np.sum(np.abs(np.fft.fftn(f))**2, axis=tuple(range(3, 9)))/f.size
    hop = lambda i: np.cos(np.pi*np.arange(2))[np.ogrid[:2, :2, :2][i]]
    double = 4*4*X.p.hopping*sum(np.sum(n*hop(i))*(1 - np.cos(np.pi*q[i])) for i in range(3))/2
    assert np.sum((e - E)*w) == pytest.approx(double)


def test_correlator(nucleus):
    """C(0) is exact, the choice of the parts of the state does not matter without a field, and the errors of rank 2 and of the field are smaller than that of the free evolution at early times."""
    X, E, f = nucleus
    q = (0, 0, 1)
    e, w = X.response(f, q)
    R, Q = NucleusResponse(X, f, q, 2.0), NucleusResponse(X, f, q, 50.0)
    assert R.share == pytest.approx(1) and np.trace(R.rho) == pytest.approx(1)
    t = np.array([0, 0.01, 0.02])
    exact = np.exp(-1j*np.outer(t, e - E)) @ w
    a, b = R.correlator(2, False, 0.005, 4, 2), Q.correlator(2, False, 0.005, 4, 2)
    assert np.abs(a - b).max() < 1e-10 and abs(a[0] - exact[0]) < 1e-10
    err = {(r, s): np.abs(R.correlator(r, s, 0.0025, 8, 4) - exact) for r in (1, 2) for s in (False, True)}
    assert err[1, True][2] < 0.7*err[1, False][2] and max(err[2, False][2], err[2, True][2]) < 0.1*err[1, False][2]
    assert err[2, False][2] > 3.5*err[2, False][1]
    assert err[1, False][0] < 1e-10


def test_potential():
    p = CubicParams(2.0, 8, 0.0, 0.0)
    g = (20.0, pair_coupling(p, 20.0, 5.0, L=8))
    V = potential(p, g)
    assert np.allclose(V, V.T) and np.sum(V[0] != 0) == 7
    c = 2*np.pi*np.array(p.coordinates())/8
    kinetic = 4*p.hopping*(3 - np.cos(c).sum(axis=1))
    F = np.exp(1j*np.array(p.coordinates()) @ c.T)/8**1.5
    assert np.linalg.eigvalsh((F*kinetic) @ F.conj().T + np.diag(V[0]))[0] == pytest.approx(-5.0, abs=1e-6)


@pytest.mark.parametrize("N,n", [(2, 1), (3, 2)])
def test_determinant(N, n):
    """The expectation value in a determinant, and between two determinants, against matrices in the Fock space of all modes."""
    from .helpers import Fock
    F, rng = Fock(4*N), np.random.default_rng(2)
    random = lambda *k: rng.normal(size=k) + 1j*rng.normal(size=k)
    phi, other = (np.linalg.qr(rng.normal(size=(N, n)))[0] for _ in range(2))
    theta, X, Y = random(N, N), random(N, N), random(N, N, N, N)

    def state(orbitals):
        v = F.vac
        for i in range(n):
            for s in range(4):
                v = sum(orbitals[x, i]*(F.cd[4*x + s] @ v) for x in range(N))
        return v

    def apply(A, v):
        return sum(A[k, m]*(F.cd[4*k + s] @ (F.c[4*m + s] @ v)) for k in range(N) for m in range(N) for s in range(4))
    left = state(phi)
    for right_orbitals in (phi, other):
        right = state(right_orbitals)
        chi = apply(X, right)
        value = np.vdot(left, apply(theta, chi))
        for k in range(N):
            for l in range(N):
                bra = {}
                for s in range(4):
                    for r in range(4):
                        bra[s, r] = F.c[4*l + r] @ (F.c[4*k + s] @ left)
                for m in range(N):
                    for o in range(N):
                        value += Y[k, l, m, o]/2*sum(np.vdot(b, F.c[4*o + r] @ (F.c[4*m + s] @ chi)) for (s, r), b in bra.items())
        S = phi.T @ right_orbitals
        rho = (right_orbitals @ np.linalg.solve(S, phi.T)).T
        assert determinant(rho, X)(theta, Y)*np.linalg.det(S)**4 == pytest.approx(value, rel=1e-9)


def test_projected_determinant_and_identity(nucleus):
    """The projected determinant against the same state in the positions of the nucleons, and the identity of the error estimate for the exact evolution."""
    X, E, f = nucleus
    p, q = X.p, (0, 0, 1)
    R = NucleusResponse(X, f, q, states=("exact", "determinant", "projected"), density="determinant")
    assert R.energy > E
    phi, c = R.phi[:, 0], np.array(p.coordinates())
    index = lambda x: (x % p.L) @ np.array([p.L**2, p.L, 1])
    product = lambda x: np.einsum("i,j,k,l->ijkl", x, x, x, x)
    right = sum(product(phi[index(c - r)]) for r in c)
    _, *operators = probe_operators(p, q, R.h)
    rng = np.random.default_rng(1)
    theta, Y = rng.normal(size=(8, 8)), rng.normal(size=(8,)*4)
    Y = Y + Y.transpose(1, 0, 3, 2)
    for A, B in zip(R.values["projected"], operators):
        assert A(theta, Y) == pytest.approx(symmetric_state(product(phi), right, B, 1/np.sum(product(phi)*right))(theta, Y), rel=1e-9)
    e, w = X.response(f, q)
    t = 0.002*np.arange(101)
    phase = np.exp(-1j*np.outer(t, e - E))
    assert np.abs(error_estimate(t, phase @ w, phase @ (w*(e - E)))).max() < 1e-4*w.sum()
    start = R.correlators(1, False, 0.01, 0)["exact"][0]
    assert start[0] == pytest.approx(w.sum()) and start[1] == pytest.approx(np.sum(w*(e - E)))


def test_product_state(nucleus):
    X, E, f = nucleus
    e, g, r, values = jastrow_state(X)
    assert E - 1e-9 <= e < E + 0.1*abs(E) and np.sum(f*g) > 0.98 and values.max() == 0 and len(r) == 4
    psi = X.full(g)
    assert np.abs(psi - psi.transpose(0, 2, 1, 3)).max() < 1e-12


def test_stopping_time():
    """The rule finds the time at which a growing error becomes larger than the omitted part, and the estimate is a bound for this example."""
    t, w, eps = 0.01*np.arange(101), np.arange(0, 50.0), 5.0
    exact = np.exp(-10j*t)
    error = 0.02*np.exp(8*t)*t**2
    T, total = stopping_time(t, exact + error, -error, w, eps)
    assert 0.3 < T < 1.0
    k = round(T/0.01)
    z = w + 1j*eps
    phase = np.exp(1j*np.multiply.outer(z, t[:k + 1]))
    S = -np.trapezoid(phase*(exact + error)[:k + 1], t[:k + 1], axis=1).real/np.pi*-1
    assert np.abs(S - eps/np.pi/((w - 10)**2 + eps**2)).max() < 1.1*total[k]
