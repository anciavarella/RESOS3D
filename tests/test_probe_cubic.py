"""Evolution of a one-body operator with a mean field and the response of four nucleons (rlm3d/probe_cubic.py and rlm3d/alpha_cubic.py)."""
import numpy as np
import pytest

from rlm3d.alpha_cubic import Alpha, pair_coupling, potential
from rlm3d.cubic import CubicParams
from rlm3d.hamiltonian import FermionTerm
from rlm3d.probe_cubic import NucleusResponse, Probe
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
