"""The sources that contain the wavefunction of the deuteron are compared with the propagators of the four nucleons and with the exact bound state."""
import numpy as np
import pytest

from rlm3d.basis import HBARC, Params
from rlm3d.dd_estimator import run
from rlm3d.exact4b import TwoDeuterons
from rlm3d.nd_estimator import resolvent
from rlm3d.pair_coupling import pair_couplings
from rlm3d.tuning import E_DEUTERON


def wave(x, y, z):
    return np.exp(-(x**2 + y**2 + 2*x*y*z)/50 - 0.04*(x**2 + y**2 - 2*x*y*z))


def setup(n_r, l_max):
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=1.0, c_s=0, c_t=0, n_nucleons=4)
    return p, TwoDeuterons(p, pair_couplings(p, E_DEUTERON))


@pytest.mark.parametrize("n_r, l_max", [(3, 1), (2, 2)])
def test_source_against_the_propagators_of_the_nucleons(n_r, l_max):
    """For an energy that does not depend on the momentum the source is the product of two propagators applied to the pairs at a point."""
    p, T = setup(n_r, l_max)
    F = T.multipoles(wave)
    kin = HBARC**2/(2*p.m_n)
    hop = (2*np.eye(n_r) - np.eye(n_r, k=1) - np.eye(n_r, k=-1))/p.a**2
    levels = [np.linalg.eigh(kin*(hop + np.diag(x*(x + 1)/T.r**2))) for x in range(l_max + 1)]
    T.set_coupling(np.ones((1, n_r)))
    want = T.source(F).reshape(T.shape)
    for t, (a, b, c, d, _) in enumerate(T.T):
        (ea, ua), (eb, ub), (ec, uc), (ed, ud) = (levels[x] for x in (a, b, c, d))
        x = np.einsum('ijkm,ia,jb,kc,md->abcd', want[t], ua, ub, uc, ud)
        x = x/(-5 - ea[:, None, None, None] - ec[:, None])/(-5 - eb[:, None, None] - ed)
        want[t] = np.einsum('abcd,ia,jb,kc,md->ijkm', x, ua, ub, uc, ud)
    got = T.deuteron_source(F, T.deuterons(-5.0, kinetic=False, normalize=False))
    assert np.allclose(got, want.ravel(), atol=1e-12*np.abs(want).max())
    for x in (T.deuteron_source(F, T.deuterons()),):
        assert np.allclose(T.project(x, False), x)


def pair_hamiltonian(p, T, K):
    """The Hamiltonian of a proton and a neutron with the angular momentum K without the penalty."""
    N, l_max = p.n_r, p.l_max
    kin = HBARC**2/(2*p.m_n)
    hop = (2*np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1))/p.a**2
    h = [kin*(hop + np.diag(x*(x + 1)/T.r**2)) for x in range(l_max + 1)]
    labels = [(a, b) for a in range(l_max + 1) for b in range(l_max + 1) if (a + b + K) % 2 == 0 and abs(a - b) <= K <= a + b]
    H, B = np.zeros((len(labels)*N*N,)*2), np.zeros((len(labels)*N*N, N))
    for q, (a, b) in enumerate(labels):
        s = slice(q*N*N, (q + 1)*N*N)
        H[s, s] = np.kron(h[a], np.eye(N)) + np.kron(np.eye(N), h[b])
        B[s][np.arange(N)*(N + 1), np.arange(N)] = T.g[a, b, K]
    return labels, H + B @ np.diag(T.c[K]/(4*np.pi*p.a*T.r**2)) @ B.T


@pytest.mark.parametrize("K", [0, 1, 2])
def test_pair_states_contain_the_bound_states(K):
    """The states of the pair are orthonormal, and the lowest energies in their space are those of the deuteron, in contrast to the pairs at a point."""
    p, T = setup(10, 6)
    labels, H = pair_hamiltonian(p, T, K)
    exact = np.linalg.eigvalsh(H)[:2]
    pairs, N = T.deuterons(), p.n_r
    X = np.concatenate([pairs[K, a, b].reshape(-1, N) for a, b in labels])/(np.sqrt(4*np.pi)*p.a*T.r)
    assert np.allclose(X.T @ X, np.eye(N)/p.a, atol=1e-12)
    assert exact[1] < 0
    assert np.allclose(np.linalg.eigvalsh(X.T @ H @ X*p.a)[:2], exact, atol=0.05)
    P = np.concatenate([T.g[a, b, K]*np.eye(N*N)[:, ::N + 1] for a, b in labels])
    P /= np.linalg.norm(P, axis=0)
    assert np.linalg.eigvalsh(P.T @ H @ P)[0] > 0


def test_recursion_agrees_with_the_matrix():
    p, T = setup(2, 1)
    out = run(T, [0.0, 3.0], 2.0, 60, "deuteron")
    H = np.array([T.apply(e) for e in np.eye(T.dim)])
    b2, F = HBARC**2/(4*p.m_n*p.omega), []
    for c in (0.0, 3.0):
        F.append(T.multipoles(lambda x, y, z, c=c: (np.pi*b2)**-0.75*np.exp(-(x**2 + y**2 + 2*x*y*z)/(8*b2)
                              - (np.sqrt(np.maximum(x**2 + y**2 - 2*x*y*z, 0)) - c)**2/8)))
    v = np.array([T.deuteron_source(x, T.deuterons()) for x in F])
    exact = v @ np.linalg.solve((1 + 3j)*np.eye(T.dim) - H.T, np.array([T.project(x) for x in v]).T)
    rec = [(out["full_norm"][i], out["full_alpha"][i], out["full_beta"][i], out["full_left"][i]) for i in range(2)]
    assert np.allclose(np.array([resolvent(c, 1 + 3j) for c in rec]).T, exact, rtol=1e-8)


def test_norm_of_the_sources():
    """The norm of the state without the exchange of nucleons is the norm of the function of the distance if the wall is far away."""
    p, T = setup(8, 5)
    b2 = HBARC**2/(4*p.m_n*p.omega)
    rho = np.linspace(0, 40, 4001)
    F = T.multipoles(lambda x, y, z: (np.pi*b2)**-0.75*np.exp(-(x**2 + y**2 + 2*x*y*z)/(8*b2) - (x**2 + y**2 - 2*x*y*z)/50))
    v = T.deuteron_source(F, T.deuterons())
    assert v @ v == pytest.approx(4*np.pi*np.sum(rho**2*np.exp(-rho**2/25))*0.01, rel=0.02)
