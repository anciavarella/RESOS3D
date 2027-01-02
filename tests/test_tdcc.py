"""Tests of the coupled cluster equations with matrices in the Fock space of all modes (TDHF_TDCC_PLAN.md, exact tests 1 to 5)."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from rlm3d.collision_box import Box, centers, deuteron_observables, deuteron_packet
from rlm3d.tdcc import CoupledCluster, Evolution, deuteron_amplitudes

CASES = {"dd": ((2, 1, 2), (0, 0, 1, 1)), "alpha": ((1, 1, 3), (0, 1, 2, 3)), "three": ((1, 1, 3), (0, 0, 1, 2, 2)), "aa": ((1, 1, 3), (0, 0, 1, 1, 2, 2, 3, 3))}


def small_box(shape, components, d=3.0):
    S = max(components) + 1
    g = np.random.default_rng(5).normal(size=(S, S))*4 - 6
    g = (g + g.T)/2*(1 - np.eye(S))
    return Box(shape, 1.3, tuple(map(tuple, g)), d if S > 2 else 0.0, 4.0)


class Fock:
    """Annihilation operators of the modes (component, site) as sparse real matrices."""

    def __init__(self, box):
        self.box, n = box, box.n_components*box.N
        Z, a = sp.csr_matrix(np.diag([1.0, -1.0])), sp.csr_matrix([[0.0, 1.0], [0.0, 0.0]])
        self.c = []
        for k in range(n):
            m = sp.identity(1, format="csr")
            for j in range(n):
                m = sp.kron(m, Z if j < k else a if j == k else sp.identity(2), format="csr")
            self.c.append(m)
        self.dag = [x.T.tocsr() for x in self.c]
        self.vacuum = np.zeros(2**n, complex)
        self.vacuum[0] = 1

    def mode(self, s, x):
        return s*self.box.N + x

    def one_body(self, h):
        """sum h[s, x, y] c^dag_x c_y."""
        N = self.box.N
        return sum(h[s, x, y]*self.dag[self.mode(s, x)] @ self.c[self.mode(s, y)] for s in range(len(h)) for x in range(N) for y in range(N) if h[s, x, y])

    def density(self, s, x):
        return self.dag[self.mode(s, x)] @ self.c[self.mode(s, x)]

    def interaction(self, d=None):
        b, S = self.box, self.box.n_components
        out = sum(b.g[s][t]*self.density(s, x) @ self.density(t, x) for s in range(S) for t in range(s + 1, S) for x in range(b.N))
        if b.d and d is None:
            out = out + sum(b.d*self.density(s, x) @ self.density(t, x) @ self.density(u, x) for s in range(S) for t in range(s + 1, S) for u in range(t + 1, S) for x in range(b.N))
        return out

    def create(self, s, f):
        return sum(v*self.dag[self.mode(s, x)] for x, v in enumerate(f))

    def remove(self, s, f):
        return sum(v*self.c[self.mode(s, x)] for x, v in enumerate(f))

    def states(self, cc, R, L, T, l1, l2):
        """|Psi> and the row vector <Psi~|, from the exponential series of T_2 in the biorthogonal orbitals."""
        s, N, A = cc.components, self.box.N, cc.A
        c = [self.remove(s[i], L[i]) for i in range(A)]
        dag = [self.create(s[i], R[i]) for i in range(A)]
        T2 = sum(cc.weight[i, j]*T[i, x, j, y]*self.dag[self.mode(s[i], x)] @ self.dag[self.mode(s[j], y)] @ c[j] @ c[i] for i in range(A) for j in range(A) if i != j for x in range(N) for y in range(N))
        L2 = sum(cc.weight[i, j]*l2[i, x, j, y]*dag[i] @ dag[j] @ self.c[self.mode(s[j], y)] @ self.c[self.mode(s[i], x)] for i in range(A) for j in range(A) if i != j for x in range(N) for y in range(N))
        L1 = sum(l1[i, x]*dag[i] @ self.c[self.mode(s[i], x)] for i in range(A) for x in range(N))

        def exponential(v, apply, sign):
            out = term = v
            for n in range(1, A + 1):
                term = sign*apply(term)/n
                out = out + term
            return out
        ket, bra = self.vacuum.copy(), self.vacuum.copy()
        for i in range(A - 1, -1, -1):
            ket = dag[i] @ ket
        for i in range(A - 1, -1, -1):                     # <0| c_A-1 ... c_0 as a row vector
            bra = c[i].T @ bra
        bra = bra + (L1 + L2).T @ bra
        return exponential(ket, lambda v: T2 @ v, 1), exponential(bra, lambda v: T2.T @ v, -1)


def random_amplitudes(cc, seed=0, size=0.3, biorthogonal=True):
    """Random complex orbitals and amplitudes that satisfy the conditions of the projection."""
    rng, N, A = np.random.default_rng(seed), cc.box.N, cc.A
    z = lambda *s: rng.normal(size=s) + 1j*rng.normal(size=s)
    R, L = np.zeros((A, N), complex), np.zeros((A, N), complex)
    for s in set(cc.components):
        k = np.flatnonzero(cc.components == s)
        q = np.linalg.qr(z(N, len(k)))[0].T
        r = q + size*z(len(k), N)
        R[k], L[k] = r, np.linalg.solve(q.conj() @ r.T, q.conj()) if biorthogonal else q.conj()
    T = symmetrized(cc, size*z(A, N, A, N))
    l2 = symmetrized(cc, size*z(A, N, A, N))
    return R, L, cc.outside2(T, R, L), cc.outside(size*z(A, N), L, R), cc.outside2(l2, L, R)


def symmetrized(cc, T):
    T = (T + T.transpose(2, 3, 0, 1))/2*cc.off
    same = cc.same[:, None, :, None]
    return same*(T - T.transpose(0, 3, 2, 1))/2 + (1 - same)*T


def removed_part(fock, cc, R, L):
    """The normal ordered product of three densities, which is omitted in the equations of coupled cluster."""
    b, S = cc.box, cc.box.n_components
    rho = np.einsum("si,ix,ix->sx", cc.one, R, L)
    P = np.einsum("si,ix,iy->sxy", cc.one, R, L)
    one = sp.identity(len(fock.vacuum))
    n = {(s, x): fock.density(s, x) - rho[s, x]*one for s in range(S) for x in range(b.N)}
    return b.d*sum(n[s, x] @ n[t, x] @ n[u, x] for s in range(S) for t in range(s + 1, S) for u in range(t + 1, S) for x in range(b.N)), P


@pytest.mark.parametrize("name", CASES)
def test_energy_density_and_variance(name):
    """<Psi~| O |Psi> from the equations and from the vectors in the Fock space."""
    shape, components = CASES[name]
    box = small_box(shape, components)
    cc, fock = CoupledCluster(box, components), Fock(box)
    y = random_amplitudes(cc)
    ket, bra = fock.states(cc, *y)
    assert abs(bra @ ket - 1) < 1e-10
    h = np.random.default_rng(3).normal(size=(box.n_components, box.N, box.N)) + 0j
    H = fock.one_body(h) + fock.interaction()
    if box.d:
        H = H - removed_part(fock, cc, y[0], y[1])[0]
    out = cc.energy(*y, h)
    assert abs(out["E"] - bra @ (H @ ket)) < 1e-9*max(1, abs(out["E"]))
    gamma = np.array([[[bra @ (fock.dag[fock.mode(s, q)] @ (fock.c[fock.mode(s, p)] @ ket)) for q in range(box.N)] for p in range(box.N)] for s in range(box.n_components)])
    assert np.abs(out["gamma"] - gamma).max() < 1e-9
    half = sum(fock.density(s, x)*box.half[x] for s in range(box.n_components) for x in range(box.N))
    mean, square = bra @ (half @ ket), bra @ (half @ (half @ ket))
    got = cc.half_variance(*y, out["gamma"])
    assert abs(got[0] - mean) < 1e-9 and abs(got[1] - (square - mean**2)) < 1e-8


@pytest.mark.parametrize("name", CASES)
def test_derivatives(name):
    """The derivatives of the energy agree with differences of the energy."""
    shape, components = CASES[name]
    box = small_box(shape, components)
    cc = CoupledCluster(box, components)
    y = list(random_amplitudes(cc))
    h = np.array([box.h + 0j]*box.n_components)
    out, rng, e = cc.energy(*y, h), np.random.default_rng(1), 1e-5
    f = lambda k, d: (cc.energy(*[v + (d if n == k else 0) for n, v in enumerate(y)], h, gradient=False)["E"] - cc.energy(*[v - (d if n == k else 0) for n, v in enumerate(y)], h, gradient=False)["E"])/(2*e)
    z = lambda s: rng.normal(size=s) + 1j*rng.normal(size=s)
    for k, key in ((0, "dR"), (1, "dL"), (3, "W1")):
        d = z(y[k].shape)
        assert abs(f(k, e*d) - np.sum(out[key]*d)) < 1e-6*np.linalg.norm(d)*max(1, np.linalg.norm(out[key]))
    for k, key in ((2, "dT"), (4, "W2")):
        d = symmetrized(cc, z(y[k].shape))
        assert abs(f(k, e*d) - np.einsum("ixjy,ixjy,ij->", out[key], d, cc.weight)) < 1e-6*np.linalg.norm(d)*max(1, np.linalg.norm(out[key]))


def packet_matrices(box, q=0.3, W=2.5):
    return [deuteron_packet(box, z, s*q, W)[0] for z, s in zip(centers(box), (1, -1))]


@pytest.mark.parametrize("form", ["fixed", "mean-field", "adaptive"])
def test_one_deuteron_is_exact(form):
    box = Box((3, 2, 4), 1.3, ((0.0, -14.7), (-14.7, 0.0)), 0.0, 4.0)
    M = packet_matrices(box)[0]
    cc = Evolution(box, (0, 1), form)
    y = cc.evolve(cc.initial(*[deuteron_amplitudes(M)[k] for k in (0, 1, 2)], l2=deuteron_amplitudes(M)[3]), 0.005, 60)
    exact = deuteron_observables(box, scipy_evolution(box, M, 0.3))
    got = cc.observables(y)
    for key in ("density", "momentum", "current", "energy", "pairs", "mean", "variance"):
        assert np.abs(got[key] - exact[key]).max() < 2e-5, key


def scipy_evolution(box, M, T):
    """Evolution of one deuteron in continuous time."""
    H = np.kron(box.h, np.eye(box.N)) + np.kron(np.eye(box.N), box.h) + np.diag(box.coupling*np.eye(box.N).ravel())
    return expm_multiply(-1j*T*H, M.ravel()).reshape(M.shape)


@pytest.mark.parametrize("form", ["fixed", "mean-field", "adaptive"])
def test_two_deuterons_without_an_interaction(form):
    """The product of two deuterons of different components is exact for all observables of one deuteron.

    The variance is the sum of both only up to a small error, since the left state does not contain the product Lambda_A Lambda_B."""
    g = np.zeros((4, 4))
    g[0, 1] = g[1, 0] = g[2, 3] = g[3, 2] = -14.7
    box, pair = (Box((2, 2, 4), 1.3, tuple(map(tuple, x)), 0.0, 4.0) for x in (g, g[:2, :2]))
    A, B = packet_matrices(pair)
    N, parts = box.N, [deuteron_amplitudes(M) for M in (A, B)]
    R, L = (np.concatenate([p[k] for p in parts]) for k in (0, 1))
    T, l2 = np.zeros((2, 4, N, 4, N), complex)
    for k, p in enumerate(parts):
        s = slice(2*k, 2*k + 2)
        T[s, :, s], l2[s, :, s] = p[2], p[3]
    cc = Evolution(box, (0, 1, 2, 3), form)
    got = cc.observables(cc.evolve(cc.initial(R, L, T, l2=l2), 0.005, 60))
    one, two = (deuteron_observables(pair, scipy_evolution(pair, M, 0.3)) for M in (A, B))
    assert abs(got["variance"] - one["variance"] - two["variance"]) < 0.03*one["variance"]*2
    for key in ("density", "momentum", "energy"):                        # pairs also counts a proton and a neutron of different deuterons
        assert np.abs(got[key] - one[key] - two[key]).max() < 2e-5, key


@pytest.mark.parametrize("name", ["dd", "alpha", "aa"])
@pytest.mark.parametrize("form", ["fixed", "mean-field", "adaptive"])
def test_conservation_and_free_nucleons(name, form):
    """The energy and the number of nucleons are conserved, and the evolution without an interaction is exact.

    For fixed orbitals the second statement does not hold, since a one-body operator that mixes occupied and excited states creates T_3 from two amplitudes of T_2, and the rotation of the left determinant requires products of Lambda_1."""
    shape, components = CASES[name]
    box = small_box(shape, components)
    cc = Evolution(box, components, form)
    R, L, T, l1, l2 = random_amplitudes(cc, size=0.1, biorthogonal=form == "adaptive")
    if form != "adaptive":
        R = L.conj()
        T = cc.outside2(T, R, L)
    y = cc.initial(R, L, T, None, l2)
    first, last = cc.observables(y), cc.observables(cc.evolve(y, 0.002, 25))
    assert abs(last["density"].sum() - len(components)) < 1e-9
    if form != "mean-field":
        assert abs(last["energy"] - first["energy"]) < 1e-5*max(1, abs(first["energy"]))
    free = Evolution(Box(box.shape, box.t, tuple((0.0,)*box.n_components for _ in box.g), 0.0, box.a), components, form)
    if form == "fixed":
        return
    U = box.hopping(0.05)
    gamma = lambda y: free.energy(*free.functions(y), np.array([box.h + 0j]*box.n_components))["gamma"]
    assert np.abs(gamma(free.evolve(y, 0.002, 25)) - U @ gamma(y) @ U.conj()).max() < 1e-7
