"""Evolution of the probe with all operators of rank 3.

The operator of probe_cubic.py is extended by the term (1/6) sum Z[k, l, m, k', l', m'] c^dag_{k s} c^dag_{l s'} c^dag_{m s''} c_{m' s''} c_{l' s'} c_{k' s}, where Z is symmetric under the permutations of the three
nucleons. The terms of rank 3 in i [V, Y] are kept, and the terms of rank 4 in i [V, Z] are removed. These are

    z = (i/6) sum (V[k, x] + V[l, x] + V[m, x] - V[k', x] - V[l', x] - V[m', x]) Z[k, l, m, k', l', m'] c^dag_k c^dag_l c^dag_m c^dag_x c_x c_m' c_l' c_k',

with a fourth nucleon at the site x. With the field, z is replaced by (1 - exp(-C - Lambda - Lambda_3)) z without the constant, where C contracts one c^dag and one c with rho, Lambda two of each with the correlated part
lam of the density of two nucleons, and Lambda_3 three of each with the cumulant lam3 of three nucleons (probe_contraction.py). The terms are

    rank 3      C z
    rank 2      Lambda z - C^2 z/2
    rank 1      C^3 z/6 - C Lambda z + Lambda_3 z.

Without lam and lam3 this is exp(-C) P_3 exp(C) z of probe_cubic.py. Without the field the rank 3 is the exact evolution of three nucleons in the absence of the others. The number of coefficients is N^6 and the cost of
one derivative is N^7. With engine="numba" the terms without lam and lam3 are computed by the kernels of probe_kernels.py, and the evolution requires four arrays of N^6 elements. The equations are the same, and the form with
numpy is the reference. C z is written out, and C^2 z/2 and C^3 z/6 are obtained from it by further contractions. Lambda z and Lambda_3 z use the general contractions, in which the factors V and Z are not multiplied.

With separate=True (Part 4 of CLOSURE_PLAN.md) the interaction of the three nucleons of Z and all parts of C z other than the mean field of one nucleon are omitted in dZ/dt, which becomes i [h + U, Z] + i [V, Y] with
U[k, k'] = 4 delta(k, k') sum_x V[k, x] rho[x, x] - V[k, k'] rho[k, k']. The terms of the ranks 2 and 1 from i [V, Z] do not change.
"""
import numpy as np

from . import probe_contraction as pc
from .probe_cubic import COMPONENTS, ENGINES, Probe
from .probe_kernels import combine, field_three, free_in_place, leading_three, pair_from_three, real, symmetrize_three

RANK_3_SITES = 8            # smallest number of sites for which the engine auto uses the kernels


def two_from_three(Z, rho):
    """The contraction of (1/6) sum Z c^dag c^dag c^dag c c c with rho as the coefficient of (1/2) sum c^dag c^dag c c, for a symmetric Z."""
    N = len(rho)
    direct = (Z.transpose(0, 1, 3, 4, 2, 5).reshape(N**4, N*N) @ rho.ravel()).reshape((N,)*4)
    exchange = (Z.transpose(0, 1, 3, 5, 2, 4).reshape(N**4, N*N) @ rho.ravel()).reshape((N,)*4)          # c^dag of the third and c of the second nucleon
    return COMPONENTS*direct - exchange - exchange.transpose(1, 0, 3, 2)


def third_from_two(V, Y):
    """The coefficient Z of the terms of rank 3 in i [V, (1/2) sum Y c^dag c^dag c c], in which the third nucleon is at one site."""
    N, s = len(V), np.arange(len(V))
    lead = 1j*Y[None]*(V[:, :, None, None, None] + V[:, None, :, None, None] - V[:, None, None, :, None] - V[:, None, None, None, :])               # [x, k, l, k', l']
    out = np.zeros((N,)*6, complex)
    out[:, :, s, :, :, s] = lead
    return out + out.transpose(2, 1, 0, 5, 4, 3) + out.transpose(0, 2, 1, 3, 5, 4)


class TripleProbe(Probe):
    """Probe with the ranks 1 to 3. pairs is the density G of two nucleons and triples the density of three nucleons summed over the components, or None.

    engine is "numpy", "numba", or "auto", which is numba for at least RANK_3_SITES sites. Only the interaction picture in double precision is available."""

    def __init__(self, h, V, rho=None, pairs=None, triples=None, engine="auto", separate=False):
        if (pairs is not None and rho is None) or (triples is not None and pairs is None):
            raise ValueError("the density of more nucleons requires those of fewer nucleons")
        if engine not in ENGINES:
            raise ValueError(f"engine has to be one of {ENGINES}")
        if engine == "auto":
            engine = "numba" if len(h) >= RANK_3_SITES else "numpy"
        Probe.__init__(self, h, V, rho, 2, engine=engine)
        if separate and rho is None:
            raise ValueError("the form separate requires the density")
        self.rank, self.separate = 3, separate
        if separate:
            self.U = np.diag(COMPONENTS*V @ np.diag(rho)) - V*rho
        self.lam = None if pairs is None else pc.pair_cumulant(pairs, rho)
        self.lam3 = None if triples is None else pc.triple_cumulant(triples, rho, self.lam)
        self.shapes = [(self.N,)*2, (self.N,)*4, (self.N,)*6]

    def field_three(self, Z):
        """C z as the coefficient of (1/6) sum c^dag c^dag c^dag c c c."""
        V, r, n, N, s = self.V, self.rho, self.n, self.N, np.arange(self.N)
        at = lambda A, i, j: A.reshape([N if q in (i, j) else 1 for q in range(6)])             # the symmetric matrix A for the indices i < j
        number = lambda i: n.reshape([N if q == i else 1 for q in range(6)])
        out = 1j*COMPONENTS*Z*(number(0) + number(1) + number(2) - number(3) - number(4) - number(5))
        # the last index of Z is replaced by that of the fourth nucleon, rho[x, o] Z[k, l, m, k', l', o]
        flat = Z.reshape(-1, N)
        E = -1j*((flat @ r.T).reshape(Z.shape)*(at(V, 0, 5) + at(V, 1, 5) + at(V, 2, 5) - at(V, 3, 5) - at(V, 4, 5)) - (flat @ (V*r).T).reshape(Z.shape))
        out += E + E.transpose(2, 1, 0, 5, 4, 3) + E.transpose(0, 2, 1, 3, 5, 4)
        # the first index of Z is replaced, rho[o, x] Z[o, l, m, k', l', m']
        flat = Z.reshape(N, -1)
        E = -1j*(((V*r).T @ flat).reshape(Z.shape) + (r.T @ flat).reshape(Z.shape)*(at(V, 0, 1) + at(V, 0, 2) - at(V, 0, 3) - at(V, 0, 4) - at(V, 0, 5)))
        out += E + E.transpose(1, 0, 2, 4, 3, 5) + E.transpose(2, 1, 0, 5, 4, 3)
        del E, flat
        # both indices of one nucleon of Z are contracted, which leaves the two others and the fourth nucleon at the site x
        spread = V[:, None, :, None, None] + V[None, :, :, None, None] - V[None, None, :, :, None] - V[None, None, :, None, :]            # [k, l, x, k', l']

        def spectator(left, right):
            return left.sum(axis=2)[:, :, None]*spread + np.einsum("klaop,ax->klxop", left - right, V, optimize=True)
        X = COMPONENTS*1j*spectator(np.einsum("klaopq,aq->klaop", Z, r, optimize=True), np.einsum("klaopq,aq->klqop", Z, r, optimize=True))
        # c^dag of the third and c of the second nucleon of Z
        Q = spectator(np.einsum("klaopq,ap->klaoq", Z, r, optimize=True), np.einsum("klaopq,ap->klpoq", Z, r, optimize=True))
        X -= 1j*(Q + Q.transpose(1, 0, 2, 4, 3))
        D = np.zeros_like(out)
        D[:, :, s, :, :, s] = X.transpose(2, 0, 1, 3, 4)
        return out + D + D.transpose(2, 1, 0, 5, 4, 3) + D.transpose(0, 2, 1, 3, 5, 4)

    def _fourth(self, Z):
        """The factors of z for the terms with V[k, x] and with V[k', x], which give one third of the contractions for a symmetric Z."""
        return [[(Z, (0, 1, 2)), (self.V, ((0, 3), ()))], [(Z, (0, 1, 2)), (self.V, ((3,), (0,)))]]

    def _contract(self, Z, schemes, **densities):
        """The contraction of z with all sets of blocks. A set and the one with the second and the third nucleon of Z exchanged give the same operator, so that one of the two is computed."""
        swap = {0: 0, 1: 2, 2: 1, 3: 3}
        turn = lambda scheme: tuple(sorted((b[0], tuple(sorted(swap[i] for i in b[1])), tuple(sorted(swap[i] for i in b[2]))) for b in scheme))
        total = 0
        for weight in (1, 2):
            part = [x for x in schemes if (turn(x) == turn(turn(x))) == (weight == 1) and turn(turn(x)) <= turn(x)]
            plus, minus = (pc.contract(f, 4, part, diagonal=(3,), **densities) for f in self._fourth(Z))
            total = total + weight*0.5j*(plus - minus)
        return total

    def pairs_from_four(self, Z):
        """Lambda z as the coefficient of (1/2) sum c^dag c^dag c c."""
        return pc.symmetric(self._contract(Z, pc.pair_blocks(4), lam=self.lam))

    def triples_from_four(self, Z):
        """Lambda_3 z."""
        return self._contract(Z, pc.triple_blocks(4), lam3=self.lam3)

    def _two_from_three(self, W):
        """two_from_three with the kernel."""
        direct, exchange = np.empty((2,) + (self.N,)*4, complex)
        pair_from_three(real(W), self.kernels.r, real(direct), real(exchange))
        return COMPONENTS*direct - exchange - exchange.transpose(1, 0, 3, 2)

    def derivative(self, theta, Y, Z, out=None):
        """The derivative from the interaction. With the engine numba that of Z is written into out if this array is given."""
        V, s, N = self.V, np.arange(self.N), self.N
        dY = 1j*Y*(V[:, :, None, None] - V[None, None, :, :])
        lead = 1j*theta[None]*(V[:, :, None] - V[:, None, :])
        dY[:, s, :, s] += lead
        dY[s, :, s, :] += lead
        if self.kernels is not None:
            K, Y, Z = self.kernels, np.ascontiguousarray(Y), np.ascontiguousarray(Z)
            dZ = np.empty_like(Z) if out is None else out
            if self.rho is not None:
                field_three(real(Z), real(dZ), K.V, K.near, K.v, K.r, self.n, COMPONENTS)
                symmetrize_three(real(dZ))
                W = self._two_from_three(dZ)                # C^2 z
            leading_three(real(Z), real(Y), real(dZ), K.V, self.rho is not None)
            if self.rho is None:
                return np.zeros_like(theta), dY, dZ
        else:
            at = lambda i, j: V.reshape([N if q in (i, j) else 1 for q in range(6)])
            dZ = 1j*Z*(at(0, 1) + at(0, 2) + at(1, 2) - at(3, 4) - at(3, 5) - at(4, 5)) + third_from_two(V, Y)
            if self.rho is None:
                return np.zeros_like(theta), dY, dZ
            W = self.field_three(Z)
            dZ += W
            W = two_from_three(W, self.rho)                 # C^2 z
        dY -= W/2
        d = self.one_from_two(W)/6
        if self.lam is not None:
            W = self.pairs_from_four(Z)
            dY += W
            d -= self.one_from_two(W)
        if self.lam3 is not None:
            d += self.triples_from_four(Z)
        if self.separate:
            dZ[...] = hopping_three(self.U, Z) + third_from_two(V, Y)
        return d, dY, dZ

    def free(self, theta, Y, Z, u):
        """Theta -> exp(i h tau) Theta exp(-i h tau) for u = exp(-i h tau)."""
        theta, Y = Probe.free(self, theta, Y, u)
        N = self.N
        for v in (u.conj(),)*3 + (u,)*3:
            Z = (Z.reshape(N, -1).T @ v).reshape((N,)*6)
        return theta, Y, Z

    def evolve(self, theta, dt, n_steps, every=1):
        """Generator of (theta, Y, Z) at the times k every dt. With the engine numba Z is overwritten in the next step, as in Probe.evolve."""
        e, w = self.levels
        u = (w*np.exp(-1j*e*dt/2)) @ w.conj().T
        if self.kernels is not None:
            yield from self._evolve_three(theta.astype(complex), u, dt, n_steps, every)
            return
        x = (theta.astype(complex), np.zeros((self.N,)*4, complex), np.zeros((self.N,)*6, complex))
        for i in range(n_steps + 1):
            if i % every == 0:
                yield x
            if i == n_steps:
                return
            x = self.step(x, dt, u)

    def _evolve_three(self, theta, u, dt, n_steps, every):
        """The method of Probe.step with four arrays of N^6 elements, as in Probe._evolve_in_place. x contains theta and Y."""
        N, flat = self.N, lambda A: A.reshape(self.N, self.N, self.N**2, -1)
        x = (theta, np.zeros((N,)*4, complex))
        Z, total, stage, D = (np.zeros((N,)*6, complex) for _ in range(4))
        add = lambda a, b, z: tuple(q + z*p for q, p in zip(a, b))
        free = lambda a: Probe.free(self, *a, u)
        new = lambda out, a, z: combine(flat(out), flat(a), z, flat(D))         # out = a + z D
        for i in range(n_steps + 1):
            if i % every == 0:
                yield *x, Z
            if i == n_steps:
                return
            k1 = free(self.derivative(*x, Z, D)[:2])
            free_in_place(D, stage, u)
            y = free(x)
            free_in_place(Z, stage, u)
            new(total, Z, dt/6)
            new(stage, Z, dt/2)
            k2 = self.derivative(*add(y, k1, dt/2), stage, D)[:2]
            new(total, total, dt/3)
            new(stage, Z, dt/2)
            k3 = self.derivative(*add(y, k2, dt/2), stage, D)[:2]
            new(total, total, dt/3)
            new(stage, Z, dt)
            free_in_place(stage, Z, u)          # Z is not required after this line and is used as the buffer
            k4 = self.derivative(*free(add(y, k3, dt)), stage, D)[:2]
            free_in_place(total, stage, u)
            new(Z, total, dt/6)
            x = add(free(add(add(add(y, k1, dt/6), k2, dt/3), k3, dt/3)), k4, dt/6)


def hopping_three(h, Z):
    """The derivative i [h, (1/6) sum Z c^dag c^dag c^dag c c c]."""
    N, out = len(h), 0
    for i in range(3):
        out = out + 1j*np.moveaxis(np.tensordot(h, Z, axes=(1, i)), 0, i) - 1j*np.moveaxis(np.tensordot(Z, h, axes=(3 + i, 0)), -1, 3 + i)
    return out


def distinct_state(left, right, X):
    """The arrays one, two, and three of the Expectation for two states of three nucleons with different components that are symmetric in the positions, psi[x_1, x_2, x_3]."""
    N = len(X)
    chi = sum(np.moveaxis(np.tensordot(X, right, axes=(1, i)), 0, i) for i in range(3))
    L = left.conj()
    one = 3*(L.reshape(N, -1) @ chi.reshape(N, -1).T)
    two = 6*(L.reshape(N*N, -1) @ chi.reshape(N*N, -1).T).reshape((N,)*4)
    return one, two, 6*np.multiply.outer(L, chi)
