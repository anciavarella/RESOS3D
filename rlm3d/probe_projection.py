"""Truncated evolution of the probe in which the removed terms are replaced with the metric of the nucleus (Part 1 of CLOSURE_PLAN.md).

The operator is Theta(t) = sum_j theta_j(t) O_j with a fixed set of real operators O_j that conserve the number of nucleons and do not depend on the component. With E_kk' = sum_s c^dag_ks c_k's and n_x = E_xx the sets are

    P1   E_kk'
    P2n  P1 and E_kk' n_x with x equal to k' or a neighbor of k'
    P2   P1 and E_kk' n_x for all x
    P3   P2 and E_kk' n_x n_y for x <= y.

The order is fixed as written, with n_x at the right of E_kk'. Therefore, |b_j> = O_j^dag |Psi> = n_x E_k'k |Psi>, where n_x acts after the hop from k to k', and k' is the new site of the nucleon that is moved.

In the evolution i [H, Theta] is formed in each step. The terms in the set are exact, and a term z outside the set is replaced by sum_ij O_i (S^-1)_ij <b_j|z^dag Psi>, which is the operator of the set for which the vector
O^dag |Psi> has the smallest distance from z^dag |Psi>. All vectors are used without their component along |Psi>. With the energy E = <Psi|H|Psi> this gives

    d theta/dt = -i S^-1 K theta,   S_ij = <b_i|b_j>,   C(t) = sum_ij theta_i(t) S_ij theta_j(0)^*,

where C(t) is the connected correlator <Theta(t) Theta^dag(0)>. The two generators are

    commutator    K_ij = <b_i|[H, O_j^dag] Psi>, which is the replacement above,
    hamiltonian   K_ij = <b_i|(H - E)|b_j>, which is Hermitian in the metric S.

They are equal for an eigenstate and differ by <b_i|O_j^dag (H - E) Psi> for an approximate state. With hamiltonian the frequencies are real, C(0) bounds |C(t)|, and the response is positive.

The operators are redundant, since the sum of n_x over the sites is the number of nucleons. The eigenvalues of S below cut times the largest one are removed. The rounding errors are
at most 2.4e-14 and the smallest physical eigenvalue that was found is 1.3e-12, so that cut = 1e-13 is used. The evolution is performed in the coordinates y = s^(1/2) U^T theta with S = U s U^T.

The states of ExactNucleus are symmetric in the four components, and all vectors are stored by their elements with sorted indices times the square root of the multiplicity (orthonormal basis of the symmetric states). In this basis n_x is
diagonal, so that all vectors |b_j> are products of the N^2 vectors of P1 with functions of the positions. Only the vectors of P1 are stored, and the others are formed in blocks in double precision.
"""
from itertools import combinations_with_replacement

import numpy as np
from scipy.sparse import csr_matrix, diags

CUT = 1e-13
SETS = ("P1", "P2n", "P2", "P3")
GENERATORS = ("hamiltonian", "commutator")


def operators(name, x):
    """The operators of a set for the sites x (N, 3) of a box with walls, as tuples (k, k') and (k, k', x, ...). Every set begins with the operators of P1 in the order k N + k'."""
    N = len(x)
    pairs = [(k, m) for k in range(N) for m in range(N)]
    near = np.abs(x[:, None] - x[None]).sum(axis=-1) <= 1
    if name == "P1":
        return pairs
    if name == "P2n":
        return pairs + [(k, m, y) for k, m in pairs for y in range(N) if near[m, y]]
    out = pairs + [(k, m, y) for k, m in pairs for y in range(N)]
    if name == "P2":
        return out
    if name == "P3":
        return out + [(k, m, *y) for k, m in pairs for y in combinations_with_replacement(range(N), 2)]
    raise ValueError(f"the set has to be one of {SETS}")


class SymmetricSpace:
    """The symmetric states of an ExactNucleus X in the orthonormal basis of the elements with sorted indices, with H as a sparse matrix."""

    def __init__(self, X):
        self.X, D = X, X.D
        self.keep, weight = X.symmetric_part()
        self.root, self.dim = np.sqrt(weight), len(self.keep)
        self.index = np.array(np.unravel_index(self.keep, (D,)*4))
        self.stride = D**np.arange(3, -1, -1)
        X.expand(np.zeros(self.dim))                            # forms the array of the positions
        self.position = X._position
        self.number = sum(X.occupied[i] for i in self.index)    # number[R, x] is the number of nucleons at the site x
        off = X.T - np.diag(np.diag(X.T))
        slots = int((off != 0).sum(axis=1).max())
        neighbor, value = np.tile(np.arange(D)[:, None], (1, slots)), np.zeros((D, slots))
        for a in range(D):
            b = np.flatnonzero(off[a])
            neighbor[a, :len(b)], value[a, :len(b)] = b, off[a, b]
        columns, values = np.zeros((self.dim, 4*slots), np.int32), np.zeros((self.dim, 4*slots))
        for i in range(4):
            a = self.index[i]
            for q in range(slots):
                R = self.position[self.keep + (neighbor[a, q] - a)*self.stride[i]]
                columns[:, slots*i + q], values[:, slots*i + q] = R, value[a, q]*self.root/self.root[R]
        H = csr_matrix((values.ravel(), columns.ravel(), np.arange(0, columns.size + 1, 4*slots)), shape=(self.dim,)*2)
        H.eliminate_zeros()
        diagonal = np.broadcast_to(X.potential, (D,)*4).ravel()[self.keep] + np.diag(X.T)[self.index].sum(axis=0)
        self.H = (H + diags(diagonal)).tocsr()

    def reduce(self, psi):
        return psi.ravel()[self.keep]*self.root

    def hop(self, v):
        """The vectors E_k'k v as an array (R, k N + k'), i.e. the vectors O^dag v of P1, for a real vector v. A configuration has at most one origin for each hop and component."""
        N, D = self.X.box.N, self.X.D
        values, out = v/self.root, np.zeros((self.dim, N*N))
        for k in range(N):
            for m in range(N):
                origin, sign = np.zeros(D, int), np.zeros(D)
                if (m, k) in self.X.elements:
                    i, j, s = self.X.elements[m, k]
                    origin[i], sign[i] = j, s
                column = np.zeros(self.dim)
                for q in range(4):
                    a = self.index[q]
                    use = np.flatnonzero(sign[a])
                    column[use] += sign[a[use]]*values[self.position[self.keep[use] + (origin[a[use]] - a[use])*self.stride[q]]]
                out[:, k*N + m] = column*self.root
        return out


class OperatorVectors:
    """The vectors |b_j> of a list of operators for the state psi (all D^4 elements), and the matrices of overlaps."""

    def __init__(self, space, psi, ops, energy=None):
        self.space, self.ops, N = space, ops, space.X.box.N
        self.psi = space.reduce(psi)
        self.psi = self.psi/np.linalg.norm(self.psi)
        h = space.H @ self.psi
        self.energy = float(self.psi @ h) if energy is None else energy
        self.defect = h - self.energy*self.psi                                          # (H - E) |Psi>
        self.pair = np.array([o[0]*N + o[1] for o in ops])
        kinds = sorted({o[2:] for o in ops}, key=lambda o: (len(o), o))
        self.kinds, self.kind = kinds, np.array([kinds.index(o[2:]) for o in ops])
        self.base = space.hop(self.psi)

    def factors(self, rows):
        """The functions of the positions that multiply the vectors of P1, as an array (R, kind)."""
        n = self.space.number[rows]
        out = np.ones((len(n), len(self.kinds)))
        for i, sites in enumerate(self.kinds):
            for x in sites:
                out[:, i] *= n[:, x]
        return out

    def block(self, rows, columns=slice(None), base=None):
        """The elements of the vectors with the given columns for the rows, which are a slice or a list of configurations."""
        base = self.base if base is None else base
        return base[rows][:, self.pair[columns]]*self.factors(rows)[:, self.kind[columns]]

    def rows(self, size=20000):
        return [slice(i, min(i + size, self.space.dim)) for i in range(0, self.space.dim, size)]

    def project(self, V, base=None):
        """The overlaps <b_i|V> for the columns of V."""
        return sum(self.block(r, base=base).T @ V[r] for r in self.rows())

    def matrices(self, chunk=128, images=None):
        """The overlaps for all operators without the subtraction of the component along |Psi>, as a dictionary of the arguments of generators. images is an array (R, j) in which (H - E)|b_j> is stored or None."""
        M, space, E = len(self.ops), self.space, self.energy
        S, K, F = np.zeros((M, M)), np.zeros((M, M)), np.zeros((M, M))
        for lo in range(0, M, chunk):
            use = slice(lo, min(lo + chunk, M))
            B = np.concatenate([self.block(r, use) for r in self.rows()])
            S[:, use] = self.project(B)
            B = space.H @ B - E*B
            if images is not None:
                images[:, use] = B
            K[:, use] = self.project(B)
        defect = space.hop(self.defect)
        for r in self.rows():
            F += self.block(r).T @ self.block(r, base=defect)
        psi, g = self.psi[:, None], self.defect[:, None]
        return dict(S=(S + S.T)/2, K=(K + K.T)/2, F=F, o=self.project(psi)[:, 0], a=self.project(g)[:, 0], f=self.project(psi, defect)[:, 0], asymmetry=np.abs(K - K.T).max()/np.abs(K).max())

    def vectors(self, thetas):
        """Theta^dag |Psi> = sum_j theta_j^* |b_j> for the rows of thetas, as an array (R, row)."""
        T = np.zeros((len(self.kinds), self.base.shape[1], len(thetas)), complex)
        for j, (k, p) in enumerate(zip(self.kind, self.pair)):
            T[k, p] += thetas[:, j].conj()
        out = np.zeros((self.space.dim, len(thetas)), complex)
        for r in self.rows():
            f = self.factors(r)
            for k in range(len(self.kinds)):
                out[r] += f[:, k][:, None]*(self.base[r] @ T[k].real + 1j*(self.base[r] @ T[k].imag))
        return out - np.outer(self.psi, self.psi @ out)

    def residual(self, probe, thetas, chunk=32):
        """r = |(1 - P) (H - E) Theta^dag Psi| for the rows of thetas, where P is the projector on the space of the vectors |b_j> of the ProjectedProbe. For an eigenstate the integral of r bounds the error of the vector."""
        out = []
        for lo in range(0, len(thetas), chunk):
            v = self.vectors(thetas[lo:lo + chunk])
            u = self.space.H @ v - self.energy*v
            u -= np.outer(self.psi, self.psi @ u)
            # the vectors are orthogonal to |Psi>, so that the component along |Psi> of |b_j> does not contribute
            c = probe.x.T @ (self.project(u.real) + 1j*self.project(u.imag))
            out.append(np.sqrt(np.maximum((np.abs(u)**2).sum(axis=0) - (np.abs(c)**2).sum(axis=0), 0)))
        return np.concatenate(out)


def generators(m, use=slice(None)):
    """S and the two forms of K without the component along |Psi>, from the dictionary of OperatorVectors.matrices, for the operators use."""
    if not isinstance(use, slice):
        use = np.asarray(use)
    part = lambda A: A[use][:, use]
    o, a, f = m["o"][use], m["a"][use], m["f"][use]
    S, K = part(m["S"]) - np.outer(o, o), part(m["K"])
    return S, dict(hamiltonian=K - np.outer(o, a) - np.outer(a, o), commutator=K - part(m["F"]) - np.outer(o, a - f))


class ProjectedProbe:
    """The evolution d theta/dt = -i S^-1 K theta with a Hermitian metric S, for a real or complex K."""

    def __init__(self, S, K, cut=CUT, scale=None):
        """scale is None or the factors by which the operators are multiplied before the cutoff of S is applied.

        The vector is Theta^dag |Psi> = sum_j theta_j^* |b_j>, so that theta evolves with the complex conjugates of S and K, and x and M contain these conjugates.
        """
        scale = np.ones(len(S)) if scale is None else scale
        self.S, self.K = S, K
        s, U = np.linalg.eigh(scale[:, None]*S*scale)
        use = s > cut*s[-1]
        self.values, self.rank = s, int(use.sum())
        # the smallest eigenvalue that is kept and the largest one that is removed, divided by the largest one
        self.gap = float(s[use][0]/s[-1]), float(np.abs(s[~use]).max()/s[-1]) if self.rank < len(s) else 0.0
        self.x = (scale[:, None]*U[:, use]/np.sqrt(s[use])).conj()          # theta = x y
        self.M = self.x.conj().T @ K.conj() @ self.x
        self.hermitian = bool(np.abs(self.M - self.M.conj().T).max() < 1e-6*np.abs(self.M).max())
        self._levels = None

    def coordinates(self, theta):
        return self.x.conj().T @ (self.S.conj() @ theta)

    @property
    def levels(self):
        """Frequencies in MeV and the right and left eigenvectors of the generator in the coordinates y."""
        if self._levels is None:
            if self.hermitian:
                e, u = np.linalg.eigh((self.M + self.M.conj().T)/2)
                self._levels = e, u, u.conj().T
            else:
                e, u = np.linalg.eig(self.M)
                self._levels = e, u, np.linalg.inv(u)
        return self._levels

    def growth(self):
        """The largest rate in MeV with which a mode increases."""
        return float(np.max(np.imag(self.levels[0]))) if not self.hermitian else 0.0

    def evolve(self, theta, dt, n_steps, every=1, method="exponential"):
        """Generator of theta at the times k every dt, from the eigenvectors (exponential) or with the Runge-Kutta method of fourth order (rk4), which is stable for a product of dt and the largest frequency below 2.83.

        theta(0) is replaced by its projection on the operators that are independent, which does not change Theta^dag |Psi>.
        """
        y = self.coordinates(theta).astype(complex)
        if method == "exponential":
            e, u, v = self.levels
            c = v @ y
            for i in range(0, n_steps + 1, every):
                yield self.x @ (u @ (np.exp(-1j*e*dt*i)*c))
            return
        if method != "rk4":
            raise ValueError("method has to be exponential or rk4")
        d = lambda z: -1j*(self.M @ z)
        for i in range(n_steps + 1):
            if i % every == 0:
                yield self.x @ y
            k1 = d(y)
            k2 = d(y + dt/2*k1)
            k3 = d(y + dt/2*k2)
            y = y + dt/6*(k1 + 2*k2 + 2*k3 + d(y + dt*k3))

    def correlator(self, thetas, theta):
        """C(t) for the rows theta(t) of thetas."""
        return np.asarray(thetas) @ (self.S @ theta.conj())

    def response(self, theta):
        """Frequencies and weights with C(t) = sum_n w_n exp(-i e_n t). For the generator hamiltonian they are real and w_n >= 0."""
        y = self.coordinates(theta)
        e, u, v = self.levels
        w = (y.conj() @ u)*(v @ y)
        return (e.real, w.real) if self.hermitian else (e, w)


def rank_two_vectors(space, psi):
    """The vectors O^dag |Psi> without the component along |Psi> for all operators of the ranks 1 and 2 of probe_cubic.py, as an array (R, j) with the order of the elements of its generator_matrix (theta[k, k'] followed by Y[k, l, k', l']).

    The operator of the element Y[k, l, k', l'] is (1/2) c^dag_k c^dag_l c_l' c_k' with the sums over the components, and O^dag = (1/2) (E_k'k E_l'l - delta(k, l') E_k'l).
    """
    N, s = space.X.box.N, np.arange(space.X.box.N)
    v = space.reduce(psi)
    v = v/np.linalg.norm(v)
    one = space.hop(v)
    two = np.zeros((space.dim,) + (N,)*4)
    for l in range(N):
        for m in range(N):
            two[:, :, l, :, m] = space.hop(one[:, l*N + m]).reshape(-1, N, N)/2
    for l in range(N):
        two[:, s, l, :, s] -= one[:, l*N:(l + 1)*N][None]/2
    out = np.concatenate([one, two.reshape(space.dim, -1)], axis=1)
    out -= np.outer(v, v @ out)
    return out


def hermitian_part(S, M):
    """The matrix K for ProjectedProbe from a truncated generator d x/dt = M x = -i G x with real G, such that S^-1 K is the part of G that is Hermitian in the metric S (Part 3 of CLOSURE_PLAN.md)."""
    G = 1j*M
    if np.abs(G.imag).max() > 1e-10*np.abs(G).max():
        raise ValueError("the generator has to be i times a real matrix")
    K = S @ G.real
    return (K + K.T)/2
