"""Sampled occupation states of A = 4 n nucleons for the projection of the probe with the metric of the nucleus (rlm3d/probe_projection.py), for states that are too large to be stored.

With n_x = sum_s c^dag_xs c_xs the state is

    |Psi> = exp(W) sum_r c_r prod_{s,a} d^dag_ras |0>,   d^dag_ras = sum_x phi_ra(x) c^dag_xs,   W = (1/2) sum_{x,y} u(x, y) (n_x n_y - delta_xy n_x),

where a = 1, ..., n are the occupied orbitals, which are the same for the four components s. The sum over r contains the translations of the orbitals for a state with total momentum zero in a periodic box, and the terms that are related by a symmetry for a
shell that is not filled. The samples are occupation states

    |x> = prod_{s,i} c^dag_{x_si, s} |0>,

which are stored as the array of the occupied sites x_si, with the sites of the component s at s n, ..., s n + n - 1. exp(W) is diagonal in this basis, and the anticommutation relations give the amplitude of the term r as prod_s det phi_ra(x_si).

The operators O and |b_j> = O_j^dag |Psi> are those of probe_projection.py, and b_j(x) = <x|b_j>. The matrices are the averages

    S_ij = < b_i(x)^* b_j(x) / G(x) >,   K_ij = < b_i(x)^* <x|H|b_j> / G(x) >

over occupation states that are drawn from G with the Metropolis algorithm. |<x|Psi>|^2 cannot be used for G, since b_j(x) does not vanish for all states with <x|Psi> = 0. Therefore,

    G(x) = |<x|Psi>|^2 + alpha sum_{s,k,k'} |<x| c^dag_k's c_ks |Psi>|^2

is used, which bounds |b_j(x)|^2/G(x). The number alpha is chosen such that both terms have the same weight, and the averages do not depend on it.

<x|H|b_j> is computed without an approximation from <x| c^dag_l's' c_ls' c^dag_k's c_ks |Psi>, where the first pair is a hopping term of H. The amplitudes are linear in the cofactors of the matrices phi_ra(x_si), which are also defined if the
determinant vanishes, so that no inverse is formed. The cost for one state |x> is about 6 A^2 N R operations for N sites and R terms. All amplitudes are divided by the eigenvalue of exp(W) for |x>.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit
from scipy.linalg import eig

from .probe_cubic import COMPONENTS
from .probe_projection import CUT, ProjectedProbe


@njit(cache=True, nogil=True)
def _cofactors(M, C):
    """The determinant of M and the array C with det(M with the row i replaced by v) = sum_a v[a] C[a, i]."""
    n = len(M)
    if n == 1:
        C[0, 0] = 1.0
    elif n == 2:
        C[0, 0], C[1, 0], C[0, 1], C[1, 1] = M[1, 1], -M[1, 0], -M[0, 1], M[0, 0]
    elif n == 3:
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            for a in range(3):
                b, c = (a + 1) % 3, (a + 2) % 3
                C[a, i] = M[j, b]*M[k, c] - M[j, c]*M[k, b]
    elif n == 4:
        for i in range(4):
            # minors of the two rows that are not in the pair of the row i
            j, p, q = i ^ 1, (i + 2) % 4 & 2, ((i + 2) % 4 & 2) + 1
            s = 1.0 if i % 2 == 0 else -1.0
            m01, m02, m03 = M[p, 0]*M[q, 1] - M[p, 1]*M[q, 0], M[p, 0]*M[q, 2] - M[p, 2]*M[q, 0], M[p, 0]*M[q, 3] - M[p, 3]*M[q, 0]
            m12, m13, m23 = M[p, 1]*M[q, 2] - M[p, 2]*M[q, 1], M[p, 1]*M[q, 3] - M[p, 3]*M[q, 1], M[p, 2]*M[q, 3] - M[p, 3]*M[q, 2]
            C[0, i] = s*(M[j, 1]*m23 - M[j, 2]*m13 + M[j, 3]*m12)
            C[1, i] = -s*(M[j, 0]*m23 - M[j, 2]*m03 + M[j, 3]*m02)
            C[2, i] = s*(M[j, 0]*m13 - M[j, 1]*m03 + M[j, 3]*m01)
            C[3, i] = -s*(M[j, 0]*m12 - M[j, 1]*m02 + M[j, 2]*m01)
    else:
        u, d, v = np.linalg.svd(M)
        sign = np.linalg.det(u)*np.linalg.det(v)
        for a in range(n):
            for i in range(n):
                total = 0.0
                for k in range(n):
                    p = 1.0
                    for m in range(n):
                        if m != k:
                            p *= d[m]
                    total += v[k, a]*p*u[i, k]
                C[a, i] = sign*total
    det = 0.0
    for a in range(n):
        det += M[0, a]*C[a, 0]
    return det


@njit(cache=True, nogil=True)
def _tables(x, phi, flat, c, u):
    """The amplitude <x|Psi> without exp(W), its factors for each component and term r, their cofactors, the products of c_r with the factors of the other components, and for the amplitudes <x| c^dag_x_i c_k |Psi> the change of W and the amplitude without exp(W), as arrays (i, k)."""
    R, N, n = phi.shape
    A = 4*n
    det, cof, M = np.empty((4, R)), np.empty((4, R, n, n)), np.empty((n, n))
    for s in range(4):
        for r in range(R):
            for i in range(n):
                M[i] = phi[r, x[s*n + i]]
            det[s, r] = _cofactors(M, cof[s, r])
    W, value = np.empty((4, R)), 0.0
    for r in range(R):
        a, b = det[0, r]*det[1, r], det[2, r]*det[3, r]
        W[0, r], W[1, r], W[2, r], W[3, r] = c[r]*det[1, r]*b, c[r]*det[0, r]*b, c[r]*a*det[3, r], c[r]*a*det[2, r]
        value += c[r]*a*b
    weighted = np.empty((A, R*n))
    for s in range(4):
        for r in range(R):
            for a in range(n):
                for i in range(n):
                    weighted[s*n + i, r*n + a] = W[s, r]*cof[s, r, a, i]
    T = np.dot(weighted, flat)
    total = np.zeros(N)
    for i in range(A):
        total += u[x[i]]
    lnQ = np.empty((A, N))
    for i in range(A):
        y = x[i]
        shift = total[y] - u[y, y]
        for k in range(N):
            lnQ[i, k] = total[k] - u[y, k] - shift
    return value, det, cof, W, lnQ, T


@njit(cache=True, nogil=True)
def _guide(value, lnQ, T, alpha):
    """G(x) divided by the square of the eigenvalue of exp(W), and its second term without alpha."""
    B = np.exp(lnQ)*T
    total = np.sum(B*B)
    return value*value + alpha*total, total


@njit(cache=True, nogil=True)
def _walk(rng, x, steps, phi, flat, c, u, hop, alpha):
    """Moves of one occupied mode of |x> to a neighboring or to a random site. Both proposals are symmetric. Return the number of accepted moves."""
    A, N, slots = len(x), len(u), hop.shape[1]
    value, _, _, _, lnQ, T = _tables(x, phi, flat, c, u)
    g, accepted = _guide(value, lnQ, T, alpha)[0], 0
    for _ in range(steps):
        i, old = rng.integers(0, A), 0
        old = x[i]
        y = hop[old, rng.integers(0, slots)] if rng.random() < 0.5 else rng.integers(0, N)
        if y < 0 or y == old:
            continue
        x[i] = y
        ratio = np.exp(2*lnQ[i, y])
        v, _, _, _, l, t = _tables(x, phi, flat, c, u)
        new = _guide(v, l, t, alpha)[0]
        if rng.random()*g < ratio*new:
            g, lnQ, accepted = new, l, accepted + 1
        else:
            x[i] = old
    return accepted


@njit(cache=True, nogil=True)
def _energy(x, phi, flat, c, u, hop, amp, diagonal, V, kinds, n_kinds, groups, alpha):
    """The amplitudes of |x> in |Psi>, H|Psi>, D_k|Psi>, and H D_k|Psi> divided by sqrt(G), and the second term of G divided by G. D_k is the operator of the number of pairs with the kind k. If groups has more than one row, it is followed by the parts of |Psi> from each group of terms r.

    groups[g, r] is the coefficient of the term r in the part g.
    """
    A = len(x)
    value, _, _, _, lnQ, T = _tables(x, phi, flat, c, u)
    g, second = _guide(value, lnQ, T, alpha)
    n_groups = len(groups) if len(groups) > 1 else 0
    count, energy = np.zeros(n_kinds + n_groups), 0.0
    for i in range(A):
        energy += diagonal[x[i]]
        for j in range(i):
            energy += V[x[i], x[j]]
            count[kinds[x[i], x[j]]] += 1
    h, hc, pc = energy*value, energy*value*count, value*count
    for m in range(n_groups):
        part, _, _, _, _, t = _tables(x, phi, flat, groups[m], u)
        pc[n_kinds + m] = part
        total = energy*part
        for i in range(A):
            for s in range(hop.shape[1]):
                if hop[x[i], s] >= 0:
                    total += amp[x[i], s]*np.exp(lnQ[i, hop[x[i], s]])*t[i, hop[x[i], s]]
        hc[n_kinds + m] = total
    for i in range(A):
        for s in range(hop.shape[1]):
            y = hop[x[i], s]
            if y >= 0:
                v = amp[x[i], s]*np.exp(lnQ[i, y])*T[i, y]
                h += v
                for k in range(n_kinds):
                    hc[k] += v*count[k]
                for j in range(A):
                    if j != i:
                        hc[kinds[y, x[j]]] += v
                        hc[kinds[x[i], x[j]]] -= v
    root = np.sqrt(g)
    return value/root, h/root, pc/root, hc/root, second/g


@njit(cache=True, nogil=True)
def _vectors(x, phi, flat, c, u, hop, amp, diagonal, V, near, alpha, b, hb):
    """The amplitudes <x|O^dag|Psi> for E_kk' in b[0, k', k] and of E_kk' n_y with y = near[e, k'] in b[1 + e, k', k], and <x|H O^dag|Psi> in hb, divided by sqrt(G). Return <x|Psi> and <x|H|Psi> divided by sqrt(G)."""
    R, N, n = phi.shape
    A, slots, E = len(x), hop.shape[1], len(near)
    value, det, cof, W, lnQ, T = _tables(x, phi, flat, c, u)
    root = np.sqrt(_guide(value, lnQ, T, alpha)[0])
    number, Q = np.zeros(N), np.exp(lnQ)
    b[:], hb[:] = 0, 0
    energy = 0.0
    for i in range(A):
        number[x[i]] += 1
        energy += diagonal[x[i]]
        for j in range(i):
            energy += V[x[i], x[j]]

    def add(out, number, new, v):
        out[0, new] += v
        for e in range(E):
            y = near[e, new]
            if y >= 0 and number[y] > 0:
                out[1 + e, new] += number[y]*v
    for i in range(A):
        add(b, number, x[i], Q[i]*T[i]/root)
    h = energy*value
    hb += energy*b
    # Z[i, r, k] is the factor of the term r and of the component of i in <x| c^dag_x_i c_k |Psi>
    Z = np.zeros((A, R, N))
    for i in range(A):
        s, m = i//n, i % n
        for r in range(R):
            for a in range(n):
                w = cof[s, r, a, m]
                for k in range(N):
                    Z[i, r, k] += w*flat[r*n + a, k]
    M, C, other = np.empty((n, n)), np.empty((n, n)), np.empty(R)
    for s in range(4):
        hops = [(i, q) for i in range(s*n, s*n + n) for q in range(slots) if hop[x[i], q] >= 0]
        size = len(hops)
        new, weighted, moved = np.empty((size, R)), np.empty((n, size, R*n)), np.empty((A, size, N))
        for t in range(size):
            i, q = hops[t]
            for r in range(R):
                for j in range(n):
                    M[j] = phi[r, hop[x[i], q] if s*n + j == i else x[s*n + j]]
                new[t, r] = _cofactors(M, C)
                for a in range(n):
                    for j in range(n):
                        weighted[j, t, r*n + a] = W[s, r]*C[a, j]
        for j in range(A):
            if j//n == s:
                moved[j] = np.dot(weighted[j % n], flat)
            else:
                other[:] = c
                for p in range(4):
                    if p != s and p != j//n:
                        other *= det[p]
                moved[j] = np.dot(new*other, Z[j])
        for t in range(size):
            i, q = hops[t]
            old, y = x[i], hop[x[i], q]
            h += amp[old, q]*Q[i, y]*T[i, y]
            change = u[y] - u[old]
            factor = np.exp(change)*(amp[old, q]*Q[i, y]/root)
            number[old] -= 1
            number[y] += 1
            for j in range(A):
                if j == i:
                    add(hb, number, y, (amp[old, q]/root)*Q[i]*moved[j, t])
                else:
                    add(hb, number, x[j], np.exp(-change[x[j]])*factor*Q[j]*moved[j, t])
            number[old] += 1
            number[y] -= 1
    return value/root, h/root


@njit(cache=True, nogil=True)
def _project(b, column, phase, out):
    """Add phase[k] b[e, k', k] to the element column[e, k', k] of out."""
    for e in range(b.shape[0]):
        for m in range(b.shape[1]):
            for k in range(b.shape[2]):
                if b[e, m, k] != 0:
                    out[column[e, m, k]] += phase[k]*b[e, m, k]


@njit(cache=True, nogil=True)
def _measure(rng, x, samples, between, phi, flat, c, u, hop, amp, diagonal, V, near, alpha, column, phase, size):
    """The amplitudes for samples states |x> with between moves before each of them."""
    N, E = len(u), len(near)
    b, hb = np.empty((1 + E, N, N)), np.empty((1 + E, N, N))
    B, H = np.zeros((samples, size), phase.dtype), np.zeros((samples, size), phase.dtype)
    p, h, accepted = np.empty(samples), np.empty(samples), 0
    for s in range(samples):
        accepted += _walk(rng, x, between, phi, flat, c, u, hop, alpha)
        p[s], h[s] = _vectors(x, phi, flat, c, u, hop, amp, diagonal, V, near, alpha, b, hb)
        _project(b, column, phase, B[s])
        _project(hb, column, phase, H[s])
    return B, H, p, h, accepted


@njit(cache=True, nogil=True)
def _measure_energy(rng, x, samples, between, phi, flat, c, u, hop, amp, diagonal, V, kinds, n_kinds, groups, alpha):
    p, h, second = np.empty(samples), np.empty(samples), np.empty(samples)
    size = n_kinds + (len(groups) if len(groups) > 1 else 0)
    C, D, accepted = np.empty((samples, size)), np.empty((samples, size)), 0
    for s in range(samples):
        accepted += _walk(rng, x, between, phi, flat, c, u, hop, alpha)
        p[s], h[s], C[s], D[s], second[s] = _energy(x, phi, flat, c, u, hop, amp, diagonal, V, kinds, n_kinds, groups, alpha)
    return p, h, C, D, second, accepted


class NucleusState:
    """The state of the module for the one-body Hamiltonian h and the interaction V (both N x N and real), the orbitals phi[r, x, i], and the coefficients c."""

    def __init__(self, h, V, phi, c=None, kinds=None, groups=None):
        """kinds[x, y] is the number of the value of u for each pair of sites, and u = 0 at the start. groups[r] is the group of each term r, and the weights of the groups are changed by optimize."""
        phi = np.asarray(phi, float)
        phi = np.ascontiguousarray(phi if phi.ndim == 3 else phi[None])
        self.h, self.V, self.phi = h, np.ascontiguousarray(V, dtype=float), phi
        R, self.N, self.n = phi.shape
        self.A = COMPONENTS*self.n
        self.base = np.ones(R) if c is None else np.asarray(c, float)
        self.groups = np.zeros(R, int) if groups is None else np.asarray(groups)
        self.weights = np.ones(self.groups.max() + 1)                   # weight of each group, which multiplies base
        self.flat = np.ascontiguousarray(phi.transpose(0, 2, 1).reshape(R*self.n, self.N))
        self.kinds = np.zeros((self.N,)*2, int) if kinds is None else np.ascontiguousarray(kinds)
        self.values = np.zeros(self.kinds.max() + 1)
        self.diagonal = np.diag(h).copy()
        off = np.where(np.abs(h) > 1e-12, h, 0) - np.diag(self.diagonal)
        slots = int((off != 0).sum(axis=1).max())
        self.hop, self.amp = np.full((self.N, slots), -1), np.zeros((self.N, slots))
        for x in range(self.N):
            y = np.flatnonzero(off[x])
            self.hop[x, :len(y)], self.amp[x, :len(y)] = y, off[x, y]
        self.alpha = 1/(self.A*self.N)

    @property
    def u(self):
        return self.values[self.kinds]

    @property
    def c(self):
        return self.base*self.weights[self.groups]

    @property
    def parts(self):
        """The coefficients of the terms r of each group with the weight 1."""
        return np.where(self.groups == np.arange(len(self.weights))[:, None], self.base, 0.0)

    def _arguments(self):
        return self.phi, self.flat, self.c, self.u, self.hop

    def chains(self, seed, count=4, thermal=400):
        """Generators and states |x> of independent chains after thermal moves for each nucleon. The occupied sites at the start are different in each component and are drawn from the density of the orbitals."""
        out, rho = [], (self.phi[0]**2).sum(axis=1)
        for s in np.random.SeedSequence(seed).spawn(count):
            rng = np.random.default_rng(s)
            x = np.concatenate([rng.choice(self.N, self.n, replace=False, p=(rho + 1e-3*rho.max())/np.sum(rho + 1e-3*rho.max())) for _ in range(COMPONENTS)])
            out.append((rng, x))
        with ThreadPoolExecutor(count) as pool:
            list(pool.map(lambda c: _walk(c[0], c[1], thermal*self.A, *self._arguments(), self.alpha), out))
        return out

    def sample_energy(self, chains, samples, between):
        """The arrays of _energy for samples states |x> of each chain, as a list over the chains, and the rate of accepted moves."""
        run = lambda c: _measure_energy(c[0], c[1], samples, between, *self._arguments(), self.amp, self.diagonal, self.V, self.kinds, len(self.values), self.parts, self.alpha)
        with ThreadPoolExecutor(len(chains)) as pool:
            out = list(pool.map(run, chains))
        return [x[:-1] for x in out], sum(x[-1] for x in out)/(len(chains)*samples*between)

    def balance(self, chains, samples=500, between=20):
        """Choose alpha such that both terms of G have the same weight."""
        data, _ = self.sample_energy(chains, samples, between)
        first, second = np.mean([np.mean(x[0]**2) for x in data]), np.mean([np.mean(x[4]) for x in data])
        self.alpha = first/second
        return self.alpha

    def energy(self, chains, samples=2000, between=20, parts=5):
        """The energy in MeV and its statistical error from the spread of parts sections of each chain."""
        data, _ = self.sample_energy(chains, samples, between)
        a = np.array([[np.sum(p[i]*h[i]), np.sum(p[i]**2)] for p, h, *_ in data for i in np.array_split(np.arange(samples), parts)])
        E = a[:, 0].sum()/a[:, 1].sum()
        return float(E), float(np.sqrt(np.sum((a[:, 0] - E*a[:, 1])**2)*len(a)/(len(a) - 1))/a[:, 1].sum())

    def optimize(self, chains, iterations=8, samples=2000, between=20, shift=1.0, largest=0.5, report=None):
        """Minimize the energy with respect to u and the weights of the groups of terms r with the linear method and return the energies of the iterations with their errors.

        H is diagonalized in the space of |Psi> and of (D_k - <D_k>)|Psi> with the matrices from the samples. shift in MeV is added to the diagonal elements of the second set, times their norm, and is divided by 4 in every iteration. The changes of u and of the weights are at
        most largest. u is zero for the last kind, since the number of all pairs is fixed, and the weight of the first group is not changed.
        """
        history = []
        for it in range(iterations):
            data, _ = self.sample_energy(chains, samples, between)
            p, h, C, D = (np.concatenate([x[i] for x in data]) for i in range(4))
            norm, n = np.sum(p*p), len(self.values)
            mean = p @ C/norm
            left, right = np.column_stack([p, C - mean*p[:, None]]), np.column_stack([h, D - mean*h[:, None]])
            S, H = left.T @ left/norm, left.T @ right/norm
            use = np.concatenate([[True], (np.diag(S)[1:] > 1e-6*np.diag(S)[1:].max())])
            use[[n, n + 1] if C.shape[1] > n else [n]] = False             # the last kind and the first group
            index = np.flatnonzero(use)
            S, H = S[np.ix_(use, use)], H[np.ix_(use, use)]
            history.append((float(H[0, 0]), float(np.std([np.sum(x[0]*x[1])/np.sum(x[0]**2) for x in data], ddof=1)/np.sqrt(len(data)))))
            d = np.sqrt(np.diag(S))
            S, H = S/np.outer(d, d), H/np.outer(d, d)
            extra = np.eye(len(S))*(shift/4**it + 1e-3)
            extra[0, 0] = 0
            e, v = eig(H + extra, S + 1e-6*np.eye(len(S)))
            # the solution is the state with the lowest energy among those with a large part along Psi
            size = np.abs(v[0])/np.linalg.norm(v, axis=0)
            e = np.where((size > 0.5*size.max()) & (np.abs(e.imag) < 1e-6*np.abs(e).max()), e.real, np.inf)
            v = v[:, np.argmin(e)].real
            change = v[1:]/v[0]*d[0]/d[1:]
            change *= min(1.0, largest/max(np.abs(change).max(), 1e-300))
            place = index[1:] - 1
            self.values[place[place < n]] += change[place < n]
            self.weights[place[place >= n] - n] += change[place >= n]
            if report is not None:
                report(it, *history[-1], self.values)
            for g, x in chains:
                _walk(g, x, 20*self.A, *self._arguments(), self.alpha)
        return history


class PositionOperators:
    """The sets P1, P2n, and P2 of probe_projection.py for all sites in their order, for the neighbors near[x, y] (which contain x itself)."""

    def __init__(self, name, near):
        N = len(near)
        pairs = [(k, m) for k in range(N) for m in range(N)]
        self.ops = pairs + ([] if name == "P1" else [(k, m, y) for k, m in pairs for y in range(N) if name == "P2" or near[m, y]])
        lists = [[] if name == "P1" else [y for y in range(N) if name == "P2" or near[m, y]] for m in range(N)]
        self.near = np.array([[x[e] if e < len(x) else -1 for x in lists] for e in range(max(map(len, lists)))], int).reshape(-1, N)
        place = {o: i for i, o in enumerate(self.ops)}
        self.column = np.array([[[place.get((k, m, *([y[m]] if y is not None else [])), -1) for k in range(N)] for m in range(N)] for y in [None, *self.near]])
        self.phase, self.connected = np.ones(N), False

    def theta(self, right):
        """theta(0) for the density with the diagonal matrix right of Theta^dag."""
        out = np.zeros(len(self.ops), complex)
        out[:len(right)**2] = right.conj().T.ravel()
        return out


class MomentumOperators:
    """The sets P1, P2n, and P2 of projected_alpha.py with the momentum q in units of 2 pi/(L a), which has to be different from zero, for a state with total momentum zero. O_d moves a nucleon by d, and O_de contains n at the distance e from the new site."""

    def __init__(self, name, L, q):
        if not np.any(np.array(q) % L):
            raise ValueError("the momentum has to be different from zero")
        self.L, self.q, N = L, np.array(q), L**3
        self.c = c = np.array(list(np.ndindex(L, L, L)))
        distances = [e for e in range(N) if name == "P2" or (name == "P2n" and np.minimum(c[e], L - c[e]).sum() <= 1)]
        self.ops = [(d,) for d in range(N)] + [(d, e) for d in range(N) for e in distances]
        self.near = np.array([self.site(c + c[e]) for e in distances], int).reshape(-1, N)
        place = {o: i for i, o in enumerate(self.ops)}
        self.column = np.array([[[place[(int(self.site(c[m] - c[k])), *e)] for k in range(N)] for m in range(N)] for e in [(), *((e,) for e in distances)]])
        self.phase, self.connected = np.exp(2j*np.pi*(c @ self.q)/L), True

    def site(self, x):
        return (x % self.L) @ np.array([self.L**2, self.L, 1])

    def theta(self):
        out = np.zeros(len(self.ops), complex)
        out[0] = 1
        return out

    def symmetrize(self, m):
        """The average of a matrix or an array of matrices over the symmetries of the cube that map q onto q or -q, for a real state that is invariant under all of them. For -q the matrix is complex conjugated."""
        from itertools import permutations, product
        place, total, count = {o: i for i, o in enumerate(self.ops)}, np.zeros_like(m), 0
        for order in permutations(range(3)):
            for sign in product((1, -1), repeat=3):
                move = lambda v: np.array(sign)*v[..., list(order)]
                same, other = not np.any((move(self.q) - self.q) % self.L), not np.any((move(self.q) + self.q) % self.L)
                if same or other:
                    image = self.site(move(self.c))
                    p = np.array([place[tuple(int(image[i]) for i in o)] for o in self.ops])
                    part = m[..., p[:, None], p[None, :]]
                    total, count = total + (part if same else part.conj()), count + 1
        return total/count


def sample_matrices(state, ops, chains, samples, between, parts=5, batch=250):
    """The sums of the products of the amplitudes over the samples, as a list of dictionaries over the chains and over parts sections of each chain with samples states |x>, and the rate of accepted moves.

    S and K are the sums of b_i^* b_j and b_i^* H b_j, o and a those of b_i^* <x|Psi> and b_i^* <x|H|Psi>, h that of <x|H|b_i>^* <x|Psi>, Z that of |<x|Psi>|^2, and d that of <x|Psi> <x|H|Psi>.
    """
    size, phase = len(ops.ops), ops.phase
    each = -(-samples//parts)

    def run(chain):
        found, accepted, total = [], 0, 0
        for _ in range(parts):
            m, left = {}, each
            while left:
                now = min(batch, left)
                left -= now
                B, H, p, h, good = _measure(chain[0], chain[1], now, between, *state._arguments(), state.amp, state.diagonal, state.V, ops.near, state.alpha, ops.column, phase, size)
                accepted, total, L = accepted + good, total + now*between, B.conj().T
                for k, v in (("S", L @ B), ("K", L @ H), ("o", L @ p), ("a", L @ h), ("h", H.conj().T @ p), ("Z", p @ p), ("d", p @ h)):
                    m[k] = m.get(k, 0) + v
            found.append(m)
        return found, accepted/total
    with ThreadPoolExecutor(len(chains)) as pool:
        out = list(pool.map(run, chains))
    return [m for x in out for m in x[0]], float(np.mean([x[1] for x in out]))


def combine(parts):
    return {k: sum(m[k] for m in parts) for k in parts[0]}


def centered(m, connected=False):
    """S, K, and the energy from the sums of sample_matrices. The components along |Psi> are subtracted, unless they vanish by symmetry (connected). K is <b_i|(H - E)|b_j> with H acting on b_j, and it is Hermitian only in the limit of many samples."""
    Z, E = m["Z"], m["d"]/m["Z"]
    S, K = m["S"]/Z, m["K"]/Z - E*m["S"]/Z
    if connected:
        return S, K, E
    o = m["o"]/Z
    return S - np.outer(o, o.conj()), K - np.outer(m["a"]/Z - E*o, o.conj()) - np.outer(o, m["h"].conj()/Z - E*o.conj()), E


class SampledProbe(ProjectedProbe):
    """The evolution of ProjectedProbe with the matrices of centered.

    The operators are multiplied by S_ii^(-1/2), and an eigenvalue of S is kept if it is larger than threshold times its statistical error from the parts of the samples. The Hermitian part of K is used.
    """

    def __init__(self, S, K, singles, threshold=10.0, cut=CUT):
        """singles is the array of S from each part of the samples."""
        scale = 1/np.sqrt(np.maximum(np.diag(S).real, 1e-300))
        fix = lambda M: scale[:, None]*M*scale
        s, U = np.linalg.eigh(fix(S))
        spread = np.array([np.einsum("ij,ij->j", U.conj(), fix(x) @ U).real for x in singles]).std(axis=0, ddof=1)/np.sqrt(len(singles))
        use = s > np.maximum(threshold*spread, cut*s[-1])
        self.S, self.K, self.values, self.rank = S, (K + K.conj().T)/2, s, int(use.sum())
        self.x = (scale[:, None]*U[:, use]/np.sqrt(s[use])).conj()
        self.M = self.x.conj().T @ self.K.conj() @ self.x
        self.hermitian, self._levels = True, None


def translations(phi, L):
    """The orbitals phi[x, i] moved by all vectors of the periodic lattice, as an array (r, x, i), for a state with total momentum zero."""
    c = np.array(list(np.ndindex(L, L, L)))
    return np.array([phi[((c - r) % L) @ np.array([L*L, L, 1])] for r in c])


def shell(orbitals, n):
    """Occupied orbitals of the terms r for n = 2, 3, or 4 nucleons of each component in one orbital s and three orbitals p, given as an array (x, 4), and the group of each term, for NucleusState.

    For n = 2 the orbital p has the direction v, and for n = 3 the two orbitals p are orthogonal to v. The directions v are the three axes (group 0) and the six diagonals of the faces (group 1), so that the sum is invariant under the symmetries of the
    cube. With the weights 1 and 2 of the groups the state of the p shell for n = 2 has the angular momentum zero for orbitals p with this symmetry in the continuum.
    """
    if n == 4:
        return orbitals[None], np.zeros(1, int)
    unit = np.eye(3)
    v = [*unit, *((unit[a] + t*unit[b])/np.sqrt(2) for a, b in ((0, 1), (0, 2), (1, 2)) for t in (1, -1))]
    plane = [x[None] if n == 2 else np.linalg.svd(x[None])[2][1:] for x in v]
    return np.array([np.column_stack([orbitals[:, 0], orbitals[:, 1:] @ x.T]) for x in plane]), np.repeat([0, 1], [3, 6])


def pair_kinds(c, L=None):
    """The number of the class of each pair of sites under the symmetries of the cube, in the order of the distance, and the distances in units of a. The box is periodic if L is given."""
    d = np.abs(c[:, None] - c[None])
    d = np.sort(d if L is None else np.minimum(d, L - d), axis=-1)
    kinds, index = np.unique(d.reshape(-1, 3), axis=0, return_inverse=True)
    order = np.argsort((kinds**2).sum(axis=1), kind="stable")
    place = np.empty(len(order), int)
    place[order] = np.arange(len(order))
    return place[index.reshape(d.shape[:2])], np.sqrt((kinds[order]**2).sum(axis=1))
