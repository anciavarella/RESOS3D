"""Exact ground state and density response of A = 4 n nucleons in a small open box, for tests of the evolution of the probe with the number of nucleons.

Every one of the four components contains n nucleons on N sites, and the interaction does not depend on the component. The state is an array psi[a, b, c, d] with the D = N!/(n! (N - n)!) sets of occupied sites of each component. The
hopping acts on one index, and the interaction is diagonal. Boxes with N = 8 (up to A = 16) and N = 12 (up to A = 8) can be used. The box has walls, so that the density is not uniform and no projection on the total momentum is required.
"""
from itertools import combinations, permutations, product

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigsh

from .basis import HBARC, M_N
from .probe_cubic import COMPONENTS, Expectation


def _sign(order):
    """Sign of a permutation."""
    return (-1)**sum(order[i] > order[j] for i in range(len(order)) for j in range(i + 1, len(order)))


class OpenBox:
    """The sites of a box with walls, the one-body Hamiltonian h, and the interaction V for g_0 at one site and g_1 for neighbors, in MeV."""

    def __init__(self, shape, a, g):
        self.x = np.array(list(product(*map(range, shape))))
        self.a, self.N = a, len(self.x)
        d = np.abs(self.x[:, None] - self.x[None]).sum(axis=-1)
        t = HBARC**2/(2*M_N*a**2)
        self.h = 6*t*(d == 0) - t*(d == 1)
        self.V = g[0]*(d == 0) + g[1]*(d == 1)

    def probe(self, q):
        """The matrices Theta_q, Theta_q^dag, and J = [H, Theta_q^dag] for a momentum q in fm^-1."""
        e = np.exp(1j*self.a*(self.x @ np.array(q)))
        return np.diag(e.conj()), np.diag(e), self.h*(e[None, :] - e[:, None])


class ExactNucleus:
    def __init__(self, box, n):
        self.box, self.n, N = box, n, box.N
        self.sets = list(combinations(range(N), n))
        self.index = {s: i for i, s in enumerate(self.sets)}
        self.D = D = len(self.sets)
        self.occupied = np.zeros((D, N))
        for i, s in enumerate(self.sets):
            self.occupied[i, list(s)] = 1
        # hop[k, k'] is <a| c^dag_k c_k' |b>, stored as the lists of its elements
        elements = {}
        for j, s in enumerate(self.sets):
            for r, m in enumerate(s):
                rest = s[:r] + s[r + 1:]
                for k in range(N):
                    if k not in rest:
                        new = tuple(sorted(rest + (k,)))
                        elements.setdefault((k, m), []).append((self.index[new], j, (-1)**(r + new.index(k))))
        self.elements = {key: tuple(np.array(v) for v in zip(*x)) for key, x in elements.items()}
        self.T = self.one_body(box.h).real
        self.potential = self._pairs(box.V)

    def _pairs(self, F):
        """The sum of F[x, y] over all pairs of nucleons for every element of the state."""
        same = ((self.occupied @ F)*self.occupied).sum(axis=1)/2 - np.sum(np.diag(F)*self.occupied, axis=1)/2
        pair = self.occupied @ F @ self.occupied.T
        shape = lambda x, *i: x.reshape([self.D if q in i else 1 for q in range(4)])
        return sum(shape(same, i) for i in range(4)) + sum(shape(pair, i, j) for i in range(4) for j in range(i + 1, 4))

    def correlated_state(self, phi):
        """The determinant of the orbitals phi[x, i] of every component multiplied by prod_{i < j} F(|x_i - x_j|), with the function F that has the lowest energy.

        Returns the energy in MeV, the normalized state, the squares of the distances in units of a^2, and ln F, which is 0 for the largest distance. The energy is an upper bound.
        """
        d = ((self.box.x[:, None] - self.box.x[None])**2).sum(axis=-1)
        kinds = np.unique(d)
        counts = [self._pairs(1.0*(d == k)) for k in kinds[:-1]]                # the number of all pairs is fixed
        u = np.array([np.linalg.det(phi[list(s)]) for s in self.sets])
        base = np.einsum("a,b,c,d->abcd", u, u, u, u)

        def state(x):
            power = sum(y*c for y, c in zip(x, counts))
            psi = base*np.exp(power - power.max())
            return psi/np.sqrt(np.sum(psi**2))

        def energy(x):
            psi = state(x)
            H = self.apply(psi)
            E = np.sum(psi*H)
            return E, np.array([2*np.sum(c*psi*(H - E*psi)) for c in counts])

        fit = minimize(energy, np.zeros(len(counts)), jac=True, method="BFGS", options=dict(gtol=1e-3, maxiter=40))
        return float(fit.fun), state(fit.x), kinds, np.append(fit.x, 0.0)

    def one_body(self, A):
        """The matrix of sum A[k, k'] c^dag_k c_k' for one component."""
        out = np.zeros((self.D, self.D), complex)
        for (k, m), (i, j, s) in self.elements.items():
            out[i, j] += A[k, m]*s
        return out

    def act(self, M, psi):
        """The sum over the components of the matrix M of one component."""
        D, M = self.D, M.astype(np.result_type(M, psi))
        out = (M @ psi.reshape(D, -1)).reshape(psi.shape)
        for i in range(1, 3):
            out += np.matmul(M, psi.reshape(D**i, D, -1)).reshape(psi.shape)
        out += (psi.reshape(-1, D) @ M.T).reshape(psi.shape)
        return out

    def apply(self, psi):
        return self.act(self.T, psi) + self.potential*psi

    def ground_state(self):
        shape = (self.D,)*4
        H = LinearOperator((self.D**4,)*2, matvec=lambda x: self.apply(x.reshape(shape)).ravel(), dtype=float)
        start = np.exp(-(self.potential - self.potential.min())/40)
        T = np.linalg.eigh(self.T)[1][:, 0]
        start = start*np.einsum("a,b,c,d->abcd", T, T, T, T)
        e, v = eigsh(H, k=1, which="SA", v0=start.ravel(), tol=1e-9, ncv=20)
        return float(e[0]), v[:, 0].reshape(shape)

    def response(self, chi, steps=120):
        """Energies and strengths of the state chi."""
        norm = np.vdot(chi, chi).real
        v, old, alpha, beta = chi/np.sqrt(norm), None, [], []
        for _ in range(steps):
            w = self.apply(v)
            alpha.append(np.vdot(v, w).real)
            w = w - alpha[-1]*v - (beta[-1]*old if old is not None else 0)
            beta.append(np.sqrt(np.vdot(w, w).real))
            if beta[-1] < 1e-9:
                break
            old, v = v, w/beta[-1]
        e, u = eigh_tridiagonal(alpha, beta[:-1])
        return e, norm*u[0]**2

    def density(self, psi):
        """rho[k, k'] = <c^dag_k c_k'> of one component."""
        x = psi.reshape(self.D, -1)
        R = x.conj() @ x.T
        return self._contract(R)

    def _contract(self, R):
        out = np.zeros((self.box.N,)*2, R.dtype)
        for (k, m), (i, j, s) in self.elements.items():
            out[k, m] = np.sum(s*R[i, j])
        return out

    def expectation(self, left, chi):
        """The Expectation of probe_cubic.py for the state left at the left and chi = X |right> at the right."""
        D, N = self.D, self.box.N
        R = left.conj().reshape(D, -1) @ chi.reshape(D, -1).T
        one = COMPONENTS*self._contract(R)
        pair = (left.conj().reshape(D*D, -1) @ chi.reshape(D*D, -1).T).reshape(D, D, D, D)         # [a, b, a', b'] for two components
        two = np.zeros((N,)*4, complex)
        half = np.zeros((N, N, D, D), complex)
        for (k, m), (i, j, s) in self.elements.items():
            half[k, m] = np.einsum("q,qbc->bc", s, pair[i, :, j, :])
        for (l, o), (i, j, s) in self.elements.items():
            two[:, l, :, o] = np.einsum("q,kmq->km", s, half[:, :, i, j])
        two *= COMPONENTS*(COMPONENTS - 1)
        if self.n > 1:          # two nucleons of one component, c^dag_k c^dag_l c_l' c_k' = c^dag_k c_k' c^dag_l c_l' - delta(k', l) c^dag_k c_l'
            matrices = {key: self._matrix(key) for key in self.elements}
            for (l, o), B in matrices.items():
                x = R @ B.T                 # sum_b R[a, b] B[c, b]
                for (k, m), (i, j, s) in self.elements.items():
                    two[k, l, m, o] += COMPONENTS*np.sum(s*x[i, j])
            for k in range(N):
                for l in range(N):
                    for o in range(N):
                        two[k, l, l, o] -= one[k, o]
        return Expectation(one, two)

    def _removals(self, r):
        """The sorted sets t of r sites and, for every set of n - r other sites, the index of the configuration a that contains both and the sign of c_t[r-1] ... c_t[0] |a>, which is 0 if the sets share a site."""
        N, tuples, out = self.box.N, list(combinations(range(self.box.N), r)), []
        for rest in combinations(range(N), self.n - r):
            index, sign = np.zeros(len(tuples), int), np.zeros(len(tuples))
            for q, t in enumerate(tuples):
                if not set(t) & set(rest):
                    a = tuple(sorted(rest + t))
                    index[q], sign[q] = self.index[a], (-1)**sum(a.index(x) - i for i, x in enumerate(t))
            out.append((index, sign))
        return np.array(tuples), out

    def expectation_three(self, left, chi):
        """three[k, l, m, k', l', m'] = <left| c^dag_k c^dag_l c^dag_m c_m' c_l' c_k' |chi> summed over the components of the three nucleons, for the Expectation of the rank 3 and for states that are symmetric in the components.

        The three nucleons are in three components (24 choices), two of them are in one component (12 choices for each of the three pairs), or all are in one component (4 choices). In a component, the matrix element of
        c^dag_k c_k' between two configurations does not vanish only if both consist of k or k' and the same n - 1 other sites. Therefore, the sum over the configurations is a sum over the other sites of products of
        matrices with the rows (k, l, m) and the columns (k', l', m'), and no array with more elements than the state is formed. The same holds for two and three nucleons in one component with n - 2 and n - 3 other
        sites. For three components, the sets of other sites are taken in one order and the result is made symmetric. The cost for two nucleons in each component on 16 sites is 5e12 operations, where
        expectation_three_from_two requires 256 products with 3e12 operations each.
        """
        if not np.iscomplexobj(left) and np.iscomplexobj(chi):
            return self.expectation_three(left, chi.real) + 1j*self.expectation_three(left, chi.imag)
        D, N, n = self.D, self.box.N, self.n
        shape = lambda x, i, r: x.reshape([len(x) if q == i else 1 for q in range(r)])
        _, one = self._removals(1)

        def part(state, sets, tail):
            """The elements of the state for the configurations of each set, with the signs, as a matrix with the remaining components as columns."""
            out = state[np.ix_(*(x[0] for x in sets))]
            for i, x in enumerate(sets):
                out = out*shape(x[1], i, out.ndim)
            return out.reshape(-1, tail)
        # three components
        total = np.zeros((N**3, N**3), np.result_type(left, chi))
        for i in range(len(one)):
            for j in range(i, len(one)):
                for p in range(j, len(one)):
                    sets = (one[i], one[j], one[p])
                    total += (part(left, sets, D).conj() @ part(chi, sets, D).T)/{1: 6, 2: 2, 3: 1}[len({i, j, p})]
        total = total.reshape((N,)*6)
        out = 24*sum(total.transpose(*q, *(3 + x for x in q)) for q in permutations(range(3)))
        if n >= 2:
            # c^dag_k c^dag_l c_l' c_k' in one component for k < l and k' < l' and c^dag_m c_m' in another one
            pairs, two = self._removals(2)
            P = len(pairs)
            total = np.zeros((P*N, P*N), out.dtype)
            for x in two:
                for y in one:
                    total += part(left, (x, y), D*D).conj() @ part(chi, (x, y), D*D).T
            total = total.reshape(P, N, P, N).transpose(0, 2, 1, 3)
            U = np.zeros((N,)*6, out.dtype)
            for a, b, sign in ((0, 1, 1), (1, 0, -1)):
                for c, d, other in ((0, 1, 1), (1, 0, -1)):
                    U[pairs[:, a][:, None], pairs[:, b][:, None], :, pairs[:, c][None, :], pairs[:, d][None, :], :] = sign*other*total
            out += 12*(U + U.transpose(0, 2, 1, 3, 5, 4) + U.transpose(2, 0, 1, 5, 3, 4))
        if n >= 3:
            triples, three = self._removals(3)
            R = left.reshape(D, -1).conj() @ chi.reshape(D, -1).T
            total = sum(x[1][:, None]*x[1][None, :]*R[np.ix_(x[0], x[0])] for x in three)
            U = np.zeros((N,)*6, out.dtype)
            for q in permutations(range(3)):
                for r in permutations(range(3)):
                    U[tuple(triples[:, i][:, None] for i in q) + tuple(triples[:, i][None, :] for i in r)] = _sign(q)*_sign(r)*total
            out += 4*U
        return out

    def expectation_three_from_two(self, left, chi, base=None):
        """The array of expectation_three from N^2 calls of expectation, which is used as a check.

        With E[k, k'] the sum over the components of c^dag_k c_k', the operator is E[k, k'] c^dag_l c^dag_m c_m' c_l' - delta(k', l) c^dag_k c^dag_m c_m' c_l' - delta(k', m) c^dag_k c^dag_l c_l' c_m', and the first term
        is the array two of expectation for the state E[k', k] |left>. base is the Expectation of left and chi.
        """
        N, E = self.box.N, self._dense()
        two = (self.expectation(left, chi) if base is None else base).two
        out = np.zeros((N,)*6, complex)
        for k in range(N):
            for o in range(N):
                out[k, :, :, o] = self.expectation(self.act(E[o, k], left), chi).two
                out[k, o, :, o] -= two[k]
                out[k, :, o, o] -= two[k].transpose(0, 2, 1)
        return out

    def _dense(self):
        """E[k, k', a, b] = <a| c^dag_k c_k' |b> for one component."""
        if not hasattr(self, "_E"):
            self._E = np.zeros((self.box.N, self.box.N, self.D, self.D))
            for (k, m), (i, j, s) in self.elements.items():
                self._E[k, m, i, j] = s
        return self._E

    def apply_operator(self, theta, Y, psi):
        """(sum theta[k, k'] c^dag_k c_k' + (1/2) sum Y[k, l, k', l'] c^dag_k c^dag_l c_l' c_k') psi with the sums over the components of probe_cubic.py, for a state psi that is symmetric in the components.

        Y is symmetric under the exchange of the two nucleons or None. The operator on two different components is a matrix of dimension D^2, which is applied to the first two components, and the other pairs follow from the symmetry.
        """
        D, N, E = self.D, self.box.N, self._dense()
        psi = psi.astype(complex)
        M = np.einsum("km,kmab->ab", theta, E)
        if Y is not None:
            flat = E.reshape(N*N, D*D)
            B = (Y.transpose(0, 2, 1, 3).reshape(N*N, N*N) @ flat)                              # sum over l, l' of Y[k, l, k', l'] E[l, l']
            # two nucleons of one component, c^dag_k c^dag_l c_l' c_k' = E[k, k'] E[l, l'] - delta(k', l) E[k, l']
            M = M + np.einsum("kmab,kmbc->ac", E, B.reshape(N, N, D, D))/2 - np.einsum("km,kmab->ab", np.einsum("kllm->km", Y), E)/2
            K = (flat.T @ B).reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D*D, D*D)
            two = (K @ psi.reshape(D*D, D*D)).reshape(psi.shape)
        one = (M @ psi.reshape(D, -1)).reshape(psi.shape)
        out = sum(np.moveaxis(one, 0, i) for i in range(4))
        if Y is not None:
            out = out + sum(np.moveaxis(two, (0, 1), (i, j)) for i in range(4) for j in range(i + 1, 4))
        return out

    def class_expectation(self, left, chi):
        """T[k, l, x, k'] = <left| sum over the components of c^dag_k c^dag_l c^dag_x c_x c_l c_k' |chi> for states that are symmetric in the components.

        The operator is c^dag_k c_k' F, where the function F of the occupations of the sites is (N_l - delta(l, k')) (N_x - delta(x, k')) - delta(l, x) (N_l - delta(l, k')).
        """
        D, N, shape = self.D, self.box.N, (self.D,)*4
        number = [sum(self.occupied[:, l].reshape([D if q == i else 1 for q in range(4)]) for i in range(4)) for l in range(N)]
        one = lambda v: COMPONENTS*self._contract(left.conj().reshape(D, -1) @ v.reshape(D, -1).T)
        plain, single = one(chi), [one(number[l]*chi) for l in range(N)]
        T, s = np.zeros((N,)*4, complex), np.arange(N)
        for l in range(N):
            v = number[l]*chi
            for x in range(l, N):
                T[:, l, x, :] = T[:, x, l, :] = one(number[x]*v)
            T[:, l, :, l] -= np.array(single).transpose(1, 0, 2)[:, :, l]               # delta(l, k') N_x
            T[:, :, l, l] -= np.array(single).transpose(1, 0, 2)[:, :, l]               # delta(x, k') N_l
            T[:, l, l, :] -= single[l]                                                    # delta(l, x) N_l
            T[:, l, l, l] += 2*plain[:, l]
        return T

    def apply_operator_reduced(self, theta, Y, psi):
        """The elements with sorted indices of apply_operator, for a real state psi with more elements than can be stored several times.

        The matrices and the results are stored in single precision, and the sum over the components is taken only for the elements with sorted indices.
        """
        D, N, E = self.D, self.box.N, self._dense()
        keep, _ = self.symmetric_part()
        index = np.array(np.unravel_index(keep, (D,)*4))
        pick = lambda array, order: array.ravel()[np.ravel_multi_index(index[order], (D,)*4)]
        psi = psi.astype(np.float32)
        flat = E.reshape(N*N, D*D).astype(np.float32)
        B = Y.transpose(0, 2, 1, 3).reshape(N*N, N*N).astype(np.complex64) @ flat
        M = np.einsum("km,kmab->ab", theta, E) + np.einsum("kmab,kmbc->ac", E, B.reshape(N, N, D, D))/2 - np.einsum("km,kmab->ab", np.einsum("kllm->km", Y), E)/2
        one = (M.astype(np.complex64) @ psi.reshape(D, -1)).reshape((D,)*4)
        out = sum(pick(one, [i] + [q for q in range(4) if q != i]) for i in range(4)).astype(complex)
        del one
        K = np.ascontiguousarray((flat.T @ B).reshape(D, D, D, D).transpose(0, 2, 1, 3)).reshape(D*D, D*D)
        two = (K @ psi.reshape(D*D, D*D)).reshape((D,)*4)
        del K
        for i in range(4):
            for j in range(i + 1, 4):
                out += pick(two, [i, j] + [q for q in range(4) if q not in (i, j)])
        return out

    def symmetric_part(self):
        """The positions of the elements psi[a, b, c, d] with a <= b <= c <= d and the number of elements that are equal to each of them for a symmetric state."""
        if not hasattr(self, "_sorted"):
            a, b, c, d = np.meshgrid(*(np.arange(self.D),)*4, indexing="ij", sparse=True)
            keep = np.flatnonzero(((a <= b) & (b <= c) & (c <= d)).ravel())
            i = np.array(np.unravel_index(keep, (self.D,)*4))
            runs, count = np.ones(len(keep)), np.ones(len(keep))
            # 24 divided by the product of the factorials of the numbers of equal indices
            for q in range(1, 4):
                runs = np.where(i[q] == i[q - 1], runs + 1, 1)
                count = count*runs
            self._sorted = keep, 24/count
        return self._sorted

    def expand(self, values):
        """The symmetric state psi[a, b, c, d] from its elements with sorted indices."""
        if not hasattr(self, "_position"):
            keep, _ = self.symmetric_part()
            index, D = np.array(np.unravel_index(keep, (self.D,)*4)), self.D
            self._position = np.zeros(D**4, np.int32)
            for first in range(4):
                rest = [i for i in range(4) if i != first]
                for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
                    self._position[np.ravel_multi_index(index[[first] + [rest[i] for i in order]], (D,)*4)] = np.arange(len(keep))
        return values[self._position].reshape((self.D,)*4)

    def _reduced_apply(self, y):
        """H on a symmetric state that is given by its elements with sorted indices times the square root of their multiplicity, which are the coefficients in an orthonormal basis of the symmetric states."""
        keep, weight = self.symmetric_part()
        root = np.sqrt(weight)
        out = self.apply(self.expand(y.real/root)).ravel()[keep]*root
        if np.iscomplexobj(y):
            out = out + 1j*self.apply(self.expand(y.imag/root)).ravel()[keep]*root
        return out

    def ground_state_symmetric(self):
        """The ground state as in ground_state, with the Lanczos vectors in the space of the symmetric states. Only one state of all D^4 elements is stored at a time, which is required for 8 nucleons on 16 sites."""
        keep, weight = self.symmetric_part()
        root = np.sqrt(weight)
        T = np.linalg.eigh(self.T)[1][:, 0]
        start = (np.exp(-(self.potential - self.potential.min())/40)*np.einsum("a,b,c,d->abcd", T, T, T, T)).ravel()[keep]*root
        H = LinearOperator((len(keep),)*2, matvec=self._reduced_apply, dtype=float)
        e, v = eigsh(H, k=1, which="SA", v0=start, tol=1e-9, ncv=20)
        psi = self.expand(v[:, 0]/root)
        return float(e[0]), psi/np.sqrt(np.sum(psi**2))

    def response_symmetric(self, chi, steps=120):
        """Energies and strengths as in response, for a symmetric state chi that is given by its elements with sorted indices."""
        keep, weight = self.symmetric_part()
        v = chi*np.sqrt(weight)
        norm = np.vdot(v, v).real
        v, old, alpha, beta = v/np.sqrt(norm), None, [], []
        for _ in range(steps):
            w = self._reduced_apply(v)
            alpha.append(np.vdot(v, w).real)
            w = w - alpha[-1]*v - (beta[-1]*old if old is not None else 0)
            beta.append(np.sqrt(np.vdot(w, w).real))
            if beta[-1] < 1e-9:
                break
            old, v = v, w/beta[-1]
        e, u = eigh_tridiagonal(alpha, beta[:-1])
        return e, norm*u[0]**2

    def _matrix(self, key):
        i, j, s = self.elements[key]
        out = np.zeros((self.D, self.D))
        out[i, j] = s
        return out
