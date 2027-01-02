"""Sparse evolution of the density probe in strings of {1, c, c^dag, n - f}, and correlators in which a circuit evolves the state between two truncated operators.

For an eigenstate |Psi> of H with the energy E and t = t_1 + s + t_2,

    C(t) = <Psi|Theta(t) Theta^dag|Psi> = <Psi|Theta(t_1) exp(-i (H - E) s) Theta^dag(-t_2)|Psi>.

The operators are evolved for t_1 and t_2 with a truncated number of strings, and the evolution of a state for the time s is that of a circuit. H is real in the occupation states, so that Theta^dag(-t) has the complex conjugate elements of Theta(t), and
one evolved operator gives both factors for t_1 = t_2. The layers of LayeredEvolution (operator_layers.py) with the form fixed are the evolution for the time s, since the evolutions with H for different times commute.

The mode of the component i at the site x has the number m = i N + x. A string is the product of one factor for each mode in the order of the modes and is stored in 2 bits for each mode (0 for 1, 1 for n - f, 2 for c, 3 for c^dag) of one integer, which is possible for up to 32
modes. The factors are normalized with rho_f (operator_growth.py). A Trotter step consists of gates for the links of the hopping and for the pairs n_m n_m' of the interaction, which act on two modes. A gate is a 16 x 16 matrix for the two factors after the string is brought to an order
in which they are adjacent.

Dressed strings. With D(tau) = exp(i tau V_n), where V_n is the interaction, and with the rotation R(s) = exp(i H_1 s) of the hopping, a Trotter step in the order interaction, hopping, interaction gives

    Theta(t) = D(s/2) R(s) [D(s/2) Theta(t - s) D^dag(s/2)] R^dag(s) D^dag(s/2) + O(s^3).

The bracket is truncated to a sum of strings, and the outer factors are applied exactly in the correlator. The last time s of the evolution is therefore not truncated after the hopping. This is the expansion in the strings of the operators D R c_x R^dag D^dag. For an occupation state |x>, D gives a phase, and R changes every c_x to
sum_y [exp(-i h s)]_xy c_y, so that a string becomes a sum of strings. The sum of the magnitudes of its terms is at most spread^(number of c and c^dag plus 2 times the number of n - f) times that of the string, with the function spread below.
"""
from copy import copy
from itertools import combinations

import numpy as np
from numba import njit, prange
from scipy.linalg import expm
from scipy.sparse.linalg import LinearOperator, eigsh

LETTERS = ("1", "n", "c", "c^dag")


def local_factors(f):
    """The normalized factors of one mode as matrices between the states |0> and |1>."""
    c = np.array([[0.0, 1.0], [0.0, 0.0]])
    return [np.eye(2), np.diag([-f, 1 - f])/np.sqrt(f*(1 - f)), c/np.sqrt(f), c.T/np.sqrt(1 - f)]


def gate(generator, f):
    """The matrix G[S, S'] with exp(i h) S' exp(-i h) = sum_S G[S, S'] S for the products S = O_a O_b, and the generator h as a function of the matrices c_a and c_b."""
    c, z = np.array([[0.0, 1.0], [0.0, 0.0]]), np.diag([1.0, -1.0])
    a, b = np.kron(c, np.eye(2)), np.kron(z, c)
    U, o = expm(1j*generator(a, b)), local_factors(f)
    odd = lambda i: i >= 2
    S = [np.kron(o[i], np.eye(2)) @ np.kron(z if odd(j) else np.eye(2), o[j]) for i in range(4) for j in range(4)]
    p = np.kron([1 - f, f], [1 - f, f])
    G = np.array([[np.sum(p*np.einsum("ab,ab->b", s.conj(), U @ r @ U.conj().T)) for r in S] for s in S])
    return np.where(np.abs(G) > 1e-14, G, 0)                                # rounding errors would add strings


@njit(cache=True)
def _parity(x):
    x ^= x >> 32
    x ^= x >> 16
    x ^= x >> 8
    x ^= x >> 4
    x ^= x >> 2
    x ^= x >> 1
    return x & 1


ODD = 0xAAAAAAAAAAAAAAAA                                    # the upper bit of a factor is 1 for c and c^dag


@njit(cache=True)
def _apply(keys, values, a, b, G, small):
    """The strings after the gate G on the modes a < b, without the coefficients below small, and the weight that is removed."""
    n, one = len(keys), np.uint64(1)
    sa, sb = np.uint64(2*a), np.uint64(2*b)
    mask = (np.uint64(3) << sa) | (np.uint64(3) << sb)
    between = np.uint64(ODD) & ((one << sb) - one) & ~((one << np.uint64(2*a + 2)) - one)
    size = 16
    while size < 2*n:
        size *= 2
    table, count = np.full(size, -1, np.int32), 0
    rest, vectors = np.empty(n, np.uint64), np.zeros((n, 16), np.complex128)
    for i in range(n):
        key = keys[i]
        r = key & ~mask
        h = int((r*np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(20)) & (size - 1)
        while table[h] >= 0 and rest[table[h]] != r:
            h = (h + 1) & (size - 1)
        if table[h] < 0:
            table[h], rest[count] = count, r
            count += 1
        la, lb = int((key >> sa) & np.uint64(3)), int((key >> sb) & np.uint64(3))
        sign = -1.0 if lb >= 2 and _parity(r & between) else 1.0
        vectors[table[h], 4*la + lb] = sign*values[i]
    out, new, m, lost = np.empty(16*count, np.uint64), np.empty(16*count, np.complex128), 0, 0.0
    for i in range(count):
        odd = _parity(rest[i] & between)
        for x in range(16):
            total = 0j
            for y in range(16):
                if G[x, y] != 0:
                    total += G[x, y]*vectors[i, y]
            size2 = total.real**2 + total.imag**2
            if size2 == 0:
                continue
            if size2 < small*small:
                lost += size2
                continue
            if x % 4 >= 2 and odd:
                total = -total
            out[m] = rest[i] | (np.uint64(x//4) << sa) | (np.uint64(x % 4) << sb)
            new[m] = total
            m += 1
    return out[:m].copy(), new[:m].copy(), lost


@njit(cache=True, parallel=True)
def _act(keys, values, states, psi, tables, N, one, left):
    """sum_a psi[a] <a|O|b> for all b if left, and otherwise sum_b <a|O|b> psi[b] for all a, for the real state psi. states[b] are the occupied modes as bits, and the number of a state is the sum of tables[i, bits] over the components i, which is negative for other numbers of nucleons."""
    n, K, C = len(states), len(keys), len(tables)
    modes, low_bits = C*N, np.uint64((1 << N) - 1)
    out = np.zeros(n, np.complex128)
    remove, create, diagonal = np.zeros(K, np.uint64), np.zeros(K, np.uint64), np.zeros(K, np.uint64)
    scale = np.zeros(K)
    f0, f1, fc, fd = one
    for i in range(K):
        s = 1.0
        for m in range(modes):
            x = int((keys[i] >> np.uint64(2*m)) & np.uint64(3))
            bit = np.uint64(1) << np.uint64(m)
            if x == 1:
                diagonal[i] |= bit
            elif x == 2:
                remove[i] |= bit
                s *= fc
            elif x == 3:
                create[i] |= bit
                s *= fd
        scale[i] = s
    if left:                                                # <a|O|b> with b given is <b|O^dag|a>, so that c and c^dag are exchanged in the selection of the pairs
        need, empty = remove, create
    else:
        need, empty = create, remove
    for j in prange(n):
        x, total = states[j], 0j
        for i in range(K):
            if (x & need[i]) != need[i] or (x & empty[i]) != 0:
                continue
            y = x ^ need[i] ^ empty[i]
            source = 0
            for k in range(C):
                source += tables[k, int((y >> np.uint64(k*N)) & low_bits)]
            if source < 0 or psi[source] == 0:
                continue
            b = x if left else y                            # the state at the right of O
            odd, sign = need[i] | empty[i], 1.0
            w = b
            z = odd
            while z:
                low = z & (~z + np.uint64(1))
                if _parity(w & (low - np.uint64(1))):
                    sign = -sign
                z ^= low
            d = diagonal[i]
            while d:
                low = d & (~d + np.uint64(1))
                sign *= f1 if b & low else f0
                d ^= low
            total += sign*scale[i]*values[i]*psi[source]
        out[j] = total
    return out


class SparseProbe:
    """Theta(t) for the box (OpenBox in exact_box.py) with C components, the diagonal theta of the probe, the filling f, and at most size strings after each step."""

    def __init__(self, box, C, theta, f, dt, size, inner=4, small=0.0):
        """If the number of strings is larger than inner*size after a gate, the inner*size/2 strings with the largest magnitudes are kept."""
        self.box, self.C, self.N, self.f, self.dt, self.size, self.inner, self.small = box, C, box.N, f, dt, size, inner, small
        N = self.N
        if C*N > 32:
            raise ValueError("at most 32 modes are possible")
        self.keys = np.array([1 << 2*(i*N + x) for i in range(C) for x in range(N)], np.uint64)
        self.values = np.array([theta[x] for _ in range(C) for x in range(N)], complex)*np.sqrt(f*(1 - f))
        self.norm = np.sum(np.abs(self.values)**2)
        links = [(x, y, box.h[x, y]) for x in range(N) for y in range(x + 1, N) if box.h[x, y] != 0]
        half = [(i*N + x, i*N + y, gate(lambda a, b, h=h: h*dt/2*(a.T @ b + b.T @ a), f)) for x, y, h in links for i in range(C)]
        pairs = []
        for m in range(C*N):
            for k in range(m + 1, C*N):
                v = box.V[m % N, k % N]
                if v != 0 and not (m % N == k % N and m//N == k//N):
                    pairs.append((m, k, gate(lambda a, b, v=v: v*dt*(a.T @ a @ b.T @ b), f)))
        self.couplings = [(m, k, box.V[m % N, k % N]) for m, k, _ in pairs]
        self.links, self.pairs = len(half), len(pairs)
        self.gates = [(a, b, G) for a, b, G in half + pairs + half[::-1]]
        self.largest = len(self.keys)

    def keep(self, count):
        if len(self.keys) > count:
            use = np.argpartition(np.abs(self.values), len(self.keys) - count)[len(self.keys) - count:]
            self.keys, self.values = self.keys[use], self.values[use]

    def step(self):
        for a, b, G in self.gates:
            self.keys, self.values, _ = _apply(self.keys, self.values, a, b, G, self.small)
            self.largest = max(self.largest, len(self.keys))
            if len(self.keys) > self.inner*self.size:
                self.keep(self.inner*self.size//2)
        self.keep(self.size)

    def dressed(self, s):
        """The bracket for the dressed strings, as a SparseProbe with at most size strings. The operator itself is not changed."""
        out = copy(self)
        for a, b, v in self.couplings:
            out.keys, out.values, _ = _apply(out.keys, out.values, a, b, gate(lambda x, y, v=v: v*s/2*(x.T @ x @ y.T @ y), self.f), self.small)
            if len(out.keys) > self.inner*self.size:
                out.keep(self.inner*self.size//2)
        out.keep(self.size)
        return out

    @property
    def lost(self):
        return float(1 - np.sum(np.abs(self.values)**2)/self.norm)

    def magnitude(self):
        """sum_S |c_S| times the operator norm of the string S, which bounds the norm of the truncated operator and determines the number of measurements."""
        norms, out = [1.0, max(self.f, 1 - self.f)/np.sqrt(self.f*(1 - self.f)), 1/np.sqrt(self.f), 1/np.sqrt(1 - self.f)], np.abs(self.values)
        for m in range(self.C*self.N):
            out = out*np.array(norms)[((self.keys >> np.uint64(2*m)) & np.uint64(3)).astype(int)]
        return float(out.sum())


class NucleusCircuit:
    """The ground state of C n nucleons with n of them in each of the C components in the box, and the evolution of a state with the symmetric Trotter formula, which is that of a circuit."""

    def __init__(self, box, C, n, theta):
        """theta is the diagonal of the probe Theta."""
        N = box.N
        self.C, self.N, sets = C, N, list(combinations(range(N), n))
        self.shape = (len(sets),)*C
        D, bits = len(sets), np.array([sum(1 << x for x in s) for s in sets], np.int64)
        index = {b: i for i, b in enumerate(bits)}
        T = np.zeros((D, D))                                                # the hopping of one component
        for j, b in enumerate(bits):
            for y in range(N):
                for x in range(N):
                    if b >> y & 1 and box.h[x, y] != 0 and (x == y or not b >> x & 1):
                        rest = b ^ (1 << y)
                        sign = (-1)**(bin(b & ((1 << y) - 1)).count("1") + bin(rest & ((1 << x) - 1)).count("1"))
                        T[index[rest | 1 << x], j] += sign*box.h[x, y]
        place = np.indices(self.shape).reshape(C, -1)
        self.states = sum(bits[place[i]] << (i*N) for i in range(C)).astype(np.uint64)
        self.tables = np.full((C, 1 << N), -(1 << 40), np.int64)
        for i in range(C):
            self.tables[i, bits] = np.arange(D)*D**(C - 1 - i)
        occupied = np.array([[b >> x & 1 for x in range(N)] for b in bits], float)
        self.number = sum(occupied[place[i]] for i in range(C))
        self.T, self.potential = T, (((self.number @ box.V)*self.number).sum(axis=1) - self.number @ np.diag(box.V))/2
        size = len(self.states)
        start = np.exp(-(self.potential - self.potential.min())/40)*np.abs(np.prod([np.linalg.eigh(T)[1][:, 0][place[i]] for i in range(C)], axis=0))
        if size > 600:
            e, v = eigsh(LinearOperator((size, size), matvec=self.apply, dtype=float), k=1, which="SA", v0=start + 1e-3*start.max(), tol=1e-12)
        else:
            e, v = np.linalg.eigh(np.array([self.apply(x) for x in np.eye(size)]))
        self.energy, self.psi = float(e[0]), v[:, 0]
        self.chi = self.connected((self.number @ theta.conj())*self.psi)    # (Theta^dag - <Theta^dag>) |Psi>

    def turn(self, M, v):
        """The matrix M of one component applied to all components."""
        v = v.reshape(self.shape)
        for _ in range(self.C):
            v = np.moveaxis((M @ v.reshape(len(v), -1)).reshape(v.shape), 0, -1)
        return v.ravel()

    def apply(self, v):
        w, out = v.reshape(self.shape), self.potential*np.ravel(v)
        for i in range(self.C):
            out = out + np.moveaxis(np.tensordot(self.T, w, (1, i)), 0, i).ravel()
        return out

    def connected(self, v):
        return v - (self.psi @ v)*self.psi

    def factors(self, P):
        """<Psi|O for the operator O of the SparseProbe P, and O^* |Psi> with the complex conjugate elements of O, without the component along |Psi>."""
        o = local_factors(P.f)
        one = np.array([o[1][0, 0], o[1][1, 1], o[2][0, 1], o[3][1, 0]])
        left = _act(P.keys, P.values, self.states, self.psi, self.tables, self.N, one, True)
        return self.connected(left), self.connected(_act(P.keys, P.values.conj(), self.states, self.psi, self.tables, self.N, one, False))

    def dressed_factors(self, P, s):
        """The factors for the operator D(s/2) R(s) O R^dag(s) D^dag(s/2), where O is the operator of the SparseProbe P. Here D and R are applied to the state of all occupation states."""
        if s == 0:
            return self.factors(P)
        o = local_factors(P.f)
        one = np.array([o[1][0, 0], o[1][1, 1], o[2][0, 1], o[3][1, 0]])
        D, U = np.exp(0.5j*s*self.potential), expm(1j*s*self.T)
        left = _act(P.keys, P.values, self.states, self.turn(U, D*self.psi), self.tables, self.N, one, True)
        right = _act(P.keys, P.values, self.states, self.turn(U.conj(), D.conj()*self.psi), self.tables, self.N, one, False)
        return self.connected(D.conj()*self.turn(U.conj(), left)), self.connected((D*self.turn(U, right)).conj())

    def evolve(self, v, s, steps):
        """exp(-i (H - E) s) v from the symmetric Trotter formula with the given number of steps, in which the hopping is applied exactly."""
        if s == 0:
            return v
        dt = s/steps
        U, phase = expm(-0.5j*dt*self.T), np.exp(-1j*dt*(self.potential - self.energy))
        full, v = U @ U, self.turn(U, v)
        for k in range(steps):
            v = self.turn(full if k < steps - 1 else U, phase*v)
        return v

    def spectrum(self, steps=120):
        """The excitation energies and the strengths of the exact response from the Lanczos recursion."""
        norm = np.vdot(self.chi, self.chi).real
        v, basis, alpha, beta = self.chi/np.sqrt(norm), [], [], []
        for _ in range(min(steps, len(v) - 1)):
            basis.append(v)
            w = self.apply(v)
            alpha.append(np.vdot(v, w).real)
            for _ in range(2):
                for b in basis:                                             # the basis is kept orthogonal
                    w = w - np.vdot(b, w)*b
            beta.append(np.linalg.norm(w))
            if beta[-1] < 1e-8:
                break
            v = w/beta[-1]
        e, u = np.linalg.eigh(np.diag(alpha) + np.diag(beta[:len(alpha) - 1], 1) + np.diag(beta[:len(alpha) - 1], -1))
        return e - self.energy, norm*u[0]**2


def spread(h, s):
    """The largest sum of the magnitudes of the elements in a row of exp(-i h s)."""
    return float(np.abs(expm(-1j*s*h)).sum(axis=1).max())
