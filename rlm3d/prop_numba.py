"""Fast propagation in the basis {1, c, c^dag, c^dag c} with w_max = A (Stage 4).

The stored products are those of A annihilation operators, and their coefficients are the amplitudes
of <0| O(t) with the states of A nucleons (Appendix A of the note). All states of one symmetry sector
are stored in an array. The sector is (M_L, 2 S_z, 2 T_z), or (2 J_z, 2 T_z) with one pion exchange. The pairs of states that are coupled by each fermion term are determined
once, so that a Trotter step is a sequence of rotations of two amplitudes without a search. The
only truncation is the cutoff delta, which is applied to both amplitudes after every rotation. This is
equal to cut="term" in prop_opbasis.py. The kernels use one thread.
"""
import math
import time
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from numba import njit

from .angular import orbitals
from .hamiltonian import hamiltonian_terms
from .records import RowBudgetExceeded, TimeBudgetExceeded, TruncationRecord
from .trotter import trotter_terms


def quantum_number_codes(p):
    """One integer per mode that contains (m, 2 s_z, 2 t_z). The integers of several modes add.

    With one pion exchange the tensor force conserves only m + s_z, and the integer contains 2 (m + s_z)
    and 2 t_z.
    """
    j = np.arange(p.n_modes)
    m = np.array([m for _, m in orbitals(p.l_max)])[(j//4) % (p.l_max + 1)**2]
    if p.r_0 is not None:
        return (2*m + 1 - 2*((j//2) % 2) + 100000*(1 - 2*(j % 2))).astype(np.int64)
    return (m + 1000*((1 - 2*((j//2) % 2)) + 100*(1 - 2*(j % 2)))).astype(np.int64)


@njit(cache=True)
def _next_subset(s, n):
    """Next increasing sequence in lexicographic order, or False after the last one."""
    k = s.shape[0]
    i = k - 1
    while i >= 0 and s[i] == n - k + i:
        i -= 1
    if i < 0:
        return False
    s[i] += 1
    for q in range(i + 1, k):
        s[q] = s[q - 1] + 1
    return True


@njit(cache=True)
def _subsets(n, k, codes, target, select, out, out_codes):
    """Store the subsets of k modes, only those with the code target if select, and count them.

    The subsets are only counted if out is empty.
    """
    s = np.arange(k)
    count = 0
    while True:
        c = 0
        for q in range(k):
            c += codes[s[q]]
        if not select or c == target:
            if out.shape[0] > 0:
                for q in range(k):
                    out[count, q] = s[q]
                out_codes[count] = c
            count += 1
        if not _next_subset(s, n):
            return count


def subsets(n, k, codes, target=None):
    """Array of the subsets of k of the n modes and their codes, in lexicographic order."""
    if k == 0:
        return np.zeros((1, 0), np.int16), np.zeros(1, np.int64)
    args = (n, k, codes, 0 if target is None else target, target is not None)
    count = _subsets(*args, np.zeros((0, k), np.int16), np.zeros(0, np.int64))
    out, out_codes = np.zeros((count, k), np.int16), np.zeros(count, np.int64)
    if count:
        _subsets(*args, out, out_codes)
    return out, out_codes


@njit(cache=True)
def _key(modes, bits):
    """Integer that contains the modes. The order of the keys is the lexicographic order."""
    k = np.int64(0)
    for x in modes:
        k = k << bits | np.int64(x)
    return k


@njit(cache=True)
def _keys(states, bits):
    out = np.empty(states.shape[0], np.int64)
    for i in range(states.shape[0]):
        out[i] = _key(states[i], bits)
    return out


@njit(cache=True)
def _find(keys, key):
    lo, hi = 0, keys.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < keys.shape[0] and keys[lo] == key else -1


@njit(cache=True)
def _insert(modes, m, x):
    """Insert x in the first m sorted entries. Return the sign of moving c^dag_x to its place."""
    q = m
    while q > 0 and modes[q - 1] > x:
        modes[q] = modes[q - 1]
        q -= 1
    modes[q] = x
    return -1 if q & 1 else 1


@njit(cache=True)
def _state(spec, new, bits, work):
    """Key and sign of c^dag_new[0] c^dag_new[1] ... c^dag_spec |0>."""
    m = spec.shape[0]
    for q in range(m):
        work[q] = spec[q]
    sign = 1
    for q in range(new.shape[0] - 1, -1, -1):
        sign *= _insert(work, m, new[q])
        m += 1
    return _key(work[:m], bits), sign


@njit(cache=True)
def _pairs(cre, ann, spec, first, last, keys, bits, start, I, J):
    """Coupled states of all terms with the same number of modes, or only their number.

    The element of a term is coef times +1, or -1 if J is stored as ~j. The terms are equal to
    c^dag_a c^dag_b c_d c_c + h.c., so the state c^dag_c c^dag_d |X> is mapped to c^dag_a c^dag_b |X>.
    The pairs are stored if I is not empty. A negative result reports a state outside of the sector.
    """
    work = np.empty(cre.shape[1] + spec.shape[1], np.int64)
    n = 0
    for t in range(cre.shape[0]):
        start[t] = n
        for r in range(first[t], last[t]):
            ok = True
            for x in spec[r]:
                for q in range(cre.shape[1]):
                    if x == cre[t, q] or x == ann[t, q]:
                        ok = False
            if not ok:
                continue
            if I.shape[0] > 0:
                ka, sa = _state(spec[r], ann[t], bits, work)
                kc, sc = _state(spec[r], cre[t], bits, work)
                i, j = _find(keys, ka), _find(keys, kc)
                if i < 0 or j < 0:
                    return -1
                I[n] = i
                J[n] = j if sa == sc else ~j
            n += 1
    start[cre.shape[0]] = n
    return n


@njit(cache=True)
def _step(x, kind, which, cos, sin, start, I, J, phases, cut2, rec):
    """One Trotter step. x contains the real and imaginary parts, and rec collects the removals."""
    for g in range(kind.shape[0]):
        if kind[g] == 0:
            f = phases[which[g]]
            for i in range(x.shape[0]):
                a, b = x[i, 0], x[i, 1]
                x[i, 0] = a*f[i, 0] - b*f[i, 1]
                x[i, 1] = a*f[i, 1] + b*f[i, 0]
            continue
        c, s0 = cos[g], sin[g]
        for k in range(start[which[g]], start[which[g] + 1]):
            i, j, s = np.int64(I[k]), np.int64(J[k]), s0
            if j < 0:
                j, s = ~j, -s0
            a, b, u, v = x[i, 0], x[i, 1], x[j, 0], x[j, 1]
            if a == 0 and b == 0 and u == 0 and v == 0:
                continue
            x[i, 0], x[i, 1] = c*a + s*v, c*b - s*u
            x[j, 0], x[j, 1] = c*u + s*b, c*v - s*a
            if cut2 > 0:
                for q in (i, j):
                    w = x[q, 0]**2 + x[q, 1]**2
                    if 0 < w < cut2:
                        rec[0] += 1
                        rec[1] += math.sqrt(w)
                        rec[2] += w
                        x[q, 0] = x[q, 1] = 0


class Compiled(NamedTuple):
    """Arrays of a Trotter step for the kernel _step."""
    kind: np.ndarray
    which: np.ndarray
    cos: np.ndarray
    sin: np.ndarray
    start: np.ndarray
    I: np.ndarray
    J: np.ndarray
    phases: np.ndarray

    @property
    def rotations(self):
        """Number of rotations of two amplitudes in one step."""
        n = np.diff(self.start)
        return int(n[self.which[self.kind == 1]].sum())

    @property
    def memory(self):
        """Memory of the arrays in bytes."""
        return sum(x.nbytes for x in self)


class NucleonBasis:
    """All states c^dag_{m_1} ... c^dag_{m_A} |0> of one sector, with m_1 < ... < m_A.

    The sector is given by any set of A modes that belongs to it. If mask is given, only the states with modes
    for which it is True are included, and the terms must not contain other modes. The argument codes replaces the quantum
    numbers of the basis |r l m> (cubic.py). In this case the terms and the factors have to be given to hamiltonian and compile.
    """

    def __init__(self, p, modes, max_states=200_000_000, mask=None, codes=None):
        self.p, self.A = p, len(modes)
        self.codes = quantum_number_codes(p) if codes is None else codes
        self.target = int(self.codes[list(modes)].sum())
        self.bits = max(1, (p.n_modes - 1).bit_length())
        if self.bits*self.A > 63:
            raise ValueError("a state does not fit into 63 bits")
        if math.comb(p.n_modes, self.A) > 100*max_states:
            raise RowBudgetExceeded(math.comb(p.n_modes, self.A), max_states, 0)
        self.states, _ = subsets(p.n_modes, self.A, self.codes, self.target)
        self.mask = mask
        if mask is not None:
            self.states = self.states[mask[self.states].all(axis=1)]
        self.dim = len(self.states)
        self.keys = _keys(self.states, self.bits)

    def index(self, modes):
        """Row of the state with these increasing modes."""
        i = _find(self.keys, _key(np.array(modes), self.bits))
        if i < 0:
            raise ValueError(f"the modes {tuple(modes)} are not a state of the sector")
        return i

    def vector(self, source):
        """Real vector of sum s c^dag_{m_1} ... c^dag_{m_A} |0> with increasing modes."""
        v = np.zeros(self.dim)
        for modes, s in source.items():
            v[self.index(modes)] = s
        return v

    def pairs(self, terms, max_pairs=1_500_000_000):
        """Arrays (start, I, J) for a list of terms, which may contain one-, two-, and three-body terms."""
        parts, order = [], []
        for n in (1, 2, 3):
            ids = [k for k, t in enumerate(terms) if len(t.cre) == n]
            if not ids or n > self.A:
                order += ids
                parts.append((np.zeros(len(ids) + 1, np.int64), np.zeros(0, np.int32)))
                parts[-1] += (np.zeros(0, np.int32),)
                continue
            spec, c = subsets(self.p.n_modes, self.A - n, self.codes)
            if self.mask is not None:
                use = self.mask[spec].all(axis=1)
                spec, c = spec[use], c[use]
            by_code = np.argsort(c, kind="stable")
            spec, c = spec[by_code], c[by_code]
            cre, ann = (np.array([getattr(terms[k], x) for k in ids], np.int64) for x in ("cre", "ann"))
            rest = self.target - self.codes[ann].sum(axis=1)
            args = (cre, ann, spec, np.searchsorted(c, rest, "left"), np.searchsorted(c, rest, "right"),
                    self.keys, self.bits)
            start = np.zeros(len(ids) + 1, np.int64)
            empty = np.zeros(0, np.int32)
            total = _pairs(*args, start, empty, empty)
            if total > max_pairs:
                raise RowBudgetExceeded(total, max_pairs, 0)
            I, J = np.zeros(total, np.int32), np.zeros(total, np.int32)
            if total and _pairs(*args, start, I, J) < 0:
                raise ValueError("a term connects two sectors")
            parts.append((start, I, J))
            order += ids
        offset = np.cumsum([0] + [len(x[1]) for x in parts])
        start = np.concatenate([x[0][:-1] + q for x, q in zip(parts, offset)] + [offset[-1:]])
        return np.array(order), start, np.concatenate([x[1] for x in parts]), np.concatenate([x[2] for x in parts])

    def hamiltonian(self, terms=None):
        """Sparse Hamiltonian of the sector in MeV, for the exact evolution in continuous time."""
        terms = hamiltonian_terms(self.p) if terms is None else terms
        order, start, I, J = self.pairs(terms)
        h = np.repeat([terms[k].coef for k in order], np.diff(start))
        off = np.repeat([not terms[k].diagonal for k in order], np.diff(start))
        h = np.where(J < 0, -h, h)
        J = np.where(J < 0, ~J, J)
        return sp.csr_matrix((np.concatenate([h, h[off]]),
                              (np.concatenate([I, J[off]]), np.concatenate([J, I[off]]))),
                             shape=(self.dim,)*2)

    def compile(self, factors):
        """Arrays of a Trotter step given as pairs (list of terms, time) by trotter_terms.

        The coupled states of a term are stored once, although a symmetric step contains it twice.
        Adjacent diagonal terms are combined into one vector of phases, which does not change the
        magnitude of any amplitude.
        """
        sequence = [(t, tau) for terms, tau in factors for t in terms]
        terms = list(dict.fromkeys(t for t, _ in sequence))
        order, start, I, J = self.pairs(terms)
        block = {terms[k]: b for b, k in enumerate(order)}
        kind, which, cos, sin, phases, known = [], [], [], [], [], {}

        def close(diagonal):
            key = tuple(diagonal)
            if key not in known:
                angle = np.zeros(self.dim)
                for b, theta in diagonal:
                    angle[I[start[b]:start[b + 1]]] += theta
                known[key] = len(phases)
                phases.append(np.stack([np.cos(angle), -np.sin(angle)], axis=1))
            kind.append(0)
            which.append(known[key])
            cos.append(1.0)
            sin.append(0.0)

        diagonal = []
        for t, tau in sequence:
            b, theta = block[t], t.coef*tau
            if t.diagonal:
                diagonal.append((b, theta))
                continue
            if start[b] == start[b + 1]:
                continue
            if diagonal:
                close(diagonal)
                diagonal = []
            kind.append(1)
            which.append(b)
            cos.append(math.cos(theta))
            sin.append(math.sin(theta))
        if diagonal:
            close(diagonal)
        return Compiled(np.array(kind), np.array(which), np.array(cos), np.array(sin), start, I, J,
                        np.array(phases))

    def step(self, dt, form="grouped"):
        """The compiled Trotter step of trotter.py."""
        return self.compile(trotter_terms(self.p, dt, form))


def propagate(compiled, source, n_steps, delta=0.0, sinks=None, max_seconds=None, after_step=None):
    """Correlators <w| U^k |v> for k = 0, ..., n_steps and the truncation record.

    source and sinks are real vectors of NucleonBasis.vector. In the record, the numbers of rows are
    the numbers of nonzero amplitudes at the ends of the steps. after_step is called as
    after_step(steps, amplitudes, record).
    """
    start = time.perf_counter()
    record, rec = TruncationRecord(), np.zeros(3)
    y = np.asarray(source, complex).copy()
    x = y.view(float).reshape(-1, 2)
    W = np.atleast_2d(source if sinks is None else sinks)
    out = [W @ y]
    record.peak_rows = np.count_nonzero(y)

    def finish():
        record.final_rows = np.count_nonzero(y)
        record.wall_time = time.perf_counter() - start
        return np.array(out), record

    if delta > 0:       # the kernel tests only the amplitudes that are changed by a rotation
        small = (np.abs(y) < delta) & (y != 0)
        rec += [small.sum(), np.abs(y[small]).sum(), (np.abs(y[small])**2).sum()]
        y[small] = 0
    for k in range(n_steps):
        _step(x, *compiled, delta**2, rec)
        out.append(W @ y)
        record.n_delta, record.abs_delta, record.weight_delta = int(rec[0]), rec[1], rec[2]
        record.peak_rows = max(record.peak_rows, np.count_nonzero(y))
        if after_step is not None:
            after_step(k + 1, y, record)
        if max_seconds is not None and time.perf_counter() - start > max_seconds and k + 1 < n_steps:
            stop = TimeBudgetExceeded(f"{max_seconds} seconds were exceeded in step {k}")
            stop.out, stop.record = finish()
            raise stop
    return finish()
