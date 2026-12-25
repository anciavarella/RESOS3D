"""Majorana propagation of O(t) with rows in arrays and Numba kernels.

The operator and the rotations are those of prop_dict.py, and the two engines agree to rounding at equal
truncation. A monomial is one row of 64-bit words in which bit k is set if the Majorana index k is contained.
The rows are found with an open-addressing hash index. A row that is removed stays in the arrays and in the
index until the next compaction, and it is used again if its monomial is created again.

One scan per factor selects the rows that share an index with the monomials of the factor. The rotations of the
factor visit only these rows and the rows that are created in the factor. A new monomial that a rule removes
is counted in the record and is not stored.

The rules of the truncation are the following.

delta, k_max   cutoff of the coefficient and of the length at the position cut, as in prop_dict.py. The position
               "step" applies them once at the end of a Trotter step.
delta_inner    second cutoff of the coefficient after every rotation, for the positions "factor" and "step".
u_max          cap on the number u of modes that carry one of their two Majorana operators. A new monomial with
               u > u_max is not stored. Only the monomials with u = A contribute to the vacuum correlator of A
               nucleons. Therefore, this rule uses the vacuum, in contrast to the other rules.
u_step         the same cap applied to all rows at the end of a step. The default is u_step = A, which is exact for the
               vacuum correlators (see below). None switches it off, as in prop_dict.py, which has no such rule.

No rule is applied to the readout.

The argument lost of propagate records the part of the removed monomials that contributes to the vacuum
correlators. Every factor maps the vacuum to itself and conserves the number of nucleons. Therefore, a part dO of
the operator that is removed between two factors changes the later correlators only by the amplitudes
<0| dO |pair>, which are nonzero only for the monomials with u = A. The sum of these amplitudes over the removals
of a step is stored for each step (LostAmplitudes). For a removal within a factor this statement is not exact,
since a single rotation does not conserve the number of nucleons. The record does not change the truncation.
"""
import math
import time
from dataclasses import dataclass

import numpy as np
from numba import njit, types
from numba.extending import intrinsic

from .prop_dict import Readout, initial_operator
from .records import PropagationStopped, RowBudgetExceeded, TimeBudgetExceeded, TruncationRecord

CUTS = ("rotation", "factor", "step")
NO_CAP = 1 << 40
NUCLEONS = "A"                  # value of u_step for the number of nucleons of the source
EVEN = 0x5555555555555555       # the first index of every mode within one word
VISIT_BUDGET = 20000000         # row visits after which the kernel returns, so that the time is tested

# Entries of the integer counters of the kernels.
VISITS, ANTI, CREATED, N_DELTA, N_LENGTH, N_UNPAIRED, PEAK, LIVE, STAMP, FSTAMP, PENDING, IN_CALL = range(12)
# Entries of the sums of the kernels.
ABS_DELTA, W_DELTA, ABS_LENGTH, W_LENGTH, ABS_UNPAIRED, W_UNPAIRED = range(6)
# Reasons for the return of the kernel.
DONE, CAPACITY, PAUSE, ROWS = range(4)


@dataclass
class RowRecord(TruncationRecord):
    """Record of TruncationRecord with the rule "unpaired" (the cap on u) and the work of the kernels."""
    n_unpaired: int = 0
    abs_unpaired: float = 0.0
    weight_unpaired: float = 0.0
    row_visits: int = 0         # rows that were tested against a rotation
    n_anti: int = 0             # pairs of a row and a rotation that anticommute
    n_created: int = 0          # new monomials, including those that were removed immediately
    lost: np.ndarray = None     # amplitudes <0| dO |pair> of the monomials removed in each step, if requested


@intrinsic
def _popcount(typingctx, x):
    """Number of set bits of a 64-bit word."""
    sig = types.uint64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])
    return sig, codegen


@njit(inline="always", cache=True)
def _hash(keys, r):
    h = np.uint64(0x12345678ABCDEF)
    for w in range(keys.shape[1]):
        h ^= keys[r, w] + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2))
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xFF51AFD7ED558CCD)
        h ^= h >> np.uint64(33)
    h ^= h >> np.uint64(30)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(27)
    return h


@njit(inline="always", cache=True)
def _lookup(keys, tab, probe):
    """Row with the key of the row probe, or -(slot + 1) for the free slot of the index."""
    mask = tab.shape[0] - 1
    s = np.int64(_hash(keys, probe) & np.uint64(mask))
    while True:
        e = tab[s]
        if e < 0:
            return -(s + 1)
        equal = True
        for w in range(keys.shape[1]):
            if keys[e, w] != keys[probe, w]:
                equal = False
                break
        if equal:
            return np.int64(e)
        s = (s + 1) & mask


@njit(cache=True)
def _build_index(keys, n, tab):
    mask = tab.shape[0] - 1
    tab[:] = -1
    for r in range(n):
        s = np.int64(_hash(keys, r) & np.uint64(mask))
        while tab[s] >= 0:
            s = (s + 1) & mask
        tab[s] = r


@njit(inline="always", cache=True)
def _single_key(keys, row, rkeys):
    """Write the singly occupied part of a monomial to the last row of rkeys. Return u and the length."""
    u = np.int64(0)
    length = np.int64(0)
    probe = rkeys.shape[0] - 1
    for w in range(keys.shape[1]):
        a = keys[row, w]
        single = (a ^ (a >> np.uint64(1))) & np.uint64(EVEN)
        u += np.int64(_popcount(single))
        length += np.int64(_popcount(a))
        rkeys[probe, w] = a & (single | (single << np.uint64(1)))
    return u, length


@njit(cache=True)
def _add_lost(keys, row, x, lkeys, ltab, lpair, lval, lA, lost):
    """Add the vacuum amplitude of the removed monomial in keys[row] with the coefficient x to lost."""
    u, length = _single_key(keys, row, lkeys)
    if u != lA:
        return
    e = _lookup(lkeys, ltab, lkeys.shape[0] - 1)
    if e < 0:
        return
    if lA % 2 == 0 and (length - lA) & 2:
        x = -x
    lost[lpair[e]] += lval[e]*x


@njit(cache=True)
def _truncate_all(keys, coef, alive, n, delta, k_max, u_max, cnt, acc, lkeys, ltab, lpair, lval, lA, lost):
    """Apply the cutoff, then the length cap, then the cap on u to all rows. Return the number of rows."""
    live = 0
    W = keys.shape[1]
    for r in range(n):
        if not alive[r]:
            continue
        m = abs(coef[r])
        rule = -1
        if m < delta:
            rule = 0
        else:
            length = 0
            u = 0
            for w in range(W):
                a = keys[r, w]
                length += np.int64(_popcount(a))
                u += np.int64(_popcount((a ^ (a >> np.uint64(1))) & np.uint64(EVEN)))
            if length > k_max:
                rule = 1
            elif u > u_max:
                rule = 2
        if rule < 0:
            live += 1
        else:
            cnt[N_DELTA + rule] += 1
            acc[2*rule] += m
            acc[2*rule + 1] += m*m
            if lA:
                _add_lost(keys, r, coef[r], lkeys, ltab, lpair, lval, lA, lost)
            alive[r] = False
            coef[r] = 0
    cnt[LIVE] = live
    return live


@njit(cache=True)
def _run(keys, coef, alive, born, cand, incand, n, tab, Q, below, nq, cos, sin, fstart, f0, g0,
         d_rot, k_rot, d_fac, k_fac, u_max, max_rows, budget, cnt, acc, lkeys, ltab, lpair, lval, lA, lost):
    """Apply the rotations of one step from the rotation g0 of the factor f0. Return (n, f, g, reason).

    The kernel returns before a rotation if the arrays cannot hold its new rows (CAPACITY), or if the number of
    row visits of this call exceeds the budget (PAUSE). It returns after a rotation that exceeds the row budget
    (ROWS). In these cases f and g are the position at which the step is continued.
    """
    cap = keys.shape[0]
    W = keys.shape[1]
    probe = cap - 1                     # the last row holds the key of the partner
    n_factors = fstart.shape[0] - 1
    n_rot = fstart[n_factors]
    live = cnt[LIVE]
    stamp = cnt[STAMP]
    fstamp = cnt[FSTAMP]
    d_rot2 = d_rot*d_rot
    cnt[IN_CALL] = 0
    for f in range(f0, n_factors):
        g_first = g0 if f == f0 else fstart[f]
        # rows that share an index with the factor. The scan is repeated if the factor is continued.
        fstamp += 1
        n_cand = 0
        for r in range(n):
            if not alive[r]:
                continue
            for w in range(W):
                if keys[r, w] & Q[n_rot + f, w]:
                    cand[n_cand] = r
                    incand[r] = fstamp
                    n_cand += 1
                    break
        cnt[VISITS] += n
        cnt[IN_CALL] += n
        for g in range(g_first, fstart[f + 1]):
            reason = DONE
            if n + n_cand + 2 > cap:
                reason = CAPACITY
            elif cnt[IN_CALL] > budget and (f > f0 or g > g0):
                reason = PAUSE
            if reason != DONE:
                cnt[LIVE] = live
                cnt[STAMP] = stamp
                cnt[FSTAMP] = fstamp
                return n, f, g, reason
            c, s = cos[g], sin[g]
            low_word = 0
            while Q[g, low_word] == 0:
                low_word += 1
            low_bit = Q[g, low_word] & (~Q[g, low_word] + np.uint64(1))
            e_q = (nq[g]*(nq[g] - 1)//2) % 4
            stamp += 1
            live_before = live
            n_anti = 0
            n_created = 0
            n_scan = n_cand
            for idx in range(n_scan):
                r = cand[idx]
                if not alive[r] or born[r] == stamp:
                    continue
                parity = np.uint64(0)
                for w in range(W):
                    parity ^= _popcount(keys[r, w] & Q[g, w])
                if not (parity & np.uint64(1)):
                    continue
                n_anti += 1
                len_a = np.int64(0)
                len_b = np.int64(0)
                inv = np.uint64(0)
                for w in range(W):
                    a = keys[r, w]
                    b = a ^ Q[g, w]
                    keys[probe, w] = b
                    len_a += np.int64(_popcount(a))
                    len_b += np.int64(_popcount(b))
                    inv ^= _popcount(a & below[g, w])
                # sign of Eq. (rotation), as partner_sign of prop_dict.py
                e = e_q + (len_a*(len_a - 1)//2) % 4 - (len_b*(len_b - 1)//2) % 4
                t = s if (e + 1) % 4 == 0 else -s
                if inv & np.uint64(1):
                    t = -t
                p = _lookup(keys, tab, probe)
                x = coef[r]
                if p >= 0 and alive[p]:
                    # one member of each stored pair contains the lowest index of Q
                    if keys[r, low_word] & low_bit:
                        y = coef[p]
                        coef[r] = c*x - t*y
                        coef[p] = c*y + t*x
                        born[r] = stamp
                        born[p] = stamp
                        if d_rot > 0:
                            for q in (r, p):
                                z = coef[q]
                                m2 = z.real*z.real + z.imag*z.imag
                                if m2 < d_rot2:
                                    cnt[N_DELTA] += 1
                                    acc[ABS_DELTA] += math.sqrt(m2)
                                    acc[W_DELTA] += m2
                                    if lA:
                                        _add_lost(keys, q, z, lkeys, ltab, lpair, lval, lA, lost)
                                    alive[q] = False
                                    coef[q] = 0
                                    live -= 1
                    continue
                n_created += 1
                coef[r] = c*x
                y = t*x
                m2 = y.real*y.real + y.imag*y.imag
                u = np.int64(0)
                stored = False
                if m2 >= d_rot2 and u_max < NO_CAP:
                    for w in range(W):
                        b = keys[probe, w]
                        u += np.int64(_popcount((b ^ (b >> np.uint64(1))) & np.uint64(EVEN)))
                if m2 < d_rot2:
                    cnt[N_DELTA] += 1
                    acc[ABS_DELTA] += math.sqrt(m2)
                    acc[W_DELTA] += m2
                elif len_b > k_rot:
                    cnt[N_LENGTH] += 1
                    acc[ABS_LENGTH] += math.sqrt(m2)
                    acc[W_LENGTH] += m2
                elif u > u_max:
                    cnt[N_UNPAIRED] += 1
                    acc[ABS_UNPAIRED] += math.sqrt(m2)
                    acc[W_UNPAIRED] += m2
                else:
                    stored = True
                    if p >= 0:          # the removed row with this key is used again
                        row = p
                    else:
                        row = n
                        n += 1
                        for w in range(W):
                            keys[row, w] = keys[probe, w]
                        tab[-(p + 1)] = row
                    coef[row] = y
                    alive[row] = True
                    born[row] = stamp
                    live += 1
                    if incand[row] != fstamp:
                        cand[n_cand] = row
                        incand[row] = fstamp
                        n_cand += 1
                if lA and not stored:
                    _add_lost(keys, probe, y, lkeys, ltab, lpair, lval, lA, lost)
                if d_rot > 0:
                    z = coef[r]
                    m2 = z.real*z.real + z.imag*z.imag
                    if m2 < d_rot2:
                        cnt[N_DELTA] += 1
                        acc[ABS_DELTA] += math.sqrt(m2)
                        acc[W_DELTA] += m2
                        if lA:
                            _add_lost(keys, r, z, lkeys, ltab, lpair, lval, lA, lost)
                        alive[r] = False
                        coef[r] = 0
                        live -= 1
            cnt[VISITS] += n_scan
            cnt[IN_CALL] += n_scan
            cnt[ANTI] += n_anti
            cnt[CREATED] += n_created
            if live_before + n_created > cnt[PEAK]:
                cnt[PEAK] = live_before + n_created
            if cnt[PENDING] and n_anti:
                # the rows that no rotation has changed are tested once, as in prop_dict.py
                live = _truncate_all(keys, coef, alive, n, d_rot, k_rot, NO_CAP, cnt, acc,
                                     lkeys, ltab, lpair, lval, lA, lost)
                cnt[PENDING] = 0
            if live_before + n_created > max_rows:
                cnt[LIVE] = live
                cnt[STAMP] = stamp
                cnt[FSTAMP] = fstamp
                if g + 1 < fstart[f + 1]:
                    return n, f, g + 1, ROWS
                return n, f + 1, fstart[f + 1], ROWS
        if d_fac > 0 or k_fac < NO_CAP:
            live = _truncate_all(keys, coef, alive, n, d_fac, k_fac, NO_CAP, cnt, acc,
                                 lkeys, ltab, lpair, lval, lA, lost)
    cnt[LIVE] = live
    cnt[STAMP] = stamp
    cnt[FSTAMP] = fstamp
    return n, n_factors, n_rot, DONE


@njit(cache=True)
def _read(keys, coef, alive, n, n_nucleons, rkeys, rtab, rvals, out):
    """Readout of Eq. (readout) for all sinks. The last row of rkeys holds the key that is looked up."""
    probe = rkeys.shape[0] - 1
    out[:] = 0
    for r in range(n):
        if not alive[r]:
            continue
        u, length = _single_key(keys, r, rkeys)
        if u != n_nucleons:
            continue
        e = _lookup(rkeys, rtab, probe)
        if e < 0:
            continue
        # each doubly occupied mode gives the factor -1 for an even number of nucleons
        x = coef[r]
        if n_nucleons % 2 == 0 and (length - n_nucleons) & 2:
            x = -x
        for j in range(out.shape[0]):
            out[j] += rvals[e, j]*x


def _words(mask, W):
    return [(mask >> 64*w) & 0xFFFFFFFFFFFFFFFF for w in range(W)]


def _table_size(capacity):
    return 1 << max(4, math.ceil(math.log2(2*capacity)))


class Rotations:
    """The generators of prop_dict.compile_step as arrays, with the indices of each factor in the last rows of Q."""

    def __init__(self, factors, n_modes):
        self.W = W = (2*n_modes + 63)//64
        n_rot = sum(len(f) for f in factors)
        self.Q = np.zeros((n_rot + len(factors), W), np.uint64)
        self.below = np.zeros((n_rot, W), np.uint64)
        self.nq = np.zeros(n_rot, np.int64)
        self.cos, self.sin = np.zeros(n_rot), np.zeros(n_rot)
        self.fstart = np.zeros(len(factors) + 1, np.int64)
        k = 0
        for i, f in enumerate(factors):
            self.fstart[i] = k
            support = 0
            for g in f:
                self.Q[k] = _words(g.mask, W)
                self.below[k] = _words(g.below, W)
                self.nq[k] = g.mask.bit_count()
                self.cos[k], self.sin[k] = g.cos, g.sin
                support |= g.mask
                k += 1
            self.Q[n_rot + i] = _words(support, W)
        self.fstart[-1] = k


class SinkTable:
    """Values <0| Gamma_A O'^dag |0> of Readout for the monomials A without a doubly occupied mode."""

    def __init__(self, sinks, n_modes, W):
        sizes = {len(modes) for s in sinks for modes in s}
        if len(sizes) != 1:
            raise ValueError("all sinks have to contain the same number of nucleons")
        self.n_nucleons = sizes.pop()
        values = {}
        for j, sink in enumerate(sinks):
            read = Readout(sink, n_modes)
            for modes in sink:
                for bits in range(1 << self.n_nucleons):
                    A = sum(1 << (2*m + (bits >> i & 1)) for i, m in enumerate(modes))
                    v = read._value(A)
                    if v:
                        values.setdefault(A, np.zeros(len(sinks), complex))[j] = v
        self.keys = np.zeros((len(values) + 1, W), np.uint64)
        self.values = np.zeros((len(values) + 1, len(sinks)), complex)
        for e, (A, v) in enumerate(values.items()):
            self.keys[e], self.values[e] = _words(A, W), v
        self.tab = np.full(_table_size(len(values) + 1), -1, np.int32)
        _build_index(self.keys, len(values), self.tab)


class LostAmplitudes:
    """The amplitudes <0| dO |pair> of the removed monomials for a list of states c^dag_{m_1} c^dag_{m_2} ... |0>.

    Each singly occupied part of a monomial contributes to one state, so that one index and one value are stored.
    """

    def __init__(self, states, n_modes, W):
        self.states = [tuple(s) for s in states]
        if not self.states:         # without a record the kernels receive tables that are not used
            self.keys, self.tab = np.zeros((1, W), np.uint64), np.full(16, -1, np.int32)
            self.pair, self.value, self.A = np.zeros(1, np.int64), np.zeros(1, complex), 0
        else:
            t = SinkTable([{s: 1.0} for s in self.states], n_modes, W)
            self.keys, self.tab, self.A = t.keys, t.tab, t.n_nucleons
            self.pair = np.abs(t.values).argmax(axis=1)
            self.value = t.values[np.arange(len(t.values)), self.pair]
        self.sum = np.zeros(max(1, len(self.states)), complex)

    @property
    def arrays(self):
        return self.keys, self.tab, self.pair, self.value, self.A, self.sum


class Rows:
    """The stored monomials and their coefficients."""

    def __init__(self, op, W, capacity=1024):
        self.W, self.n = W, len(op)
        self._allocate(max(capacity, 4*self.n + 16))
        for r, (A, x) in enumerate(op.items()):
            self.keys[r], self.coef[r] = _words(A, W), x
        self.alive[:self.n] = True
        _build_index(self.keys, self.n, self.tab)
        self.cnt = np.zeros(12, np.int64)
        self.acc = np.zeros(6)
        self.cnt[PEAK] = self.cnt[LIVE] = self.n

    def _allocate(self, capacity):
        self.keys = np.zeros((capacity, self.W), np.uint64)
        self.coef = np.zeros(capacity, np.complex128)
        self.alive = np.zeros(capacity, np.bool_)
        self.born = np.zeros(capacity, np.int64)
        self.cand = np.zeros(capacity, np.int64)
        self.incand = np.zeros(capacity, np.int64)
        self.tab = np.full(_table_size(capacity), -1, np.int32)

    @property
    def rows(self):
        """Number of stored monomials."""
        return int(self.cnt[LIVE])

    def compact(self, capacity=None):
        """Remove the rows that are not in use, and change the capacity if one is given."""
        keep = self.alive[:self.n]
        keys, coef = self.keys[:self.n][keep], self.coef[:self.n][keep]
        self.n = len(coef)
        self._allocate(capacity or self.keys.shape[0])
        self.keys[:self.n], self.coef[:self.n], self.alive[:self.n] = keys, coef, True
        _build_index(self.keys, self.n, self.tab)

    def reserve(self):
        """Compact the rows, and double the capacity if they fill more than a quarter of it."""
        capacity = self.keys.shape[0]
        self.compact(capacity if 4*self.rows + 16 < capacity else 2*capacity)

    def lengths(self):
        """Majorana length of every stored monomial."""
        return np.bitwise_count(self.keys[:self.n][self.alive[:self.n]]).sum(axis=1)

    def to_dict(self):
        """The operator in the form of prop_dict.py."""
        out = {}
        for r in np.flatnonzero(self.alive[:self.n]):
            A = 0
            for w in range(self.W):
                A |= int(self.keys[r, w]) << 64*w
            out[A] = complex(self.coef[r])
        return out


def propagate(factors, source, n_modes, n_steps, delta=0.0, k_max=None, max_rows=None, max_seconds=None,
              cut="factor", sinks=None, after_step=None, delta_inner=0.0, u_max=None, u_step=NUCLEONS, lost=None):
    """Correlators <0| O(t) O'^dag |0> for t = 0, dt, ..., n_steps dt, and the truncation record.

    The arguments and the result are those of prop_dict.propagate, with the following differences.

    cut          "step" is a third position, which applies delta and k_max at the end of every step
    delta_inner  cutoff after every rotation for the positions "factor" and "step". It is at most delta
    u_max        a new monomial with more than u_max modes with one Majorana operator is not stored
    u_step       the monomials with more than u_step such modes are removed at the end of every step. The default is
                 the number of nucleons, which does not change the correlators if no other rule is used. None
                 switches the cap off, which is required for a comparison with prop_dict.propagate
    lost         list of the states (m_1, m_2, ...) for which the vacuum amplitudes of the removed monomials are
                 recorded. record.lost has one row per step and one column per state
    after_step   function after_step(steps, rows, record), where rows is the object Rows
    max_seconds  the time is tested after about 2e7 row visits and not only after a factor

    No function is called after a rotation. The record is a RowRecord.
    """
    if cut not in CUTS:
        raise ValueError(f"cut has to be one of {CUTS}")
    if delta_inner and (cut == "rotation" or delta_inner > delta):
        raise ValueError("delta_inner is used with the cuts 'factor' and 'step' and is at most delta")
    start = time.perf_counter()
    k_cap = NO_CAP if k_max is None else k_max
    d_rot, k_rot = (delta, k_cap) if cut == "rotation" else (delta_inner, NO_CAP)
    d_fac, k_fac = (delta, k_cap) if cut == "factor" else (0.0, NO_CAP)
    u_cap = NO_CAP if u_max is None else u_max
    rot = Rotations(factors, n_modes)
    op = Rows(initial_operator(source), rot.W)
    table = SinkTable(sinks or [source], n_modes, rot.W)
    if u_step == NUCLEONS:
        u_step = table.n_nucleons
    record = RowRecord()
    gone = LostAmplitudes(lost or [], n_modes, rot.W)
    lost_steps = []
    op.cnt[PENDING] = cut == "rotation" and (delta > 0 or k_max is not None)
    out = []

    def read():
        values = np.zeros(table.values.shape[1], complex)
        _read(op.keys, op.coef, op.alive, op.n, table.n_nucleons, table.keys, table.tab, table.values, values)
        out.append(values)

    def update():
        c, a = op.cnt, op.acc
        record.peak_rows, record.final_rows = int(c[PEAK]), int(c[LIVE])
        record.n_delta, record.n_length, record.n_unpaired = int(c[N_DELTA]), int(c[N_LENGTH]), int(c[N_UNPAIRED])
        record.abs_delta, record.weight_delta = a[ABS_DELTA], a[W_DELTA]
        record.abs_length, record.weight_length = a[ABS_LENGTH], a[W_LENGTH]
        record.abs_unpaired, record.weight_unpaired = a[ABS_UNPAIRED], a[W_UNPAIRED]
        record.row_visits, record.n_anti, record.n_created = int(c[VISITS]), int(c[ANTI]), int(c[CREATED])
        record.wall_time = time.perf_counter() - start
        if lost:
            record.lost = np.array(lost_steps).reshape(-1, len(lost))

    def one_step(k):
        f = g = 0
        gone.sum[:] = 0
        while True:
            op.n, f, g, reason = _run(
                op.keys, op.coef, op.alive, op.born, op.cand, op.incand, op.n, op.tab, rot.Q, rot.below, rot.nq,
                rot.cos, rot.sin, rot.fstart, f, g, d_rot, k_rot, d_fac, k_fac, u_cap,
                NO_CAP if max_rows is None else max_rows, max(VISIT_BUDGET, 8*op.n), op.cnt, op.acc,
                *gone.arrays)
            if reason == ROWS:
                raise RowBudgetExceeded(int(op.cnt[PEAK]), max_rows, k)
            if max_seconds is not None and time.perf_counter() - start > max_seconds:
                raise TimeBudgetExceeded(f"{max_seconds} seconds were exceeded in step {k}")
            if reason == DONE:
                break
            if reason == CAPACITY:
                op.reserve()
        if cut == "step" or u_step is not None:
            _truncate_all(op.keys, op.coef, op.alive, op.n, delta if cut == "step" else 0.0,
                          k_cap if cut == "step" else NO_CAP, NO_CAP if u_step is None else u_step, op.cnt, op.acc,
                          *gone.arrays)
        if op.n > 2*op.rows + 1024:
            op.compact()

    read()
    for k in range(n_steps):
        try:
            one_step(k)
        except PropagationStopped as stop:
            update()
            stop.out, stop.record = np.array(out), record
            raise
        lost_steps.append(gone.sum.copy())
        read()
        if after_step is not None:
            update()
            after_step(k + 1, op, record)
    update()
    return np.array(out), record
