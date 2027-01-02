"""Majorana propagation in which removed monomials are replaced by shorter ones with a mean field.

A mode k that carries both of its Majorana operators contributes Z_k = 1 - 2 n_k, and
Gamma_A = (-1)^(|A| - 1) Z_k Gamma_B, where B is A without the two indices of k. In prop_rows.py a monomial that a
rule of the truncation selects is deleted. Here it is replaced by monomials without Z_k. The rules are the cutoff
delta and the length cap k_max, and both are applied after every rotation to the monomials that it has changed.

replace    None       deletion, as in prop_rows.py
           "mean"     every Z_k is replaced by z = 1 - 2 field. The vacuum is field = 0, and field = 1/2 is the deletion of
                      every monomial that contains a Z_k
           "first"    prod_k Z_k is replaced by z^p + z^(p-1) sum_k (Z_k - z) for p > 1 modes, and by "mean" for p = 1
                      or if the terms with one Z_k are longer than k_max
           "rotated"  "mean" for the vacuum with the correction for the rest of the factor (see below) to first order
                      in the sines of the angles
           "merge"    "mean" for the vacuum, and gamma_{2j+1} is replaced by -i gamma_{2j} on every mode with one operator
local      None       no other replacement
           "paired"   after every rotation the Z_k are removed from the monomials that it has changed wherever this is
                      exact, independent of delta and k_max
           "all"      the same, and gamma_{2j+1} is replaced by -i gamma_{2j} wherever this is exact

Let V be the product of the rotations exp(-i theta_j Gamma_j) of the current factor that are not yet applied. The
vacuum correlators depend on an operator O within the factor only by <0| V^dag O. The following statements hold.

- If V contains no monomial with one operator of the mode k, then <0| V^dag Z_k = <0| V^dag and
  <0| V^dag gamma_{2k+1} = -i <0| V^dag gamma_{2k}. Therefore, both replacements are exact for this mode. At the end of a
  factor this is the case for all modes.
- The rotations of a factor commute. For a product S of operators Z_k it follows that
  <0| V^dag S = <0| V^dag prod_j exp(-2 i theta_j Gamma_j), where j runs over the monomials of V that anticommute with S.
  If all monomials of V with unpaired operators have them on the same modes, S is removed exactly for an even
  number of these modes. The rule "rotated" uses the product for an odd number of them.
- Every factor conserves the number of nucleons. Therefore, a monomial with more than A unpaired modes that V does not
  change does not contribute. It is removed by local, and by u_factor at the end of a factor.

The new monomials are added after the rotation is complete. A monomial that is created by a replacement is stored also
if its coefficient is below delta, so that the contributions of one factor are added before the cutoff is applied. It is
tested when a later rotation changes it, and at the end of the factor.

propagate_dict is the reference with dictionaries, and propagate is the engine with Numba kernels.
"""
import math
import time
from dataclasses import dataclass

import numpy as np
from numba import njit

from .prop_dict import Readout, initial_operator, rotate
from .prop_rows import (EVEN, NO_CAP, NUCLEONS, LostAmplitudes, Rotations, RowRecord, Rows, SinkTable, _add_lost, _hash,
                        _popcount, _read, _table_size, _words)
from .records import PropagationStopped, RowBudgetExceeded, TimeBudgetExceeded

REPLACE = (None, "mean", "first", "rotated", "merge")
LOCAL = (None, "paired", "all")
VISIT_BUDGET = 20000000         # row visits after which the kernel returns at the end of a factor

# Entries of the integer counters and of the sums of the kernel.
VISITS, N_DELTA, N_LENGTH, N_UNPAIRED, N_REPLACED, N_MOVED, PEAK, LIVE, STAMP, FSTAMP, STARTED = range(11)
ABS_DELTA, W_DELTA, ABS_LENGTH, W_LENGTH, ABS_UNPAIRED, W_UNPAIRED, ABS_REPLACED, W_REPLACED = range(8)
# Results of _settle.
KEEP, REMOVED, REPLACED, MOVED, DELETE = range(5)


@dataclass
class MeanFieldRecord(RowRecord):
    """Record of RowRecord with the number and size of the monomials that were replaced."""
    n_replaced: int = 0
    abs_replaced: float = 0.0
    weight_replaced: float = 0.0
    n_moved: int = 0            # monomials that were changed by an exact replacement


def check_rules(replace, field, local):
    if replace not in REPLACE:
        raise ValueError(f"replace has to be one of {REPLACE}")
    if local not in LOCAL:
        raise ValueError(f"local has to be one of {LOCAL}")
    if field and replace not in ("mean", "first"):
        raise ValueError("field is used only with the replacements 'mean' and 'first'")


# Reference with dictionaries

def _even(n_modes):
    return sum(1 << 2*j for j in range(n_modes))


def pairs_and_singles(A, even):
    """Masks with both indices of the modes with two operators, and of the modes with one operator."""
    b, s = A & (A >> 1) & even, (A ^ (A >> 1)) & even
    return b | b << 1, s | s << 1


def remaining_modes(factor, even):
    """For every rotation of a factor the modes on which a later rotation has one operator, and whether they are uniform.

    The second value is True if all monomials of the factor with unpaired operators have them on the same modes.
    """
    singles = [pairs_and_singles(g.mask, even)[1] for g in factor]
    keep, acc = [0]*len(factor), 0
    for i in range(len(factor) - 1, -1, -1):
        keep[i] = acc
        acc |= singles[i]
    return keep, len({s for s in singles if s}) <= 1


def product(g, A):
    """Phase and mask of Gamma_Q Gamma_A for the generator g of Gamma_Q."""
    B = A ^ g.mask
    e = sum(s*(n*(n - 1)//2) for s, n in ((1, g.mask.bit_count()), (1, A.bit_count()), (-1, B.bit_count())))
    return 1j**(e % 4)*(-1)**((A & g.below).bit_count()), B


def strip(A, x, rem, z=1.0):
    """The monomial A and its coefficient after every Z_k on the modes of rem is replaced by z."""
    p = rem.bit_count()//2
    return A ^ rem, x*((-z)**p if A.bit_count() % 2 == 0 else z**p)


def merge_singles(A, x, modes, even):
    """Replace gamma_{2j+1} by -i gamma_{2j} on the modes with one operator that are contained in modes."""
    odd = pairs_and_singles(A, even)[1] & modes & A & (even << 1)
    return A ^ odd ^ (odd >> 1), x*(-1j)**odd.bit_count()


def replacement(A, x, rest, replace, z, k_max, even):
    """Terms that replace x Gamma_A if a rule selects it. The list is empty if it is deleted."""
    rem, single = pairs_and_singles(A, even)
    p = rem.bit_count()//2
    if replace is None or single.bit_count()//2 > k_max:
        return []
    if replace == "merge":
        B, y = merge_singles(*strip(A, x, rem), -1, even)
        terms = [(B, y)] if B != A else []
    elif p == 0:
        return []
    elif replace == "first" and p > 1 and single.bit_count()//2 + 2 <= k_max:
        B, y = strip(A, x, rem, z)
        terms = [(B, (1 - p)*y)]
        for k in range(even.bit_length()//2 + 1):
            pair = 3 << 2*k
            if rem & pair:
                terms.append(strip(A, x, rem ^ pair, z))
    elif replace == "rotated":
        B, y = strip(A, x, rem)
        anti = [g for g in rest if (g.mask & rem).bit_count() % 2]
        c = math.prod(g.cos for g in anti)
        terms = [(B, c*y)]
        for g in anti:
            phase, C = product(g, B)
            terms.append(strip(C, -1j*phase*y*g.sin*c/g.cos, pairs_and_singles(C, even)[0]))
    else:
        terms = [strip(A, x, rem, z)]
    return [(B, y) for B, y in terms if y != 0 and B.bit_count() <= k_max]


def settle(A, x, keep, uniform, rest, n_nucleons, delta, k_max, replace, z, local, u_factor, even):
    """Apply the rules to one monomial. Return the action and the terms that replace it."""
    B, y = A, x
    if local:
        rem = pairs_and_singles(A, even)[0]
        out, inside = rem & ~keep, rem & keep
        if uniform:
            low = inside & -inside
            out |= inside ^ (low | low << 1) if inside.bit_count() % 4 else inside
        B, y = strip(A, x, out)
        if local == "all":
            B, y = merge_singles(B, y, ~keep, even)
    if (local or (u_factor and not keep and not rest)) and (
            pairs_and_singles(A, even)[1] & ~keep).bit_count()//2 > n_nucleons:
        return REMOVED, []
    small = abs(x) < delta
    if B.bit_count() > k_max or (small and B == A):
        terms = replacement(B, y, rest, replace, z, k_max, even)
        return (REPLACED, terms) if terms else (DELETE, [])
    return (MOVED, [(B, y)]) if B != A else (KEEP, [])


def propagate_dict(factors, source, n_modes, n_steps, delta=0.0, k_max=None, replace=None, field=0.0, local=None,
                   u_factor=False, u_max=None, u_step=NUCLEONS, after_step=None):
    """The correlator of propagate with dictionaries. It is the reference for the kernel at small sizes."""
    check_rules(replace, field, local)
    even, z = _even(n_modes), 1 - 2*field
    k_cap, u_cap = NO_CAP if k_max is None else k_max, NO_CAP if u_max is None else u_max
    op, read = initial_operator(source), Readout(source, n_modes)
    u_step = read.A if u_step == NUCLEONS else u_step
    info = [remaining_modes(f, even) for f in factors]
    out, started = [read(op)], False

    def unpaired(A):
        return pairs_and_singles(A, even)[1].bit_count()//2

    def apply(rows, keep, uniform, rest, final):
        """Settle the listed monomials, and add the replacements after all of them. Return the new monomials."""
        late = {}
        for A in rows:
            action, terms = settle(A, op[A], keep, uniform, rest, read.A, delta, k_cap, replace, z, local, u_factor, even)
            if action == KEEP or (action == DELETE and not final):
                continue
            del op[A]
            for B, y in terms:
                late[B] = late.get(B, 0) + y
        for B, y in late.items():
            op[B] = op.get(B, 0) + y
        return late

    for step in range(n_steps):
        for factor, (keep, uniform) in zip(factors, info):
            support = 0
            for g in factor:
                support |= g.mask
            touched = {A for A in op if A & support or not started}
            started = True
            for i, g in enumerate(factor):
                changed = [A for A in op if (A & g.mask).bit_count() & 1]
                old = set(op)
                rotate(op, g)
                changed = set(changed) | {A ^ g.mask for A in changed}
                for A in [A for A in changed if A not in old and unpaired(A) > u_cap]:
                    del op[A]
                    changed.remove(A)
                touched |= changed
                touched |= set(apply(changed, keep[i], uniform, factor[i + 1:], True))
            rows = [A for A in touched if A in op]
            while rows:
                rows = list(apply(rows, 0, True, [], False))
                touched.update(rows)
            apply([A for A in touched if A in op], 0, True, [], True)
        if u_step is not None:
            for A in [A for A in op if unpaired(A) > u_step]:
                del op[A]
        out.append(read(op))
        if after_step is not None:
            after_step(step + 1, op, None)
    return np.array(out)[:, None]


# Engine with Numba kernels

@njit(inline="always", cache=True)
def _find(keys, tab, work, i):
    """Row with the key work[i], or -(slot + 1) for the free slot of the index."""
    mask = tab.shape[0] - 1
    s = np.int64(_hash(work, i) & np.uint64(mask))
    while True:
        e = tab[s]
        if e < 0:
            return -(s + 1)
        equal = True
        for w in range(keys.shape[1]):
            if keys[e, w] != work[i, w]:
                equal = False
                break
        if equal:
            return np.int64(e)
        s = (s + 1) & mask


@njit(inline="always", cache=True)
def _length(work, i):
    n = np.int64(0)
    for w in range(work.shape[1]):
        n += np.int64(_popcount(work[i, w]))
    return n


@njit(inline="always", cache=True)
def _pair_mask(a):
    b = a & (a >> np.uint64(1)) & np.uint64(EVEN)
    return b | (b << np.uint64(1))


@njit(inline="always", cache=True)
def _power_i(e):
    e = e % 4
    return 1 + 0j if e == 0 else 1j if e == 1 else -1 + 0j if e == 2 else -1j


@njit(cache=True)
def _strip_all(work, i, x):
    """Replace every Z_k of work[i] by 1 and return the coefficient."""
    p = np.int64(0)
    even_length = _length(work, i) % 2 == 0
    for w in range(work.shape[1]):
        rem = _pair_mask(work[i, w])
        p += np.int64(_popcount(rem))//2
        work[i, w] ^= rem
    return -x if even_length and p % 2 else x


@njit(cache=True)
def _settle(work, x, ocoef, g, g_end, keep, uniform, final_keep, Q, below, nq, cos, sin, A, delta, k_max, rule, z, local,
            u_factor):
    """The function settle for the key work[0]. The new keys are written to work[1:] and their coefficients to ocoef.

    g is the rotation that was applied last, and g_end is the end of its factor. final_keep is True at the end of the
    factor, where no mode is kept. Return the action and the number of new monomials.
    """
    W = work.shape[1]
    changed = False
    length = _length(work, 0)
    sign_even = length % 2 == 0
    u_out = np.int64(0)
    p = np.int64(0)
    if local:
        inside = np.int64(0)
        if uniform and not final_keep:
            for w in range(W):
                inside += np.int64(_popcount(_pair_mask(work[0, w]) & keep[g, w]))//2
        leave = inside % 2 == 1
        shift = np.int64(0)
        for w in range(W):
            a = work[0, w]
            kw = np.uint64(0) if final_keep else keep[g, w]
            single = (a ^ (a >> np.uint64(1))) & np.uint64(EVEN)
            u_out += np.int64(_popcount(single & ~kw))
            rem = _pair_mask(a)
            out = rem & ~kw
            ins = rem & kw
            if uniform and ins:
                if leave:
                    low = ins & (~ins + np.uint64(1))
                    ins ^= low | (low << np.uint64(1))
                    leave = False
                out |= ins
            p += np.int64(_popcount(out))//2
            b = a ^ out
            if local == 2:
                odd = b & ((single << np.uint64(1)) & ~kw)
                shift += np.int64(_popcount(odd))
                b ^= odd ^ (odd >> np.uint64(1))
            if b != a:
                changed = True
            work[1, w] = b
        if u_out > A:
            return REMOVED, 0
        if changed:
            y = -x if sign_even and p % 2 else x
            if shift:
                y *= _power_i(-shift)
            if length - 2*p <= k_max:
                ocoef[1] = y
                return MOVED, 1
            for w in range(W):
                work[0, w] = work[1, w]
            x = y
            length -= 2*p
    elif u_factor and final_keep:
        for w in range(W):
            a = work[0, w]
            u_out += np.int64(_popcount((a ^ (a >> np.uint64(1))) & np.uint64(EVEN)))
        if u_out > A:
            return REMOVED, 0
    if length <= k_max and x.real*x.real + x.imag*x.imag >= delta*delta:
        return KEEP, 0
    # the monomial work[0] is selected by a rule
    if rule == 0:
        return DELETE, 0
    p = np.int64(0)
    for w in range(W):
        rem = _pair_mask(work[0, w])
        p += np.int64(_popcount(rem))//2
        work[1, w] = work[0, w] ^ rem
    base = z**p
    if sign_even and p % 2:
        base = -base
    if rule == 4:
        shift = np.int64(0)
        for w in range(W):
            odd = work[1, w] & (np.uint64(EVEN) << np.uint64(1))
            shift += np.int64(_popcount(odd))
            work[1, w] ^= odd ^ (odd >> np.uint64(1))
        if (p == 0 and shift == 0) or length - 2*p > k_max:
            return DELETE, 0
        ocoef[1] = x*base*_power_i(-shift)
        return REPLACED, 1
    if p == 0 or length - 2*p > k_max or z == 0:
        return DELETE, 0
    if rule == 2 and p > 1 and length - 2*p + 2 <= k_max:
        ocoef[1] = (1 - p)*x*base
        single = z**(p - 1)
        if sign_even and (p - 1) % 2:
            single = -single
        n = 1
        for w in range(W):
            rem = _pair_mask(work[0, w])
            while rem:
                low = rem & (~rem + np.uint64(1))
                pair = low | (low << np.uint64(1))
                rem ^= pair
                n += 1
                for v in range(W):
                    work[n, v] = work[1, v]
                work[n, w] |= pair
                ocoef[n] = x*single
        return REPLACED, n
    if rule == 3 and not final_keep:
        c = 1.0
        n = 1
        len_b = length - 2*p
        for j in range(g + 1, g_end):
            parity = np.uint64(0)
            for w in range(W):
                parity ^= _popcount(_pair_mask(work[0, w]) & Q[j, w])
            if not (parity & np.uint64(1)):
                continue
            c *= cos[j]
            n += 1
            inv = np.uint64(0)
            for w in range(W):
                inv ^= _popcount(work[1, w] & below[j, w])
                work[n, w] = work[1, w] ^ Q[j, w]
            len_c = _length(work, n)
            y = x*base*_power_i(nq[j]*(nq[j] - 1)//2 + len_b*(len_b - 1)//2 - len_c*(len_c - 1)//2 - 1)*sin[j]/cos[j]
            if inv & np.uint64(1):
                y = -y
            ocoef[n] = _strip_all(work, n, y)
            if _length(work, n) > k_max:
                n -= 1
        for i in range(2, n + 1):
            ocoef[i] *= c
        ocoef[1] = x*base*c
        return REPLACED, n
    ocoef[1] = x*base
    return REPLACED, 1


@njit(cache=True)
def _enlarge(keys, coef, alive, born, cand, incand, late, pend, tl, n, cap):
    """Copies of the arrays with the capacity cap, and the index for them."""
    W = keys.shape[1]
    keys2 = np.zeros((cap, W), np.uint64)
    keys2[:n] = keys[:n]
    coef2, late2 = np.zeros(cap, np.complex128), np.zeros(cap, np.complex128)
    coef2[:n], late2[:n] = coef[:n], late[:n]
    alive2, pend2 = np.zeros(cap, np.bool_), np.zeros(cap, np.bool_)
    alive2[:n], pend2[:n] = alive[:n], pend[:n]
    born2, incand2 = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
    born2[:n], incand2[:n] = born[:n], incand[:n]
    cand2, tl2 = np.zeros(cap, np.int64), np.zeros(cap, np.int64)
    cand2[:n], tl2[:n] = cand[:n], tl[:n]
    size = 16
    while size < 2*cap:
        size *= 2
    tab = np.full(size, -1, np.int32)
    for r in range(n):
        s = np.int64(_hash(keys2, r) & np.uint64(size - 1))
        while tab[s] >= 0:
            s = (s + 1) & (size - 1)
        tab[s] = r
    return keys2, coef2, alive2, born2, cand2, incand2, late2, pend2, tl2, tab


@njit(cache=True)
def _run(keys, coef, alive, born, cand, incand, late, pend, tl, tab, n, work, ocoef, Q, below, nq, cos, sin, fstart, keep,
         uniform, f0, A, delta, k_max, u_max, rule, z, local, u_factor, max_rows, budget, cnt, acc,
         lkeys, ltab, lpair, lval, lA, lost):
    """Apply the factors of one step from the factor f0. Return the arrays, n, the next factor, and the row test.

    The kernel returns at the end of a factor if the number of row visits exceeds the budget. It returns with True if
    the number of rows exceeds max_rows. The arrays are enlarged and compacted in the kernel.
    """
    W = keys.shape[1]
    n_factors = fstart.shape[0] - 1
    n_rot = fstart[n_factors]
    live = cnt[LIVE]
    visits = 0
    stop = False
    f = f0
    while f < n_factors and visits <= budget and not stop:
        cnt[FSTAMP] += 1
        fstamp = cnt[FSTAMP]
        n_cand = 0
        for r in range(n):
            if not alive[r]:
                continue
            hit = cnt[STARTED] == 0
            for w in range(W):
                if keys[r, w] & Q[n_rot + f, w]:
                    hit = True
            if hit:
                cand[n_cand] = r
                incand[r] = fstamp
                n_cand += 1
        cnt[STARTED] = 1
        visits += n
        g_end = fstart[f + 1]
        g = fstart[f]
        phase = 0           # 0 for a rotation, 1 for the replacements at the end of the factor, 2 for the last test
        while phase < 3 and not stop:
            if phase == 0 and g == g_end:
                phase = 1
            cnt[STAMP] += 1
            stamp = cnt[STAMP]
            n_tl = 0
            n_scan = n_cand
            if phase == 0:
                c, s = cos[g], sin[g]
                low_word = 0
                while Q[g, low_word] == 0:
                    low_word += 1
                low_bit = Q[g, low_word] & (~Q[g, low_word] + np.uint64(1))
                e_q = nq[g]*(nq[g] - 1)//2
            for idx in range(n_scan):
                r = cand[idx]
                if not alive[r] or born[r] == stamp:
                    continue
                second = np.int64(-1)
                new = False
                y = 0j
                if phase == 0:
                    parity = np.uint64(0)
                    for w in range(W):
                        parity ^= _popcount(keys[r, w] & Q[g, w])
                    if not (parity & np.uint64(1)):
                        continue
                    inv = np.uint64(0)
                    len_a = np.int64(0)
                    for w in range(W):
                        a = keys[r, w]
                        len_a += np.int64(_popcount(a))
                        inv ^= _popcount(a & below[g, w])
                        work[0, w] = a ^ Q[g, w]
                    len_b = _length(work, 0)
                    t = s if (e_q + len_a*(len_a - 1)//2 - len_b*(len_b - 1)//2 + 1) % 4 == 0 else -s
                    if inv & np.uint64(1):
                        t = -t
                    q = _find(keys, tab, work, 0)
                    x = coef[r]
                    if q >= 0 and alive[q]:
                        if not (keys[r, low_word] & low_bit):
                            continue
                        y = coef[q]
                        coef[r] = c*x - t*y
                        coef[q] = c*y + t*x
                        born[r] = stamp
                        born[q] = stamp
                        second = q
                    else:
                        coef[r] = c*x
                        y = t*x
                        new = True
                        born[r] = stamp
                # the row r, and then its partner, which is a row or a new monomial with the coefficient y
                for part in range(2):
                    if part == 1 and second < 0 and not new:
                        break
                    fresh = part == 1 and new
                    row = r if part == 0 else second
                    if fresh:
                        u = np.int64(0)
                        for w in range(W):
                            a = keys[r, w] ^ Q[g, w]
                            work[0, w] = a
                            u += np.int64(_popcount((a ^ (a >> np.uint64(1))) & np.uint64(EVEN)))
                        x = y
                        if u > u_max:
                            m = abs(x)
                            cnt[N_UNPAIRED] += 1
                            acc[ABS_UNPAIRED] += m
                            acc[W_UNPAIRED] += m*m
                            if lA:
                                _add_lost(work, 0, x, lkeys, ltab, lpair, lval, lA, lost)
                            break
                    else:
                        for w in range(W):
                            work[0, w] = keys[row, w]
                        x = coef[row]
                    act, m_new = _settle(work, x, ocoef, g, g_end, keep, phase > 0 or uniform[f], phase > 0, Q, below, nq,
                                         cos, sin, A, delta, k_max, rule, z, local, u_factor)
                    if act == DELETE and phase == 1:
                        act = KEEP
                    if act == KEEP:
                        if fresh:
                            q = _find(keys, tab, work, 0)
                            if q < 0:
                                if n + 1 >= keys.shape[0]:
                                    keys, coef, alive, born, cand, incand, late, pend, tl, tab = _enlarge(
                                        keys, coef, alive, born, cand, incand, late, pend, tl, n, 2*keys.shape[0])
                                    q = _find(keys, tab, work, 0)
                                for w in range(W):
                                    keys[n, w] = work[0, w]
                                tab[-(q + 1)] = n
                                q = n
                                n += 1
                            coef[q] = x
                            alive[q] = True
                            born[q] = stamp
                            live += 1
                            if incand[q] != fstamp:
                                cand[n_cand] = q
                                incand[q] = fstamp
                                n_cand += 1
                        continue
                    m = abs(x)
                    if act == REMOVED:
                        cnt[N_UNPAIRED] += 1
                        acc[ABS_UNPAIRED] += m
                        acc[W_UNPAIRED] += m*m
                    elif act == DELETE:
                        i = 0 if m < delta else 1
                        cnt[N_DELTA + i] += 1
                        acc[2*i] += m
                        acc[2*i + 1] += m*m
                    elif act == MOVED:
                        cnt[N_MOVED] += 1
                    else:
                        cnt[N_REPLACED] += 1
                        acc[ABS_REPLACED] += m
                        acc[W_REPLACED] += m*m
                    if lA and act == DELETE:
                        _add_lost(work, 0, x, lkeys, ltab, lpair, lval, lA, lost)
                    elif lA and act == REPLACED and z != 1.0:
                        _add_lost(work, 0, x, lkeys, ltab, lpair, lval, lA, lost)
                        for i in range(1, m_new + 1):
                            _add_lost(work, i, -ocoef[i], lkeys, ltab, lpair, lval, lA, lost)
                    if not fresh:
                        alive[row] = False
                        coef[row] = 0
                        live -= 1
                    if n + m_new + 1 >= keys.shape[0]:
                        keys, coef, alive, born, cand, incand, late, pend, tl, tab = _enlarge(
                            keys, coef, alive, born, cand, incand, late, pend, tl, n, 2*keys.shape[0] + 2*m_new)
                    for i in range(1, m_new + 1):
                        q = _find(keys, tab, work, i)
                        if q < 0:
                            for w in range(W):
                                keys[n, w] = work[i, w]
                            tab[-(q + 1)] = n
                            q = n
                            n += 1
                        if not pend[q]:
                            pend[q] = True
                            late[q] = 0
                            tl[n_tl] = q
                            n_tl += 1
                        late[q] += ocoef[i]
            visits += n_scan
            for i in range(n_tl):
                r = tl[i]
                pend[r] = False
                if alive[r]:
                    coef[r] += late[r]
                else:
                    coef[r] = late[r]
                    alive[r] = True
                    live += 1
                if incand[r] != fstamp:
                    cand[n_cand] = r
                    incand[r] = fstamp
                    n_cand += 1
            if live > cnt[PEAK]:
                cnt[PEAK] = live
            if live > max_rows:
                stop = True
            if phase == 0:
                g += 1
            elif phase == 2 or n_tl == 0:
                phase += 1
        f += 1
        if n > 4*live + 1024:
            # the rows that are not in use are removed
            m = 0
            for r in range(n):
                if alive[r]:
                    for w in range(W):
                        keys[m, w] = keys[r, w]
                    coef[m] = coef[r]
                    m += 1
            alive[:m] = True
            alive[m:n] = False
            born[:n] = 0
            incand[:n] = 0
            n = m
            keys, coef, alive, born, cand, incand, late, pend, tl, tab = _enlarge(
                keys, coef, alive, born, cand, incand, late, pend, tl, n, max(1024, min(keys.shape[0], 8*n)))
    cnt[LIVE] = live
    cnt[VISITS] += visits
    return (keys, coef, alive, born, cand, incand, late, pend, tl, tab), n, f, stop


@njit(cache=True)
def _cap_step(keys, coef, alive, n, u_max, cnt, acc):
    """Remove the rows with more than u_max unpaired modes at the end of a step."""
    for r in range(n):
        if alive[r]:
            u = np.int64(0)
            for w in range(keys.shape[1]):
                a = keys[r, w]
                u += np.int64(_popcount((a ^ (a >> np.uint64(1))) & np.uint64(EVEN)))
            if u > u_max:
                m = abs(coef[r])
                cnt[N_UNPAIRED] += 1
                acc[ABS_UNPAIRED] += m
                acc[W_UNPAIRED] += m*m
                cnt[LIVE] -= 1
                alive[r] = False
                coef[r] = 0


def propagate(factors, source, n_modes, n_steps, delta=0.0, k_max=None, replace=None, field=0.0, local=None,
              u_factor=False, u_max=None, u_step=NUCLEONS, max_rows=None, max_seconds=None, sinks=None, after_step=None,
              lost=None):
    """Correlators <0| O(t) O'^dag |0> for t = 0, dt, ..., n_steps dt, and the record.

    The arguments are those of prop_rows.propagate for cut = "rotation", with the rules of this module.

    replace, field, local   see the description of the module
    u_factor     the monomials with more than A unpaired modes are removed at the end of every factor, which is exact
    lost         as in prop_rows.propagate. For a replacement the amplitudes of the new monomials are subtracted. They
                 are equal for field = 0, so that only the deleted monomials contribute. The part of the error from a
                 replacement on the modes that the rest of the factor changes is not contained in the record

    sinks        a list of sinks as in prop_rows.propagate, or an object with the number of nucleons n_nucleons and the function read(op) for the correlators of the operator op (Rows), such as RelativeReadout of dd_truncated.py

    The number of rows peak_rows is the largest number at the end of a rotation. The record is a MeanFieldRecord.
    """
    check_rules(replace, field, local)
    start = time.perf_counter()
    rot = Rotations(factors, n_modes)
    W, even = rot.W, _even(n_modes)
    keep, uniform = np.zeros((len(rot.nq), W), np.uint64), np.zeros(len(factors), np.bool_)
    for i, f in enumerate(factors):
        masks, uniform[i] = remaining_modes(f, even)
        for j, m in enumerate(masks):
            keep[rot.fstart[i] + j] = _words(m, W)
    op = Rows(initial_operator(source), W)
    table = sinks if hasattr(sinks, "read") else SinkTable(sinks or [source], n_modes, W)
    A = table.n_nucleons
    u_step = A if u_step == NUCLEONS else u_step
    cap = op.keys.shape[0]
    op.cnt, op.acc = np.zeros(12, np.int64), np.zeros(8)
    # Rows.rows and Rows.compact read the entry LIVE of prop_rows, which has the same position
    op.cnt[PEAK] = op.cnt[LIVE] = op.n
    extra = [np.zeros(cap, np.complex128), np.zeros(cap, np.bool_), np.zeros(cap, np.int64)]
    n_work = 3 + max(n_modes, max(map(len, factors)))
    work, ocoef = np.zeros((n_work, W), np.uint64), np.zeros(n_work, np.complex128)
    gone = LostAmplitudes(lost or [], n_modes, W)
    record, lost_steps, out = MeanFieldRecord(), [], []

    def read():
        if hasattr(table, "read"):
            out.append(table.read(op))
            return
        values = np.zeros(table.values.shape[1], complex)
        _read(op.keys, op.coef, op.alive, op.n, A, table.keys, table.tab, table.values, values)
        out.append(values)

    def update():
        c, a = op.cnt, op.acc
        record.peak_rows, record.final_rows, record.row_visits = int(c[PEAK]), int(c[LIVE]), int(c[VISITS])
        for name, i, j in (("delta", N_DELTA, ABS_DELTA), ("length", N_LENGTH, ABS_LENGTH),
                           ("unpaired", N_UNPAIRED, ABS_UNPAIRED), ("replaced", N_REPLACED, ABS_REPLACED)):
            setattr(record, "n_" + name, int(c[i]))
            setattr(record, "abs_" + name, float(a[j]))
            setattr(record, "weight_" + name, float(a[j + 1]))
        record.n_moved = int(c[N_MOVED])
        record.wall_time = time.perf_counter() - start
        if lost:
            record.lost = np.array(lost_steps).reshape(-1, len(lost))

    def one_step(k):
        nonlocal extra
        f, gone.sum[:] = 0, 0
        while f < len(factors):
            arrays, op.n, f, stop = _run(
                op.keys, op.coef, op.alive, op.born, op.cand, op.incand, *extra, op.tab, op.n, work, ocoef, rot.Q, rot.below,
                rot.nq, rot.cos, rot.sin, rot.fstart, keep, uniform, f, A, float(delta), NO_CAP if k_max is None else k_max,
                NO_CAP if u_max is None else u_max, REPLACE.index(replace), 1.0 - 2*field, LOCAL.index(local), u_factor,
                NO_CAP if max_rows is None else max_rows, VISIT_BUDGET, op.cnt, op.acc, *gone.arrays)
            op.keys, op.coef, op.alive, op.born, op.cand, op.incand, *extra, op.tab = arrays
            if stop:
                raise RowBudgetExceeded(int(op.cnt[PEAK]), max_rows, k)
            if max_seconds is not None and time.perf_counter() - start > max_seconds:
                raise TimeBudgetExceeded(f"{max_seconds} seconds were exceeded in step {k}")
        if u_step is not None:
            _cap_step(op.keys, op.coef, op.alive, op.n, u_step, op.cnt, op.acc)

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
