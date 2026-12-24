"""Prototype of a Numba engine for the Majorana propagation (scratch, not part of the repository).

Rows: keys[n, W] uint64 bit masks, coefficients complex128, alive flags, open-addressing hash index key -> row.
One rotation is the in-place pair update of prop_dict.rotate. Two scan modes:
  full       every rotation scans every row (structure of prop_dict.py)
  prefilter  one scan per factor selects the rows that share an index with the support of the factor,
             and the rotations of the factor visit only these rows and the partners appended in the factor
Truncation modes (delta):
  cut = 0    after every rotation, on the rows changed by it (equal to cut="rotation" of prop_dict.py)
  cut = 1    once per factor on all rows (equal to cut="factor" of prop_dict.py)
"""
import math
import numpy as np
from numba import njit, types
from numba.extending import intrinsic


@intrinsic
def popcnt(typingctx, x):
    sig = types.uint64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])
    return sig, codegen


@njit(inline="always")
def _hash(keys, r, W):
    h = np.uint64(0x12345678ABCDEF)
    for w in range(W):
        x = keys[r, w]
        h ^= x + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2))
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xFF51AFD7ED558CCD)
        h ^= h >> np.uint64(33)
    h ^= h >> np.uint64(30)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(27)
    return h


@njit(inline="always")
def _lookup(keys, tab, mask, probe, W):
    """Row of the key stored in keys[probe], or the negative of (slot + 1) of the free slot."""
    s = np.int64(_hash(keys, probe, W) & np.uint64(mask))
    while True:
        e = tab[s]
        if e < 0:
            return -(s + 1)
        eq = True
        for w in range(W):
            if keys[e, w] != keys[probe, w]:
                eq = False
                break
        if eq:
            return np.int64(e)
        s = (s + 1) & mask


@njit
def build_index(keys, n, tab, W):
    mask = tab.shape[0] - 1
    tab[:] = -1
    for r in range(n):
        s = np.int64(_hash(keys, r, W) & np.uint64(mask))
        while tab[s] >= 0:
            s = (s + 1) & mask
        tab[s] = r


@njit
def run(keys, coef, alive, n, tab, W, Q, below, nq, cos, sin, fstart, f0, g0, delta, cut, prefilter, stats, cand, born, incand, even, ucap, kcap):
    """Apply the rotations from factor f0, rotation g0. Returns (n, f, g, done).

    stats: 0 row visits, 1 anticommuting, 2 appended, 3 removed n, 4 removed |o|, 5 removed |o|^2, 6 peak live rows,
           7 live rows, 8 candidate rows (prefilter), 9 lookups
    """
    cap = keys.shape[0]
    mask = tab.shape[0] - 1
    probe = cap - 1                    # last row is scratch space for the partner key
    nf = fstart.shape[0] - 1
    live = np.int64(stats[7])
    delta2 = delta*delta
    n_birth = 0
    w_birth = 0.0
    a_birth = 0.0
    n_look = 0
    stamp = np.int64(stats[10])
    fstamp = np.int64(stats[11])
    for f in range(f0, nf):
        fstamp += 1
        gs = fstart[f] if f > f0 else g0
        ge = fstart[f + 1]
        # capacity for the whole factor is checked per rotation
        ncand = 0
        if prefilter:
            # support of the factor (the scan is repeated if the factor is resumed)
            if 2*n + 2 > cap:
                stats[7] = live; stats[10] = stamp; stats[11] = fstamp - 1
                return n, f, gs, False
            for r in range(n):
                if not alive[r]:
                    continue
                hit = False
                for w in range(W):
                    if keys[r, w] & Q[nf_support_row(f, Q.shape[0], nf), w]:
                        hit = True
                        break
                if hit:
                    cand[ncand] = r
                    incand[r] = fstamp
                    ncand += 1
            stats[0] += n
            stats[8] += ncand
        for g in range(gs, ge):
            if prefilter:
                if n + ncand + 2 > cap:
                    stats[7] = live; stats[10] = stamp; stats[11] = fstamp
                    return n, f, g, False
                n_scan = ncand
            else:
                if 2*n + 2 > cap:
                    stats[7] = live; stats[10] = stamp; stats[11] = fstamp
                    return n, f, g, False
                n_scan = n
            c, s = cos[g], sin[g]
            # lowest set bit of Q
            lw = 0
            while Q[g, lw] == 0:
                lw += 1
            lowbit = Q[g, lw] & (~Q[g, lw] + np.uint64(1))
            eq = (nq[g]*(nq[g] - 1)//2) % 4
            n_anti = 0
            stamp += 1
            for idx in range(n_scan):
                r = cand[idx] if prefilter else idx
                if not alive[r] or born[r] == stamp:
                    continue
                par = np.uint64(0)
                for w in range(W):
                    par ^= popcnt(keys[r, w] & Q[g, w])
                if not (par & np.uint64(1)):
                    continue
                n_anti += 1
                la = np.int64(0)
                lb = np.int64(0)
                pb = np.uint64(0)
                for w in range(W):
                    a = keys[r, w]
                    b = a ^ Q[g, w]
                    keys[probe, w] = b
                    la += np.int64(popcnt(a))
                    lb += np.int64(popcnt(b))
                    pb ^= popcnt(a & below[g, w])
                e = eq + (la*(la - 1)//2) % 4 - (lb*(lb - 1)//2) % 4
                sign = 1.0 if (e + 1) % 4 == 0 else -1.0
                if pb & np.uint64(1):
                    sign = -sign
                t = sign*s
                p = _lookup(keys, tab, mask, probe, W)
                n_look += 1
                x = coef[r]
                if p >= 0 and alive[p]:
                    if keys[r, lw] & lowbit:
                        stats[12] += 1
                        y = coef[p]
                        coef[r] = c*x - t*y
                        coef[p] = c*y + t*x
                        born[r] = stamp
                        born[p] = stamp
                        if cut == 0 and delta > 0:
                            for q in (r, p):
                                m = abs(coef[q])
                                if m < delta:
                                    stats[3] += 1; stats[4] += m; stats[5] += m*m
                                    alive[q] = False; coef[q] = 0; live -= 1
                elif p >= 0 and born[p] == stamp:
                    pass                # the pair was updated in this rotation, and the partner was removed by the cutoff
                else:
                    coef[r] = c*x
                    y = t*x
                    m2 = y.real*y.real + y.imag*y.imag
                    ub = np.int64(0)
                    for w in range(W):
                        bb = keys[probe, w]
                        ub += np.int64(popcnt((bb ^ (bb >> np.uint64(1))) & even[w]))
                    if ub > ucap or lb > kcap:
                        stats[14] += 1
                        stats[15] += m2
                    elif cut == 0 and m2 < delta2:
                        n_birth += 1
                        w_birth += m2
                        a_birth += math.sqrt(m2)
                    else:
                        if p >= 0:          # dead row with this key is used again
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
                        stats[2] += 1
                        if prefilter and incand[row] != fstamp:
                            cand[ncand] = row
                            incand[row] = fstamp
                            ncand += 1
                    if cut == 0 and delta > 0:
                        z = coef[r]
                        if z.real*z.real + z.imag*z.imag < delta2:
                            m = abs(z)
                            stats[3] += 1; stats[4] += m; stats[5] += m*m
                            alive[r] = False; coef[r] = 0; live -= 1
            if not prefilter:
                stats[0] += n_scan
            else:
                stats[0] += n_scan
            stats[1] += n_anti
            stats[9] += n_look; n_look = 0
            stats[13] += n_birth; stats[3] += n_birth; stats[4] += a_birth; stats[5] += w_birth
            n_birth = 0; a_birth = 0.0; w_birth = 0.0
            if live > stats[6]:
                stats[6] = live
        if cut == 1 and delta > 0:
            for r in range(n):
                if alive[r]:
                    m = abs(coef[r])
                    if m < delta:
                        stats[3] += 1; stats[4] += m; stats[5] += m*m
                        alive[r] = False; coef[r] = 0; live -= 1
        stats[7] = live
    stats[7] = live; stats[10] = stamp; stats[11] = fstamp
    return n, nf, fstart[nf], True


@njit(inline="always")
def nf_support_row(f, total_rows, nf):
    """Row of Q that stores the support of factor f (the supports are appended after the rotations)."""
    return total_rows - nf + f


@njit
def truncate_all(coef, alive, n, delta, stats):
    live = 0
    for r in range(n):
        if alive[r]:
            m = abs(coef[r])
            if m < delta:
                stats[3] += 1; stats[4] += m; stats[5] += m*m
                alive[r] = False; coef[r] = 0
            else:
                live += 1
    return live


def to_words(mask, W):
    return [(mask >> 64*w) & 0xFFFFFFFFFFFFFFFF for w in range(W)]


class Compiled:
    def __init__(self, factors, n_modes):
        """factors: result of prop_dict.compile_step."""
        self.W = W = (2*n_modes + 63)//64
        gens = [g for f in factors for g in f]
        R, F = len(gens), len(factors)
        self.Q = np.zeros((R + F, W), np.uint64)
        self.below = np.zeros((R, W), np.uint64)
        self.nq = np.zeros(R, np.int64)
        self.cos = np.zeros(R)
        self.sin = np.zeros(R)
        self.fstart = np.zeros(F + 1, np.int64)
        k = 0
        for i, f in enumerate(factors):
            self.fstart[i] = k
            sup = 0
            for g in f:
                self.Q[k] = to_words(g.mask, W)
                self.below[k] = to_words(g.below & ((1 << 64*W) - 1), W)
                self.nq[k] = g.mask.bit_count()
                self.cos[k], self.sin[k] = g.cos, g.sin
                sup |= g.mask
                k += 1
            self.Q[R + i] = to_words(sup, W)
        self.fstart[F] = k


class Operator:
    def __init__(self, op, W, cap=1024):
        n = len(op)
        cap = max(cap, 4*n + 16)
        self.W = W
        self.keys = np.zeros((cap, W), np.uint64)
        self.coef = np.zeros(cap, np.complex128)
        self.alive = np.zeros(cap, np.bool_)
        for r, (A, x) in enumerate(op.items()):
            self.keys[r] = to_words(A, W)
            self.coef[r] = x
            self.alive[r] = True
        self.n = n
        self.tab = np.full(self._tabsize(cap), -1, np.int32)
        build_index(self.keys, self.n, self.tab, W)
        self.cand = np.zeros(cap, np.int64)
        self.stats = np.zeros(16)
        self.born = np.zeros(cap, np.int64)
        self.incand = np.zeros(cap, np.int64)
        self.stats[6] = self.stats[7] = n
        self.even = np.full(W, 0x5555555555555555, np.uint64)
        self.ucap = 1 << 40
        self.kcap = 1 << 40

    @staticmethod
    def _tabsize(cap):
        return 1 << int(math.ceil(math.log2(2*cap)))

    def compact(self, cap=None):
        keep = self.alive[:self.n]
        n = int(keep.sum())
        cap = cap or self.keys.shape[0]
        keys = np.zeros((cap, self.W), np.uint64)
        coef = np.zeros(cap, np.complex128)
        alive = np.zeros(cap, np.bool_)
        keys[:n] = self.keys[:self.n][keep]
        coef[:n] = self.coef[:self.n][keep]
        alive[:n] = True
        self.keys, self.coef, self.alive, self.n = keys, coef, alive, n
        self.tab = np.full(self._tabsize(cap), -1, np.int32)
        build_index(self.keys, self.n, self.tab, self.W)
        self.cand = np.zeros(cap, np.int64)
        self.born = np.zeros(cap, np.int64)
        self.incand = np.zeros(cap, np.int64)

    def step(self, C, delta=0.0, cut=0, prefilter=False):
        f, g = 0, 0
        while True:
            n, f, g, done = run(self.keys, self.coef, self.alive, self.n, self.tab, self.W, C.Q, C.below, C.nq, C.cos, C.sin,
                                C.fstart, f, g, delta, cut, prefilter, self.stats, self.cand, self.born, self.incand, self.even, np.int64(self.ucap), np.int64(self.kcap))
            if n >= 0:
                self.n = n
            if done:
                break
            # grow or compact
            live = int(self.alive[:self.n].sum())
            if n == -2:
                raise RuntimeError("capacity inside a factor with the prefilter; increase the capacity")
            cap = self.keys.shape[0]
            self.compact(cap if 4*live + 16 < cap else 2*cap)
        live = int(self.stats[7])
        if self.n > 2*live + 1024:
            self.compact()

    def ensure(self, factor=4):
        live = int(self.alive[:self.n].sum())
        cap = self.keys.shape[0]
        if factor*live + 16 > cap:
            self.compact(1 << int(math.ceil(math.log2(factor*live + 16))))

    def to_dict(self):
        out = {}
        K = self.keys[:self.n]
        for r in np.flatnonzero(self.alive[:self.n]):
            A = 0
            for w in range(self.W):
                A |= int(K[r, w]) << 64*w
            out[A] = complex(self.coef[r])
        return out

    @property
    def rows(self):
        return int(self.alive[:self.n].sum())


def propagate(factors, source, n_modes, n_steps, delta=0.0, cut="rotation", prefilter=False, readout_every=1, verbose=False,
              max_seconds=None, max_rows=None):
    import time
    from rlm3d.prop_dict import initial_operator, Readout
    C = Compiled(factors, n_modes)
    op = Operator(initial_operator(source), C.W)
    read = Readout(source, n_modes)
    out = [read(op.to_dict())]
    rows = [op.rows]
    cutc = 0 if cut == "rotation" else 1
    t0 = time.perf_counter()
    first = True
    times = []
    kernel = 0.0
    for k in range(n_steps):
        tk = time.perf_counter()
        if prefilter:
            op.ensure(8)
        op.step(C, delta, cutc, prefilter)
        kernel += time.perf_counter() - tk
        if first and cutc == 0 and delta > 0:
            # prop_dict truncates all rows after the first rotation that changes a row
            op.stats[7] = truncate_all(op.coef, op.alive, op.n, delta, op.stats)
            first = False
        if (k + 1) % readout_every == 0 or k == n_steps - 1:
            out.append(read(op.to_dict()))
        rows.append(op.rows)
        times.append(kernel)
        if verbose:
            print(f"step {k+1} rows {rows[-1]} peak {int(op.stats[6])} time {times[-1]:.2f}s visits {op.stats[0]:.3e}", flush=True)
        if max_seconds is not None and times[-1] > max_seconds:
            break
        if max_rows is not None and rows[-1] > max_rows:
            break
    return np.array(out), np.array(rows), op, np.array(times)
