"""Majorana propagation on the cubic lattice for operators with total momentum zero.

The factors of the Trotter step of cubic.py are applied in groups that commute, which gives the same operator as prop_mean_field.py. The groups are
the links with one direction and parity, and the interaction at all sites.

- The rotation of a group of links is linear in the Majorana operators, gamma -> cos gamma + sin gamma', so that a monomial with k operators gives at most 2^k monomials of the same length.
- The interaction transforms the product of the operators at each site separately. It is a table for the 2^8 products of one site.
- For even L the groups are invariant under translations by an even number of sites. One monomial is stored for each set of (L/2)^3 translated monomials.
- The energy 6 t of each nucleon from the diagonal of the kinetic term is a phase of the correlator and is not propagated.

A monomial is the product of its Majorana operators in increasing order without the phase of majorana.py, and it is stored as a list of the numbers 256 site + pattern, where
the pattern contains the 8 bits of the site. The number of stored sites is limited by width, and an error is raised if it is exceeded.

The truncation is applied at the end of every group and not after every rotation. This is a difference to prop_mean_field.py. The replacement of Z_k by its vacuum value is exact at this position, and only deleted
monomials contribute to the error.

replace   None: monomials below delta or longer than k_max are deleted. "mean": every Z_k in them is replaced by its vacuum value. The result is stored if
          it is not longer than k_max, and it is deleted if it is below delta after the contributions of the group are added
local     None, "paired": all Z_k are replaced, "all": gamma_{2j+1} is replaced by -i gamma_{2j} in addition. Both are exact, and "all" is the state of the nucleons
"""
import time

import numpy as np
from numba import njit

from .cubic import site_terms
from .records import PropagationStopped, RowBudgetExceeded, TimeBudgetExceeded

MAX_WIDTH = 8
LOCAL = (None, "paired", "all")


def _site_gammas():
    """The 8 Majorana operators of one site as matrices of the 16 states, with the vacuum as the first state."""
    X, Y, Z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
    out = []
    for j in range(4):
        for P in (X, Y):
            m = np.eye(1)
            for k in range(4):
                m = np.kron(m, Z if k < j else P if k == j else np.eye(2))
            out.append(m)
    return out


def _reduced(pattern, x, local):
    """The pattern and coefficient after the exact replacements on the vacuum. <0| gamma_{2j} gamma_{2j+1} = i <0|."""
    for j in range(4):
        two = pattern >> 2*j & 3
        if two == 3 and local >= 1:
            pattern ^= 3 << 2*j
            x *= 1j
        elif two == 2 and local == 2:
            pattern ^= 3 << 2*j
            x *= -1j
    return pattern, x


def site_table(p, tau, local):
    """exp(i H tau) Gamma exp(-i H tau) for the 256 products Gamma of one site, as arrays (start, pattern, coefficient)."""
    g = _site_gammas()
    c = [(g[2*j] + 1j*g[2*j + 1])/2 for j in range(4)]
    H = np.zeros((16, 16), complex)
    for t in site_terms(p)[0]:
        m = np.eye(16, dtype=complex)
        for j in t.cre:
            m = m @ c[j].conj().T
        for j in t.ann[::-1]:
            m = m @ c[j]
        H += t.coef*(m if t.diagonal else m + m.conj().T)
    e, u = np.linalg.eigh(H)
    U = (u*np.exp(-1j*e*tau)) @ u.conj().T
    G = []
    for q in range(256):
        m = np.eye(16, dtype=complex)
        for b in range(8):
            if q >> b & 1:
                m = m @ g[b]
        G.append(m)
    G = np.array(G)
    M = np.einsum("pij,qij->qp", G.conj(), U.conj().T @ G @ U)/16
    start, pattern, coef = [0], [], []
    for q in range(256):
        row = {}
        for r in np.flatnonzero(np.abs(M[q]) > 1e-14).tolist():
            s, x = _reduced(r, M[q, r], local)
            row[s] = row.get(s, 0) + x
        row = {s: x for s, x in row.items() if abs(x) > 1e-14}
        pattern += list(row)
        coef += list(row.values())
        start.append(len(pattern))
    return np.array(start), np.array(pattern, np.int64), np.array(coef, complex)


@njit(cache=True)
def _reduce(site, pat, n, x, local):
    """Exact replacements in the patterns of a monomial. Return the number of sites and the coefficient."""
    m = 0
    for i in range(n):
        a = pat[i]
        for j in range(4):
            two = a >> 2*j & 3
            if two == 3 and local >= 1:
                a ^= 3 << 2*j
                x *= 1j
            elif two == 2 and local == 2:
                a ^= 3 << 2*j
                x *= -1j
        if a:
            site[m], pat[m] = site[i], a
            m += 1
    return m, x


@njit(cache=True)
def _canonical(site, pat, n, L, even, best, trial):
    """The smallest translated monomial. Return the sign and the number of translations that leave it unchanged (0 if the operator vanishes)."""
    if not even:
        for i in range(n):
            best[i] = 256*site[i] + pat[i]
        return 1, 1
    count, balance, sign = 0, 0, 1
    for c in range(n):
        s = site[c]
        dx, dy, dz = s//(L*L) & ~1, s//L % L & ~1, s % L & ~1
        seen = False
        for d in range(c):
            r = site[d]
            if (r//(L*L) & ~1) == dx and (r//L % L & ~1) == dy and (r % L & ~1) == dz:
                seen = True
        if seen:
            continue
        sg = 1
        for i in range(n):
            r = site[i]
            v = 256*((((r//(L*L) - dx) % L)*L + (r//L % L - dy) % L)*L + (r % L - dz) % L) + pat[i]
            q = i
            odd = _bits(pat[i]) & 1
            while q > 0 and trial[q - 1] > v:
                if odd and _bits(trial[q - 1] & 255) & 1:
                    sg = -sg
                trial[q] = trial[q - 1]
                q -= 1
            trial[q] = v
        order = 0
        if count:
            for i in range(n):
                if trial[i] != best[i]:
                    order = -1 if trial[i] < best[i] else 1
                    break
        else:
            order = -1
        if order < 0:
            for i in range(n):
                best[i] = trial[i]
            count, balance, sign = 1, sg, sg
        elif order == 0:
            count += 1
            balance += sg
    if abs(balance) != count:
        return 0, 0
    return sign, count


@njit(inline="always", cache=True)
def _bits(a):
    n = 0
    while a:
        a &= a - 1
        n += 1
    return n


@njit(cache=True)
def _slot(keys, tab, k, n):
    mask = tab.shape[0] - 1
    h = np.uint64(1469598103934665603)
    for i in range(n):
        h = (h ^ np.uint64(k[i] + 1))*np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(29)
    s = np.int64(h & np.uint64(mask))
    while tab[s] >= 0:
        r = tab[s]
        same = True
        for i in range(keys.shape[1]):
            if keys[r, i] != (k[i] if i < n else -1):
                same = False
                break
        if same:
            return s
        s = (s + 1) & mask
    return s


@njit(cache=True)
def _add(keys, coef, tab, m, k, n, x):
    """Add x to the monomial k. The arrays are enlarged if they are full."""
    s = _slot(keys, tab, k, n)
    if tab[s] >= 0:
        coef[tab[s]] += x
        return keys, coef, tab, m
    if m == keys.shape[0]:
        keys2, coef2 = np.full((2*m, keys.shape[1]), -1, np.int32), np.zeros(2*m, np.complex128)
        keys2[:m], coef2[:m] = keys, coef
        keys, coef = keys2, coef2
        tab = np.full(2*tab.shape[0], -1, np.int64)
        for r in range(m):
            w = keys.shape[1]
            while w > 0 and keys[r, w - 1] < 0:
                w -= 1
            tab[_slot(keys, tab, keys[r], w)] = r
        s = _slot(keys, tab, k, n)
    for i in range(n):
        keys[m, i] = k[i]
    coef[m] = x
    tab[s] = m
    return keys, coef, tab, m + 1


@njit(cache=True)
def _group(keys, coef, n_rows, L, even, partner, c, s, start, pattern, value, local, A, cap=1 << 40):
    """Apply one group to all monomials. partner contains the site on the other end of the link of each site, or -1, and it is empty for the interaction.

    For the interaction the products longer than cap are not computed. The table has to contain the products of each pattern in the order of their length in this case.

    Monomials with a number of unpaired modes other than A are removed, since they do not contribute to the vacuum correlators.
    """
    width = keys.shape[1]
    out = np.full((max(1024, 2*n_rows), width), -1, np.int32)
    val = np.zeros(out.shape[0], np.complex128)
    size = 4096
    while size < 2*out.shape[0]:
        size *= 2
    tab = np.full(size, -1, np.int64)
    m = 0
    big = 8*width + 1
    site, pat = np.zeros(big, np.int64), np.zeros(big, np.int64)
    best, trial = np.zeros(big, np.int64), np.zeros(big, np.int64)
    idx, new = np.zeros(big, np.int64), np.zeros(big, np.int64)
    pos = np.zeros(width + 1, np.int64)
    links = partner.shape[0] > 0
    for r in range(n_rows):
        n_s = 0
        while n_s < width and keys[r, n_s] >= 0:
            n_s += 1
        k = 0
        if links:
            for i in range(n_s):
                for b in range(8):
                    if keys[r, i] >> b & 1:
                        idx[k] = 8*(keys[r, i] >> 8) + b
                        k += 1
            total = 1 << k
        else:
            for i in range(n_s):
                pos[i] = start[keys[r, i] & 255]
            total = 1 << 62
        for term in range(total):
            if not links and cap < 1 << 40:
                length, i = 0, 0
                for j in range(n_s):
                    length += _bits(pattern[pos[j]])
                if length > cap:            # the following products of the first site that is not at its start are not shorter
                    while i < n_s and pos[i] == start[keys[r, i] & 255]:
                        i += 1
                    if i == n_s:
                        break
                    pos[i] = start[keys[r, i] & 255]
                    i += 1
                    while i < n_s:
                        pos[i] += 1
                        if pos[i] < start[(keys[r, i] & 255) + 1]:
                            break
                        pos[i] = start[keys[r, i] & 255]
                        i += 1
                    if i == n_s:
                        break
                    continue
            x = coef[r]
            if links:
                # gamma_{2j} -> cos gamma_{2j} - sin gamma'_{2j+1}, gamma_{2j+1} -> cos gamma_{2j+1} + sin gamma'_{2j}
                ok = True
                for i in range(k):
                    v = idx[i]
                    q = partner[v >> 3]
                    if term >> i & 1:
                        if q < 0:
                            ok = False
                            break
                        x *= s if v & 1 else -s
                        v = 8*q + ((v & 7) ^ 1)
                    elif q >= 0:
                        x *= c
                    h = i
                    while h > 0 and new[h - 1] > v:
                        new[h] = new[h - 1]
                        x = -x
                        h -= 1
                    if h > 0 and new[h - 1] == v:       # the products with equal operators cancel in the sum
                        ok = False
                        break
                    new[h] = v
                if not ok:
                    continue
                n = 0
                for i in range(k):
                    if n and site[n - 1] == new[i] >> 3:
                        pat[n - 1] |= 1 << (new[i] & 7)
                    else:
                        site[n], pat[n] = new[i] >> 3, 1 << (new[i] & 7)
                        n += 1
            else:
                n = 0
                for i in range(n_s):
                    x *= value[pos[i]]
                    if pattern[pos[i]]:
                        site[n], pat[n] = keys[r, i] >> 8, pattern[pos[i]]
                        n += 1
            n, x = _reduce(site, pat, n, x, local)
            u = 0
            for i in range(n):
                u += _bits((pat[i] ^ (pat[i] >> 1)) & 85)
            if u == A:
                if n > width:
                    return out, val, -1
                sign, count = _canonical(site, pat, n, L, even, best, trial)
                if count:
                    out, val, tab, m = _add(out, val, tab, m, best, n, sign*x)
            if not links:       # next combination of the products of the sites
                i = 0
                while i < n_s:
                    pos[i] += 1
                    if pos[i] < start[(keys[r, i] & 255) + 1]:
                        break
                    pos[i] = start[keys[r, i] & 255]
                    i += 1
                if i == n_s:
                    break
    return out, val, m


@njit(cache=True)
def _truncate(keys, coef, n_rows, L, even, delta, k_max, replace, record):
    """Apply the rules to all monomials. record contains the number, the sum of the magnitudes, and the weight of the deleted and of the replaced ones."""
    width = keys.shape[1]
    site, pat = np.zeros(width, np.int64), np.zeros(width, np.int64)
    best, trial = np.zeros(width, np.int64), np.zeros(width, np.int64)
    size = 4096
    while size < 4*n_rows:
        size *= 2
    tab = np.full(size, -1, np.int64)
    out, val = np.full((max(1, n_rows), width), -1, np.int32), np.zeros(max(1, n_rows), np.complex128)
    m = 0
    for step in range(2):        # the monomials that are kept, and then those that are selected by a rule
        for r in range(n_rows):
            n, length = 0, 0
            while n < width and keys[r, n] >= 0:
                site[n], pat[n] = keys[r, n] >> 8, keys[r, n] & 255
                length += _bits(pat[n])
                n += 1
            s, count = _canonical(site, pat, n, L, even, best, trial)
            x = coef[r]
            size_x = abs(x)*count
            keep = size_x >= delta and length <= k_max
            if keep != (step == 0):
                continue
            if keep:
                out, val, tab, m = _add(out, val, tab, m, keys[r], n, x)
                continue
            q = 0
            if replace:
                q, x = _reduce(site, pat, n, x, 1)
                short = 0
                for i in range(q):
                    short += _bits(pat[i])
                if short == length or short > k_max:
                    q = 0
            a = 3 if q else 0
            record[a] += 1
            record[a + 1] += size_x
            record[a + 2] += size_x**2
            if q:
                s, count = _canonical(site, pat, q, L, even, best, trial)
                if count:
                    out, val, tab, m = _add(out, val, tab, m, best, q, s*x)
    return out, val, m


class CubicRecord:
    """Numbers of monomials, and the number, the sum of the magnitudes, and the weight of the deleted and the replaced ones."""

    def __init__(self):
        self.peak_rows = self.final_rows = 0
        self.wall_time = 0.0
        self.removed = np.zeros(6)

    n_deleted = property(lambda self: int(self.removed[0]))
    weight_deleted = property(lambda self: self.removed[2])
    n_replaced = property(lambda self: int(self.removed[3]))


class CubicPropagation:
    """One symmetric step of cubic.trotter_terms for products of A annihilation operators with total momentum zero."""

    def __init__(self, p, dt, local="all", width=None):
        if local not in LOCAL:
            raise ValueError(f"local has to be one of {LOCAL}")
        self.p, self.dt, self.local, self.even = p, dt, LOCAL.index(local), p.L % 2 == 0
        self.n_translations = (p.L//2)**3 if self.even else 1
        self.width = width
        L = p.L
        self.partners = []
        for i in range(3):
            for g in range(2 + L % 2):
                q = np.full(L, -1)
                first = [y for y in range(L) if (2 if L % 2 and y == L - 1 else y % 2) == g]
                q[first] = (np.array(first) + 1) % L
                q[(np.array(first) + 1) % L] = first
                shape = [1, 1, 1]
                shape[i] = L
                s = np.indices((L,)*3)
                t = [*s]
                t[i] = np.broadcast_to(q.reshape(shape), s[0].shape)
                y = (t[0]*L + t[1])*L + t[2]
                self.partners.append(np.where(t[i] < 0, -1, y).ravel().astype(np.int64))
        self.cos, self.sin = np.cos(p.hopping*dt/2), np.sin(p.hopping*dt/2)
        self.table = site_table(p, dt, self.local)

    def _canonical(self, site, pat):
        best, trial = np.zeros(len(site), np.int64), np.zeros(len(site), np.int64)
        sign, count = _canonical(np.array(site, np.int64), np.array(pat, np.int64), len(site), self.p.L, self.even, best, trial)
        return sign, count, tuple(best.tolist())

    def operator(self, source, A):
        """Arrays of O for a projected source O^dag, multiplied by L^(3/2) so that the coefficients are those of the operator at one place."""
        rows, sign = {}, (-1)**(A*(A - 1)//2)
        for modes, s in source.items():
            for bits in range(1 if self.local == 2 else 2**A):       # c = (gamma_{2j} + i gamma_{2j+1})/2, and <0| c = <0| gamma_{2j}
                x = sign*s*self.p.L**1.5*(1 if self.local == 2 else 0.5**A)
                idx = [2*m + (bits >> i & 1) for i, m in enumerate(modes)]
                x *= 1j**bits.bit_count()
                patterns = {}
                for v in idx:
                    patterns[v >> 3] = patterns.get(v >> 3, 0) | 1 << (v & 7)
                sg, count, key = self._canonical(list(patterns), list(patterns.values()))
                if count:
                    rows[key] = sg*x/count
        width = self.width or max(A, 4 if self.local else MAX_WIDTH)
        keys = np.full((len(rows), width), -1, np.int32)
        for r, k in enumerate(rows):
            keys[r, :len(k)] = k
        return keys, np.array(list(rows.values()), complex), len(rows)

    def readout(self, sink, A):
        """Dictionary from the monomials gamma_{2j} ... of the sink to their value, for the correlator with C(0) = 1."""
        out, norm = {}, self.n_translations/self.p.L**1.5
        for modes, s in sink.items():
            patterns = {}
            for m in modes:
                patterns[m >> 2] = patterns.get(m >> 2, 0) | 1 << 2*(m & 3)
            sg, count, key = self._canonical(list(patterns), list(patterns.values()))
            if count:
                out[key] = (-1)**(A*(A - 1)//2)*sg*s*norm
        keys = np.full((len(out), A), -1, np.int32)
        for r, k in enumerate(out):
            keys[r, :len(k)] = k
        size = 64
        while size < 4*len(out):
            size *= 2
        tab = np.full(size, -1, np.int64)
        for r, k in enumerate(out):
            tab[_slot(keys, tab, np.array(k, np.int64), len(k))] = r
        return keys, tab, np.array(list(out.values()), complex)

    def propagate(self, source, n_steps, delta=0.0, k_max=None, replace=None, sink=None, max_rows=None, max_seconds=None, after_step=None, monomials=None, early=False):
        """Correlator <0| O(t) O'^dag |0> for t = 0, ..., n_steps dt with projected sources of cubic.py, and the record. monomials(step, keys, coef, n) is called with the stored monomials at the start and after every step.

        With early the monomials longer than k_max are not computed in the interaction, if they are deleted (replace=None). The result is the same, and they are not contained in the record."""
        if replace not in (None, "mean"):
            raise ValueError("replace has to be None or 'mean'")
        start, A = time.perf_counter(), len(next(iter(source)))
        shift = tuple(sorted(4*self.p.site([a + b for a, b in zip(self.p.coordinates()[m//4], (0, 0, 1))]) + m % 4 for m in next(iter(source))))
        if abs(source.get(shift, 0.0)) != abs(next(iter(source.values()))):
            raise ValueError("the source has to be invariant under translations")
        keys, coef, n = self.operator(source, A)
        rkeys, rtab, rval = self.readout(sink or source, A)
        record, L = CubicRecord(), self.p.L
        empty = np.zeros(0, np.int64)
        links = [(q, self.cos, self.sin) for q in self.partners]
        groups = [*links, (empty, 0.0, 0.0), *links[::-1]]
        cap = 10**6 if k_max is None else k_max
        table, limit = self.table, 1 << 40
        if early:
            if replace is not None or k_max is None or self.local:
                raise ValueError("early requires k_max, replace=None, and local=None")
            limit = k_max
            pattern = np.concatenate([[]] + [sorted(range(a, b), key=lambda q: int(self.table[1][q]).bit_count()) for a, b in zip(table[0][:-1], table[0][1:])]).astype(int)
            table = (table[0], table[1][pattern], table[2][pattern])
        out = [_read(keys, coef, n, L, self.even, rkeys, rtab, rval)]
        record.peak_rows = n
        if monomials is not None:
            monomials(0, keys, coef, n)

        def one_step(step):
            nonlocal keys, coef, n
            for g in groups:
                keys, coef, n = _group(keys, coef, n, L, self.even, *g, *table, self.local, A, limit)
                if n < 0:
                    raise ValueError("a monomial contains more sites than width")
                record.peak_rows = max(record.peak_rows, n)
                if max_rows is not None and n > max_rows:
                    raise RowBudgetExceeded(n, max_rows, step)
                keys, coef, n = _truncate(keys, coef, n, L, self.even, float(delta), cap, replace is not None, record.removed)
                if replace is not None and delta > 0:        # the sums of the replacements
                    keys, coef, n = _truncate(keys, coef, n, L, self.even, float(delta), cap, False, record.removed)
                if max_seconds is not None and time.perf_counter() - start > max_seconds:
                    raise TimeBudgetExceeded(f"{max_seconds} seconds were exceeded in step {step}")

        def finish():
            record.final_rows, record.wall_time = n, time.perf_counter() - start
            phase = np.exp(-6j*A*self.p.hopping*self.dt*np.arange(len(out)))
            return np.array(out)*phase, record

        for step in range(n_steps):
            try:
                one_step(step)
            except PropagationStopped as stop:
                stop.out, stop.record = finish()
                raise
            out.append(_read(keys, coef, n, L, self.even, rkeys, rtab, rval))
            if after_step is not None:
                after_step(step + 1, n, record)
            if monomials is not None:
                monomials(step + 1, keys, coef, n)
        return finish()


@njit(cache=True)
def _read(keys, coef, n_rows, L, even, rkeys, rtab, rval):
    """Sum of the coefficients times the values of the sink, after the exact replacements."""
    width = keys.shape[1]
    site, pat = np.zeros(width, np.int64), np.zeros(width, np.int64)
    best, trial = np.zeros(width, np.int64), np.zeros(width, np.int64)
    total = 0j
    for r in range(n_rows):
        n = 0
        while n < width and keys[r, n] >= 0:
            site[n], pat[n] = keys[r, n] >> 8, keys[r, n] & 255
            n += 1
        n, x = _reduce(site, pat, n, coef[r], 2)
        if n > rkeys.shape[1]:
            continue
        sign, count = _canonical(site, pat, n, L, even, best, trial)
        if count:
            q = rtab[_slot(rkeys, rtab, best, n)]
            if q >= 0:
                total += sign*x*rval[q]
    return total
