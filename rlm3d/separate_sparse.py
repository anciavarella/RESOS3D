"""Separately evolved operators c(t) on the cubic lattice with sparse storage, for weight 5 (rank 3) and smaller weights.

Every operator is a sum of products x[K, M] c^dag_K c_M with r modes in M and r - 1 modes in K, where r <= R is the rank and 2 r - 1 the weight. The truncation is that of separate_field.py for one
nucleon in each cluster and the fields "vacuum" and "separate", and the evolution is the Trotter circuit of cubic.py. The fields "transition" and "source" replace the density of the preceding operators (SparseOperators._density).

- A group of links acts on every operator, c_x -> cos c_x + i sin c_y. It does not change the rank.
- The interaction is given by a table for the 256 normal ordered products of one site. If no product is removed (the first R operators), it is applied exactly. For the other operators the derivative with the removal of
  the products above R is integrated with the fourth order Runge-Kutta method for the time dt, so that the error of the step is of second order.
- A product z of rank R + 1 is replaced by exp(-C) P_R exp(C) z, where C contracts one pair of c^dag and c with the density. This is the sum over all sets of n >= 1 contracted pairs with the factor (-1)^(n+1).
  The density is that of the preceding operators at the same time.
- The three-body coupling also creates products of rank R + 2. Their contractions have the factor (-1)^n (n - 1) for n >= 2, and they are deleted for the field "vacuum" (2026-12-29). Before this date they were dropped for all fields.

Products with a coefficient below delta are deleted at the end of every step, and contributions
below floor times delta are not added within a step. For delta = 0 both are switched off.

The groups of links are applied with a hash table (links="hash", _links) or as a map of blocks with a sort (links="block", _links_block), which is faster and is the default. For floor = 0 the two forms are equal. For floor > 0 they are different
truncations. _links removes every contribution to a product below floor times delta before the sum, and _links_block removes the summed coefficient of the product. The recorded results in data/explore_cubic_sparse.csv were computed
with _links and are not reproduced by _links_block to all digits.

The kernels do not hold the lock of the Python interpreter, and the operators can be distributed over threads (threads > 1). The results are identical, since the density for one operator requires only the rank 1 of the preceding operators
at the beginning of a stage. The tables of all threads are in the memory at the same time.

The matrix element <0| X_1 ... X_A c^dag ... c^dag |0> is computed by applying X_A, X_{A-1}, ... to the state of the source. After X_A at most R - 1 nucleons have left their modes, and the number of nucleons decreases by one
with every operator. For A <= 4 at most two nucleons are at arbitrary sites. For larger A the intermediate states contain up to A - 2 nucleons, so that this evaluation is limited to small lattices.
"""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from .cubic import site_terms
from .records import RowBudgetExceeded

FIELDS = ("vacuum", "separate", "transition", "source")
LINKS = ("hash", "block")
SINGULAR = 0.05         # smallest singular value of the overlaps of the orbitals with the modes of the sink for which the transition density is used


# Hash tables with one integer as the key. The key is stored plus one, and zero denotes a free slot.

@njit(inline="always", cache=True)
def _place(tab, key):
    h = np.uint64(key)*np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(32)
    mask = np.uint64(tab.shape[0] - 1)
    s = np.int64(h & mask)
    while tab[s] != 0 and tab[s] != key + 1:
        s = (s + 1) & np.int64(mask)
    return s


@njit(cache=True, nogil=True)
def _add(tab, val, n, key, x):
    """Add x to the entry of the key. The table is enlarged if it is filled by more than one half."""
    s = _place(tab, key)
    if tab[s] == 0:
        if 2*(n + 1) > tab.shape[0]:
            tab2, val2 = np.zeros(2*tab.shape[0], np.int64), np.zeros(2*tab.shape[0], np.complex128)
            for i in range(tab.shape[0]):
                if tab[i] != 0:
                    q = _place(tab2, tab[i] - 1)
                    tab2[q], val2[q] = tab[i], val[i]
            tab, val = tab2, val2
            s = _place(tab, key)
        tab[s] = key + 1
        n += 1
    val[s] += x
    return tab, val, n


@njit(cache=True, nogil=True)
def _new(n):
    size = 1024
    while size < 2*n:
        size *= 2
    return np.zeros(size, np.int64), np.zeros(size, np.complex128)


@njit(cache=True, nogil=True)
def _collect(tab, val, n, delta, record):
    """The entries with a magnitude of at least delta. record contains the number and the weight of the others."""
    keys, x = np.empty(n, np.int64), np.empty(n, np.complex128)
    m = 0
    for i in range(tab.shape[0]):
        if tab[i] == 0:
            continue
        w = val[i].real**2 + val[i].imag**2
        if w < delta*delta or w == 0:
            record[0] += 1
            record[1] += w
            continue
        keys[m], x[m] = tab[i] - 1, val[i]
        m += 1
    return keys[:m].copy(), x[:m].copy()


# A product is stored as the integer rank | K | M with increasing modes in K and M. The operators are c^dag in increasing and c in decreasing order.

@njit(inline="always", cache=True)
def _encode(K, nk, M, nm, bits):
    key = np.int64(nm)
    for i in range(nk):
        key = key << bits | K[i]
    for i in range(nm):
        key = key << bits | M[i]
    return key


@njit(inline="always", cache=True)
def _decode(key, bits, K, M):
    r = 1
    while key >> (2*r - 1)*bits != r:
        r += 1
    mask = (1 << bits) - 1
    for i in range(r - 1, -1, -1):
        M[i] = key & mask
        key >>= bits
    for i in range(r - 2, -1, -1):
        K[i] = key & mask
        key >>= bits
    return r


@njit(inline="always", cache=True)
def _insert(a, n, v):
    """Insert v in the n increasing entries. Return the sign, or 0 if it is already contained."""
    q = n
    while q > 0 and a[q - 1] > v:
        a[q] = a[q - 1]
        q -= 1
    if q > 0 and a[q - 1] == v:
        return 0
    a[q] = v
    return -1 if (n - q) & 1 else 1


@njit(cache=True, nogil=True)
def _links(keys, x, partner, c, s, floor, bits):
    """One group of links. partner contains the site at the other end of the link of each site, or -1."""
    tab, val = _new(len(keys))
    n = 0
    K, M, K2, M2 = np.zeros(16, np.int64), np.zeros(16, np.int64), np.zeros(16, np.int64), np.zeros(16, np.int64)
    for e in range(len(keys)):
        r = _decode(keys[e], bits, K, M)
        legs = 2*r - 1
        for term in range(1 << legs):
            y = x[e]
            sign = 1
            for i in range(legs):
                v = K[i] if i < r - 1 else M[i - r + 1]
                q = partner[v >> 2]
                if term >> i & 1:
                    if q < 0:
                        sign = 0
                        break
                    y *= -1j*s if i < r - 1 else 1j*s
                    v = 4*q + (v & 3)
                elif q >= 0:
                    y *= c
                sign *= _insert(K2, i, v) if i < r - 1 else _insert(M2, i - r + 1, v)
                if sign == 0:
                    break
            if sign == 0 or abs(y.real) + abs(y.imag) < floor:
                continue
            tab, val, n = _add(tab, val, n, _encode(K2, r - 1, M2, r, bits), sign*y)
    return tab, val, n


@njit(cache=True, nogil=True)
def _links_block(keys, x, partner, c, s, floor, bits):
    """The same as _links with a removal of the summed coefficients below floor. Returns the keys and the coefficients.

    Every site has at most one partner. Therefore, the products that are created from one product are those in which every leg is at one of the two sites of its link, and they have the same key after every site is replaced by the smaller
    one of its link (block). The products are sorted by this key, and the position of the legs is stored as the bits of an integer, with 1 for the larger site. Each leg is then rotated within the block. Two legs of K or of M with the same
    component at both sites of one link are not changed, since c^2 + s^2 = 1.
    """
    n, top = len(keys), 1
    block, where, val = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.complex128)
    K, M, K2, M2 = np.zeros(16, np.int64), np.zeros(16, np.int64), np.zeros(16, np.int64), np.zeros(16, np.int64)
    for e in range(n):
        r = _decode(keys[e], bits, K, M)
        top = max(top, r)
        sign, position = 1, 0
        for i in range(2*r - 1):
            v = K[i] if i < r - 1 else M[i - r + 1]
            q = partner[v >> 2]
            v = 2*(4*q + (v & 3)) + 1 if 0 <= q < v >> 2 else 2*v
            sign *= _insert(K2, i, v) if i < r - 1 else _insert(M2, i - r + 1, v)
        for i in range(r - 1):
            position = position << 1 | (K2[i] & 1)
            K2[i] >>= 1
        for i in range(r):
            position = position << 1 | (M2[i] & 1)
            M2[i] >>= 1
        block[e], where[e], val[e] = _encode(K2, r - 1, M2, r, bits), position, sign*x[e]
    order = np.argsort(block)
    size, m = max(1024, 2*n), 0
    keys2, x2 = np.empty(size, np.int64), np.empty(size, np.complex128)
    buf, used = np.zeros(1 << (2*top - 1), np.complex128), np.zeros(1 << (2*top - 1), np.int64)
    turn = np.zeros(2*top - 1, np.bool_)
    e = 0
    while e < n:
        first, key = e, block[order[e]]
        while e < n and block[order[e]] == key:
            buf[where[order[e]]] += val[order[e]]
            e += 1
        r = _decode(key, bits, K, M)
        legs = 2*r - 1
        for i in range(legs):
            a, j, end = (K, i, r - 1) if i < r - 1 else (M, i - r + 1, r)
            twice = (j > 0 and a[j - 1] == a[j]) or (j < end - 1 and a[j + 1] == a[j])
            turn[i] = partner[a[j] >> 2] >= 0 and not twice
        if e == first + 1:          # for one product only the elements that are not zero are computed
            used[0], count = where[order[first]], 1
            for i in range(legs):
                if turn[i]:
                    bit, g = 1 << (legs - 1 - i), -1j*s if i < r - 1 else 1j*s
                    for t in range(count):
                        y = buf[used[t]]
                        used[count + t] = used[t] ^ bit
                        buf[used[count + t]], buf[used[t]] = g*y, c*y
                    count *= 2
        else:
            count = 1 << legs
            for t in range(count):
                used[t] = t
            for i in range(legs):
                if turn[i]:
                    bit, g = 1 << (legs - 1 - i), -1j*s if i < r - 1 else 1j*s
                    for t in range(count):
                        if not t & bit:
                            y, z = buf[t], buf[t | bit]
                            buf[t], buf[t | bit] = c*y + g*z, g*y + c*z
        if m + count > size:
            size *= 2
            old, old_x = keys2, x2
            keys2, x2 = np.empty(size, np.int64), np.empty(size, np.complex128)
            keys2[:m], x2[:m] = old[:m], old_x[:m]
        for t in range(count):
            y, position = buf[used[t]], used[t]
            buf[position] = 0
            if y == 0 or abs(y.real) + abs(y.imag) < floor:
                continue
            sign = 1
            for i in range(legs):
                v = K[i] if i < r - 1 else M[i - r + 1]
                if position >> (legs - 1 - i) & 1:
                    v = 4*partner[v >> 2] + (v & 3)
                sign *= _insert(K2, i, v) if i < r - 1 else _insert(M2, i - r + 1, v)
            keys2[m], x2[m] = _encode(K2, r - 1, M2, r, bits), sign*y
            m += 1
    return keys2[:m].copy(), x2[:m].copy()


@njit(cache=True, nogil=True)
def _contract(tab, val, n, K, nk, M, nm, x, rho, floor, bits, K2, M2, work, use, second=False):
    """Add sum_{n >= 1} (-1)^(n+1) times all sets of n contracted pairs of the product x c^dag_K c_M. With second the product has the rank R + 2, and the factor is (-1)^n (n - 1)."""
    # the pair of each c^dag is stored in work, and nm denotes a c^dag without a contraction
    level = 0
    value = np.zeros(nk + 1, np.complex128)
    held = np.zeros(nk + 1, np.bool_)       # True if the c^dag has a contraction that is marked in use
    value[0] = -x
    for i in range(nk):
        work[i] = -1
    for j in range(nm):
        use[j] = False
    while level >= 0:
        if level == nk:
            pairs = 0
            for i in range(nk):
                pairs += work[i] < nm
            if pairs > second:
                a, b = 0, 0
                for i in range(nk):
                    if work[i] == nm:
                        K2[a] = K[i]
                        a += 1
                for j in range(nm):
                    if not use[j]:
                        M2[b] = M[j]
                        b += 1
                tab, val, n = _add(tab, val, n, _encode(K2, a, M2, b, bits), -(pairs - 1)*value[level] if second else value[level])
            level -= 1
            continue
        if held[level]:
            use[work[level]] = False
            held[level] = False
        work[level] += 1
        j = work[level]
        if j > nm:
            work[level] = -1
            level -= 1
            continue
        if j == nm:
            value[level + 1] = value[level]
        else:
            if use[j]:
                continue
            g = rho[K[level], M[j]]
            if g == 0:
                continue
            # c^dag_K[level] is moved to the right of the remaining c^dag, and c_M[j] to the left of the remaining c with a larger mode
            left, right = nk - 1 - level, 0
            for i in range(j + 1, nm):
                right += not use[i]
            y = -value[level]*g
            if (left + right) & 1:
                y = -y
            if abs(y.real) + abs(y.imag) < floor:
                continue
            use[j] = True
            held[level] = True
            value[level + 1] = y
        level += 1
    return tab, val, n


@njit(cache=True, nogil=True)
def _sites(key, bits, K, M, site, pat):
    """The sites of a product in increasing order and their patterns. Return their number and the rank."""
    r = _decode(key, bits, K, M)
    n_s = 0
    for i in range(2*r - 1):
        v = K[i] if i < r - 1 else M[i - r + 1]
        b = 1 << (v & 3) if i < r - 1 else 16 << (v & 3)
        q = 0
        while q < n_s and site[q] < v >> 2:
            q += 1
        if q == n_s or site[q] != v >> 2:
            for k in range(n_s, q, -1):
                site[k], pat[k] = site[k - 1], pat[k - 1]
            site[q], pat[q] = v >> 2, 0
            n_s += 1
        pat[q] |= b
    return n_s, r


@njit(inline="always", cache=True)
def _modes(site, pat, n_s, K, M):
    """The modes of a product from its sites and patterns. Return the numbers of modes in K and M."""
    nk, nm = 0, 0
    for i in range(n_s):
        for b in range(4):
            if pat[i] >> b & 1:
                K[nk] = 4*site[i] + b
                nk += 1
            if pat[i] >> b & 16:
                M[nm] = 4*site[i] + b
                nm += 1
    return nk, nm


@njit(cache=True, nogil=True)
def _exact_interaction(keys, x, start, pattern, coef, rank, floor, bits):
    """The interaction at all sites with the table of its exponential. Products above the rank do not contribute and are deleted."""
    tab, val = _new(len(keys))
    n = 0
    K, M, site, pat = np.zeros(20, np.int64), np.zeros(20, np.int64), np.zeros(20, np.int64), np.zeros(20, np.int64)
    new, pos = np.zeros(20, np.int64), np.zeros(20, np.int64)
    amp = np.zeros(20, np.complex128)
    for e in range(len(keys)):
        n_s, r = _sites(keys[e], bits, K, M, site, pat)
        amp[0] = x[e]*_order(pat, n_s)
        level = 0
        pos[0] = start[pat[0]] - 1
        while level >= 0:
            if level == n_s:
                nk, nm = _modes(site, new, n_s, K, M)
                if nm <= rank:
                    tab, val, n = _add(tab, val, n, _encode(K, nk, M, nm, bits), amp[level]*_order(new, n_s))
                level -= 1
                continue
            pos[level] += 1
            if pos[level] >= start[pat[level] + 1]:
                level -= 1
                continue
            y = amp[level]*coef[pos[level]]
            if abs(y.real) + abs(y.imag) < floor:
                continue
            new[level] = pattern[pos[level]]
            amp[level + 1] = y
            level += 1
            if level < n_s:
                pos[level] = start[pat[level]] - 1
    return tab, val, n


@njit(cache=True, nogil=True)
def _derivative(keys, x, start, pattern, coef, rank, field, rho, floor, bits, top, lost, skip=-1):
    """The derivative from the interaction at all sites except for the site skip. Products of rank + 1 and, for the three-body coupling, of rank + 2 are replaced by their contractions if field is True and deleted otherwise.

    Products above the rank top give zero on the preceding nucleons. lost contains the number and the weight of the deleted products of rank + 1 and of rank + 2 up to top."""
    tab, val = _new(len(keys))
    n = 0
    K, M, K2, M2 = np.zeros(20, np.int64), np.zeros(20, np.int64), np.zeros(20, np.int64), np.zeros(20, np.int64)
    site, pat, work = np.zeros(20, np.int64), np.zeros(20, np.int64), np.zeros(20, np.int64)
    use = np.zeros(20, np.bool_)
    for e in range(len(keys)):
        n_s, r = _sites(keys[e], bits, K, M, site, pat)
        x0 = x[e]*_order(pat, n_s)
        for i in range(n_s):
            if site[i] == skip:
                continue
            p = pat[i]
            for t in range(start[p], start[p + 1]):
                y = x0*coef[t]
                if abs(y.real) + abs(y.imag) < floor:
                    continue
                pat[i] = pattern[t]
                y *= _order(pat, n_s)
                nk, nm = _modes(site, pat, n_s, K, M)
                if nm <= rank:
                    tab, val, n = _add(tab, val, n, _encode(K, nk, M, nm, bits), y)
                elif nm <= top:
                    if field:
                        tab, val, n = _contract(tab, val, n, K, nk, M, nm, y, rho, floor, bits, K2, M2, work, use, nm == rank + 2)
                    else:
                        lost[2*(nm - rank - 1)] += 1
                        lost[2*(nm - rank - 1) + 1] += y.real**2 + y.imag**2
            pat[i] = p
    return tab, val, n


@njit(cache=True, nogil=True)
def _sum(keys, x, keys2, x2, h):
    """x + h x2 for two operators."""
    tab, val = _new(len(keys) + len(keys2))
    n = 0
    for i in range(len(keys)):
        tab, val, n = _add(tab, val, n, keys[i], x[i])
    for i in range(len(keys2)):
        tab, val, n = _add(tab, val, n, keys2[i], h*x2[i])
    return tab, val, n


@njit(inline="always", cache=True)
def _order(pat, n_s):
    """Sign between the product over the sites and the order with all c^dag at the left."""
    e, before = 0, 0
    for i in range(n_s):
        k, m = 0, 0
        for b in range(4):
            k += pat[i] >> b & 1
            m += pat[i] >> b & 16 != 0
        e += before*(k + m)
        before += m
    return -1 if e & 1 else 1


@njit(cache=True, nogil=True)
def _apply(states, y, n_s, keys_m, first, keys_k, x, rank, bits):
    """Apply an operator to a state with n_s nucleons. The terms are sorted by M, and first contains the range of each M in keys_m."""
    tab, val = _new(4*len(states))
    n = 0
    s, rest, sel, K = np.zeros(20, np.int64), np.zeros(20, np.int64), np.zeros(20, np.int64), np.zeros(20, np.int64)
    mask = (1 << bits) - 1
    for e in range(len(states)):
        key = states[e]
        for i in range(n_s - 1, -1, -1):
            s[i] = key & mask
            key >>= bits
        for r in range(1, min(rank, n_s) + 1):
            for i in range(r):
                sel[i] = i
            while True:
                m = np.int64(r)
                sign = 0
                for i in range(r):
                    m = m << bits | s[sel[i]]
                    sign += sel[i] - i
                lo, hi = 0, len(keys_m)
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if keys_m[mid] < m:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < len(keys_m) and keys_m[lo] == m:
                    for t in range(first[lo], first[lo + 1]):
                        q, a = 0, 0
                        for i in range(n_s):
                            if a < r and sel[a] == i:
                                a += 1
                            else:
                                rest[q] = s[i]
                                q += 1
                        k = keys_k[t]
                        ok = -1 if sign & 1 else 1
                        for i in range(r - 2, -1, -1):
                            K[i] = k & mask
                            k >>= bits
                        for i in range(r - 2, -1, -1):          # c^dag_K[r-2] acts first
                            ok *= _insert(rest, q, K[i])
                            if (q & 1):         # _insert counts the operators with a larger mode
                                ok = -ok
                            if ok == 0:
                                break
                            q += 1
                        if ok == 0:
                            continue
                        key2 = np.int64(0)
                        for i in range(q):
                            key2 = key2 << bits | rest[i]
                        tab, val, n = _add(tab, val, n, key2, ok*x[t]*y[e])
                i = r - 1
                while i >= 0 and sel[i] == n_s - r + i:
                    i -= 1
                if i < 0:
                    break
                sel[i] += 1
                for q in range(i + 1, r):
                    sel[q] = sel[q - 1] + 1
    return tab, val, n


def site_table(p, tau=None):
    """exp(i H tau) c^dag_K c_M exp(-i H tau) at one site in the 256 normal ordered products, as arrays (start, pattern, coefficient).

    Without tau the derivative i [H, c^dag_K c_M] is given.

    The pattern is K + 16 M with the bits of the components.
    """
    Z, c = np.diag([1.0, -1.0]), []
    for j in range(4):
        m = np.eye(1)
        for k in range(4):
            m = np.kron(m, Z if k < j else np.array([[0.0, 1], [0, 0]]) if k == j else np.eye(2))
        c.append(m)

    def product(cre, ann):
        m = np.eye(16)
        for j in cre:
            m = m @ c[j].T
        for j in ann:
            m = m @ c[j]
        return m

    H = sum(t.coef*(m if t.diagonal else m + m.T) for t in site_terms(p)[0] for m in [product(t.cre, t.ann[::-1])])
    B = np.array([product([j for j in range(4) if q >> j & 1], [j for j in range(3, -1, -1) if q >> j & 16]) for q in range(256)])
    if tau is None:
        new = 1j*(H @ B - B @ H)
    else:
        e, u = np.linalg.eigh(H)
        U = (u*np.exp(-1j*e*tau)) @ u.T
        new = U.conj().T @ B @ U
    T = np.linalg.solve(B.reshape(256, -1).T, new.reshape(256, -1).T).T
    T[np.abs(T) < 1e-13*np.abs(T).max()] = 0
    rows, cols = np.nonzero(T)
    return np.searchsorted(rows, np.arange(257)), cols.astype(np.int64), T[rows, cols]


class SparseOperators:
    """The operators c_{modes[0]}(t), c_{modes[1]}(t), ... with the largest rank and the cutoff delta. links is "hash" or "block", and threads is the number of threads (see above)."""

    def __init__(self, p, modes, dt, rank=3, field="separate", delta=0.0, floor=0.01, max_terms=None, links="block", threads=1):
        if links not in LINKS:
            raise ValueError(f"links has to be one of {LINKS}")
        if rank < 1 or field not in FIELDS:
            raise ValueError(f"rank has to be positive, and field one of {FIELDS}")
        self.p, self.modes, self.dt, self.field, self.delta, self.max_terms = p, list(modes), dt, field, delta, max_terms
        self.bits = max(1, (p.n_modes - 1).bit_length())
        if (2*rank - 1)*self.bits + 3 > 63 or (len(self.modes))*self.bits > 62:
            raise ValueError("a product does not fit into 63 bits")
        self.ranks = [min(rank, j + 1) for j in range(len(self.modes))]     # larger ranks give zero on the preceding nucleons
        self.use_field = [field != "vacuum" and j >= rank for j in range(len(self.modes))]
        self.fallbacks = 0
        self.floor, self.links = floor*delta, links
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self.exact = [j < rank for j in range(len(self.modes))]
        self.table, self.generator = site_table(p, dt), site_table(p)
        self.partners = self._partners()
        self.angle = p.hopping*dt/2
        self.ops = [(np.array([(1 << self.bits) | m], np.int64), np.ones(1, complex)) for m in self.modes]
        self.steps, self.record = 0, np.zeros(2)
        self.lost = np.zeros((len(self.modes), 4))          # products of rank R + 1 and R + 2 that are deleted without a field: number and weight in all derivatives

    def _partners(self):
        L, out = self.p.L, []
        s = np.indices((L,)*3).reshape(3, -1)
        for i in range(3):
            for g in range(2 + L % 2):
                group = np.where((L % 2 == 1) & (s[i] == L - 1), 2, s[i] % 2)
                before = (s[i] - 1) % L
                group_before = np.where((L % 2 == 1) & (before == L - 1), 2, before % 2)
                q = np.full(L**3, -1)
                for use, shift in ((group == g, 1), (group_before == g, -1)):
                    t = s.copy()
                    t[i] = (t[i] + shift) % L
                    q[use] = ((t[0]*L + t[1])*L + t[2])[use]
                out.append(q.astype(np.int64))
        return out

    @property
    def counts(self):
        """Number of stored products of each rank for every operator."""
        return [[int(np.sum(k >> (2*r - 1)*self.bits == r)) for r in range(1, top + 1)] for (k, _), top in zip(self.ops, self.ranks)]

    def _orbital(self, op):
        """The normalized coefficients of rank one as a vector of all modes."""
        k, x = op
        out, use = np.zeros(self.p.n_modes, complex), k >> self.bits == 1
        out[k[use] - (1 << self.bits)] = x[use]
        return out/np.linalg.norm(out)

    def _kinetic(self, op, order):
        for q in order:
            args = (*op, q, np.cos(self.angle), np.sin(self.angle), self.floor, self.bits)
            op = _links_block(*args) if self.links == "block" else self._list(_links(*args))
        return op

    @staticmethod
    def _list(table):
        return _collect(*table, 0.0, np.zeros(2))

    def _map(self, f, *items):
        """The list of f for all operators, computed by the threads."""
        return list((self.pool.map if self.pool else map)(f, *items))

    def _rhs(self, ops):
        """The derivatives of the operators that are truncated. The rank one of the others does not change by the interaction."""
        rho, orbitals, densities = np.zeros((self.p.n_modes,)*2, complex), [], []
        for j, op in enumerate(ops):
            densities.append(None if self.exact[j] else self._density(rho, orbitals))
            if self.field != "vacuum" and j < len(ops) - 1:
                phi = self._orbital(op)
                rho = rho + np.outer(phi, phi.conj())
                orbitals.append(phi)

        def one(j):
            if self.exact[j]:
                return None
            return self._list(_derivative(*ops[j], *self.generator, self.ranks[j], self.use_field[j], densities[j], self.floor/self.dt, self.bits, j + 1, self.lost[j]))
        return self._map(one, range(len(ops)))

    def _density(self, rho, orbitals):
        """The density in the replacement of the removed products for the operator after those with the given orbitals.

        separate    rho, the density of the orbitals of the preceding operators
        source      the density of the modes of the source of the preceding operators, which does not depend on the time
        transition  Phi (E^T Phi)^-1 E^T for the orbitals Phi and the modes E of the sink, which are those of the source. This is the density between the bra of the preceding operators and the ket of the sink if both
                    are determinants. If the smallest singular value of E^T Phi is below SINGULAR, the density of the orbitals is used, and the number of these cases is counted in fallbacks.
        """
        if self.field in ("vacuum", "separate") or not orbitals:
            return rho
        sink = self.modes[:len(orbitals)]
        out = np.zeros_like(rho)
        if self.field == "source":
            out[sink, sink] = 1
            return out
        Phi = np.array(orbitals).T
        overlap = Phi[sink]
        if np.linalg.svd(overlap, compute_uv=False)[-1] < SINGULAR:
            self.fallbacks += 1
            return rho
        out[:, sink] = Phi @ np.linalg.inv(overlap)
        return out

    def _interact(self, ops):
        def add(a, b, h):
            return self._map(lambda x, y: x if y is None else self._list(_sum(*x, *y, h)), a, b)

        if not all(self.exact):
            h = self.dt
            k1 = self._rhs(ops)
            k2 = self._rhs(add(ops, k1, h/2))
            k3 = self._rhs(add(ops, k2, h/2))
            k4 = self._rhs(add(ops, k3, h))
            for k, w in ((k1, h/6), (k2, h/3), (k3, h/3), (k4, h/6)):
                ops = add(ops, k, w)
        return self._map(lambda op, r, e: self._list(_exact_interaction(*op, *self.table, r, self.floor, self.bits)) if e else op, ops, self.ranks, self.exact)

    def step(self):
        ops = self._interact(self._map(lambda op: self._kinetic(op, self.partners), self.ops))
        new = []
        for op in self._map(lambda op: self._kinetic(op, self.partners[::-1]), ops):
            use = np.abs(op[1]) >= self.delta
            self.record += [np.sum(~use), np.sum(np.abs(op[1][~use])**2)]
            new.append((op[0][use], op[1][use]))
            if self.max_terms is not None and use.sum() > self.max_terms:
                raise RowBudgetExceeded(int(use.sum()), self.max_terms, self.steps)
        self.ops = new
        self.steps += 1

    def vacuum_element(self, modes):
        """<0| X_1 ... X_A c^dag_{m_1} c^dag_{m_2} ... |0> for increasing modes m."""
        if list(modes) != sorted(modes) or len(modes) != len(self.modes):
            raise ValueError("one increasing mode for each operator is required")
        key = 0
        for m in modes:
            key = key << self.bits | m
        states, y = np.array([key], np.int64), np.ones(1, complex)
        for j in range(len(self.modes) - 1, -1, -1):
            k, x = self.ops[j]
            r = np.zeros(len(k), np.int64)
            for q in range(1, self.ranks[j] + 1):
                r[k >> (2*q - 1)*self.bits == q] = q
            m = (r << r*self.bits) | (k & ((1 << r*self.bits) - 1))
            c = (k >> r*self.bits) & ((1 << (r - 1)*self.bits) - 1)
            by = np.argsort(m, kind="stable")
            keys_m, first = np.unique(m[by], return_index=True)
            states, y = _collect(*_apply(states, y, j + 1, keys_m, np.append(first, len(m)), c[by], x[by], self.ranks[j], self.bits), 0.0, np.zeros(2))
        # the energy 6 t of each nucleon, which is not contained in the links
        return complex(y.sum())*np.exp(-6j*len(self.modes)*self.p.hopping*self.dt*self.steps)
