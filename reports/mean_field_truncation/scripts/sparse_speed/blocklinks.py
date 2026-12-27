"""Prototype: one group of links as a block-diagonal map, with a sort by the block in place of a hash table."""
import numpy as np
from numba import njit
from rlm3d.separate_sparse import _decode, _encode


@njit(cache=True)
def _sort_sign(a, n):
    """Insertion sort of a[:n], returns the parity sign."""
    sgn = 1
    for i in range(1, n):
        v = a[i]
        q = i
        while q > 0 and a[q - 1] > v:
            a[q] = a[q - 1]
            q -= 1
            sgn = -sgn
        a[q] = v
    return sgn


@njit(cache=True)
def links_block(keys, x, partner, c, s, floor, bits):
    n = len(keys)
    bkey = np.empty(n, np.int64)
    idx = np.empty(n, np.int8)
    val = np.empty(n, np.complex128)
    K, M = np.zeros(16, np.int64), np.zeros(16, np.int64)
    Kc, Mc = np.zeros(16, np.int64), np.zeros(16, np.int64)
    for e in range(n):
        r = _decode(keys[e], bits, K, M)
        # canonical modes: the site is replaced by the smaller site of its link
        sgn = 1
        b = 0
        for part in range(2):
            src = K if part == 0 else M
            dst = Kc if part == 0 else Mc
            m = r - 1 if part == 0 else r
            for i in range(m):
                v = src[i]
                q = partner[v >> 2]
                st = v >> 2
                hi = 0
                if q >= 0 and q < st:
                    hi = 1
                    v = 4*q + (v & 3)
                dst[i] = 2*v + hi          # sort by the canonical mode and then by the site
            sgn *= _sort_sign(dst, m)
            for i in range(m):
                b = b << 1 | (dst[i] & 1)
                dst[i] >>= 1
        bkey[e] = _encode_dup(Kc, r - 1, Mc, r, bits)
        idx[e] = b
        val[e] = sgn*x[e]
    order = np.argsort(bkey)
    cap = max(1024, 2*n)
    okeys, ox = np.empty(cap, np.int64), np.empty(cap, np.complex128)
    m_out = 0
    buf = np.zeros(32, np.complex128)
    act = np.zeros(8, np.int64)
    K2, M2 = np.zeros(16, np.int64), np.zeros(16, np.int64)
    e = 0
    while e < n:
        f = e
        key = bkey[order[e]]
        while f < n and bkey[order[f]] == key:
            buf[idx[order[f]]] += val[order[f]]
            f += 1
        r = _decode(key, bits, Kc, Mc)
        legs = 2*r - 1
        # the legs that rotate: a partner exists and the canonical mode is not occupied twice
        nact = 0
        fixed = 0           # the bits of the legs that are on the larger site and do not rotate
        for i in range(legs):
            v = Kc[i] if i < r - 1 else Mc[i - r + 1]
            lo, hi = (0, r - 1) if i < r - 1 else (r - 1, legs)
            twice = False
            first = True
            for j in range(lo, hi):
                w = Kc[j] if j < r - 1 else Mc[j - r + 1]
                if j != i and w == v:
                    twice = True
                    first = j > i
            bit = legs - 1 - i
            if partner[v >> 2] < 0:
                act[i] = 0
            elif twice:
                act[i] = 0
                if not first:
                    fixed |= 1 << bit
            else:
                act[i] = 1
                nact += 1
        for i in range(legs):
            if not act[i]:
                continue
            bit = 1 << (legs - 1 - i)
            a = (-1j*s) if i < r - 1 else (1j*s)
            for t in range(1 << legs):
                if t & bit:
                    continue
                u, w = buf[t], buf[t | bit]
                buf[t] = c*u + a*w
                buf[t | bit] = a*u + c*w
        for t in range(1 << legs):
            y = buf[t]
            buf[t] = 0
            if abs(y.real) + abs(y.imag) <= floor:
                continue
            sgn = 1
            for i in range(legs):
                v = Kc[i] if i < r - 1 else Mc[i - r + 1]
                if t >> (legs - 1 - i) & 1:
                    v = 4*partner[v >> 2] + (v & 3)
                if i < r - 1:
                    K2[i] = v
                else:
                    M2[i - r + 1] = v
            sgn = _sort_sign(K2, r - 1)*_sort_sign(M2, r)
            if m_out == cap:
                cap *= 2
                k3, x3 = np.empty(cap, np.int64), np.empty(cap, np.complex128)
                k3[:m_out] = okeys[:m_out]
                x3[:m_out] = ox[:m_out]
                okeys, ox = k3, x3
            okeys[m_out] = _encode(K2, r - 1, M2, r, bits)
            ox[m_out] = sgn*y
            m_out += 1
        e = f
    return okeys[:m_out].copy(), ox[:m_out].copy()


@njit(inline="always", cache=True)
def _encode_dup(K, nk, M, nm, bits):
    key = np.int64(nm)
    for i in range(nk):
        key = key << bits | K[i]
    for i in range(nm):
        key = key << bits | M[i]
    return key
