"""Propagation of O(t) in the products of {1, c, c^dag, c^dag c} (Appendix A of the note).

A product is stored as an integer. Bit j is set if the operator on mode j contains c_j, and bit
j + n_modes is set if it contains c^dag_j. Both bits together stand for n_j = c^dag_j c_j. The modes
are multiplied in increasing order. A step is a sequence of exponentials of single Hermitian
fermion terms, which conserve the particle number and leave the vacuum invariant.
"""
import math
import time
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .records import (PropagationStopped, RowBudgetExceeded, TimeBudgetExceeded,
                      TruncationRecord)

LOCAL = (np.eye(2), np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [1.0, 0.0]]),
         np.diag([0.0, 1.0]))       # 1, c, c^dag, c^dag c for the states (empty, filled)
Z = np.diag([1.0, -1.0])


def _local_products(m):
    """Matrices of the 4^m products on m modes. The code of a product is sum_j o_j 4^j."""
    out = []
    for code in range(4**m):
        ops = [code >> 2*j & 3 for j in range(m)]
        odd = [o in (1, 2) for o in ops]
        M = np.eye(1)
        for j, o in enumerate(ops):
            # Jordan-Wigner form with the sign strings of the odd operators on the later modes
            X = LOCAL[o] @ (Z if sum(odd[j + 1:]) % 2 else np.eye(2))
            M = np.kron(M, X)
        out.append(M)
    return np.array(out)


@lru_cache(maxsize=None)
def local_action(m, cre, ann):
    """The matrices of Eq. (KXK) in the basis of the products on the m modes of the term.

    cre and ann are positions within the sorted modes. Each entry of the result is (code, list of
    (new code, coefficients)), where the coefficients multiply the functions of theta returned by
    angle_functions.
    """
    X = _local_products(m)
    c = [X[4**j] for j in range(m)]
    K = np.eye(2**m)
    for j in cre:
        K = K @ c[j].T
    for j in ann[::-1]:
        K = K @ c[j]
    if cre != ann:
        K = K + K.T
    P = K @ K
    diagonal = cre == ann
    images = np.empty((6 if not diagonal else 4, 4**m, 2**m, 2**m))
    images[0] = X
    if diagonal:                                    # e^{-i theta K} = 1 + z K with a projector K
        images[1], images[2], images[3] = X @ K, K @ X, K @ X @ K
    else:
        images[1], images[2] = P @ X + X @ P, P @ X @ P
        images[3], images[4] = K @ X @ K, K @ X - X @ K
        images[5] = K @ X @ P - P @ X @ K
    inverse = np.linalg.inv(X.reshape(4**m, -1).T)
    coef = np.einsum('ij,kcj->kci', inverse, images.reshape(len(images), 4**m, -1))
    assert np.abs(coef - np.rint(coef)).max() < 1e-9
    coef = np.rint(coef)
    return [[(new, coef[:, code, new]) for new in range(4**m) if coef[:, code, new].any()]
            for code in range(4**m)]


def angle_functions(theta, diagonal):
    """Functions of theta that multiply the matrices of local_action."""
    if diagonal:
        z = complex(math.cos(theta) - 1, -math.sin(theta))
        return np.array([1, z, z.conjugate(), abs(z)**2])
    c, s = math.cos(theta), math.sin(theta)
    return np.array([1, c - 1, (c - 1)**2, s**2, 1j*s, 1j*s*(c - 1)])


class TermAction(NamedTuple):
    """Action of one exponential of a fermion term."""
    support: int        # bits of c_j and c^dag_j for all modes of the term
    table: dict         # bits on the support -> list of (new bits, mask of the sign, coefficient)


@lru_cache(maxsize=None)
def _entries(m, cre, ann):
    """The entries of local_action as arrays (code, new code, coefficients), with the first entry of every code."""
    action = local_action(m, cre, ann)
    old = [code for code, images in enumerate(action) for _ in images]
    new = [k for images in action for k, _ in images]
    return old, new, np.array([x for images in action for _, x in images]), np.cumsum([0] + [len(x) for x in action]).tolist()


@lru_cache(maxsize=None)
def _coefficients(m, cre, ann, theta):
    """The coefficients of _entries at the angle theta, and the codes that are changed."""
    old, new, coef, start = _entries(m, cre, ann)
    y = (coef @ angle_functions(theta, cre == ann)).tolist()
    changed = [c for c in range(4**m) if start[c + 1] - start[c] != 1 or new[start[c]] != c or y[start[c]] != 1]
    return y, changed


def _mode_bits(modes, n_modes):
    """Bits of every local code on the given modes, and the mask of the modes below its odd operators."""
    bits, odd = [0], [0]
    for j in modes[::-1]:           # the first mode is the last digit of the code
        b = (0, 1 << j, 1 << j + n_modes, 1 << j | 1 << j + n_modes)
        x = (0, (1 << j) - 1, (1 << j) - 1, 0)
        bits, odd = [u | v for u in bits for v in b], [u ^ v for u in odd for v in x]
    return bits, odd


def _masks(modes, n_modes, cre, ann):
    """New bits and masks of the sign for the entries of _entries, and the bits of all codes."""
    old, new, _, _ = _entries(len(modes), cre, ann)
    bits, odd = _mode_bits(modes, n_modes)
    others = ~sum(1 << j for j in modes) & (1 << n_modes) - 1
    return [bits[k] for k in new], [(odd[c] ^ odd[k]) & others for c, k in zip(old, new)], bits


def compile_term(term, tau, n_modes):
    """Map of the products under exp(-i tau h) for the Hermitian term h.

    The entries for the positions of the modes and the coefficients at each angle are stored and used again.
    """
    modes = tuple(sorted(set(term.cre + term.ann)))
    pos = {j: k for k, j in enumerate(modes)}
    cre, ann = tuple(pos[j] for j in term.cre), tuple(pos[j] for j in term.ann)
    start = _entries(len(modes), cre, ann)[3]
    y, changed = _coefficients(len(modes), cre, ann, term.coef*tau)
    new, masks, bits = _masks(modes, n_modes, cre, ann)
    entries = list(zip(new, masks, y))
    return TermAction(bits[-1], {bits[c]: entries[start[c]:start[c + 1]] for c in changed})


def compile_step(factors, n_modes):
    """The Trotter step, given as pairs (list of terms, time) by trotter_terms, in this basis.

    The symmetric step contains most terms twice with the same time, and these terms share one table.
    """
    tables = {}

    def table(t, tau):
        key = (t.cre, t.ann, t.coef*tau)
        if key not in tables:
            tables[key] = compile_term(t, tau, n_modes)
        return tables[key]
    return [[table(t, tau) for t in terms] for terms, tau in factors]


def apply_term(op, action, n_modes, r_max=None):
    """Apply U^dag O U in place. Return the number of products that are changed.

    Products with more than r_max operators c are not created. A factor conserves the particle number and leaves the vacuum
    invariant, so that no product is mapped to products with fewer operators c. Therefore, the coefficients of the products with at most r_max
    operators c are exact.
    """
    support, table = action
    changed = [k for k in op if k & support and k & support in table]
    taken = [(k, op.pop(k)) for k in changed]
    low = (1 << n_modes) - 1
    for k, x in taken:
        inside = k & support
        outside = k ^ inside
        odd = outside ^ outside >> n_modes
        room = None if r_max is None else r_max - (outside & low).bit_count()
        for new, mask, y in table[inside]:
            if room is not None and (new & low).bit_count() > room:
                continue
            key = outside | new
            y = -x*y if (odd & mask).bit_count() & 1 else x*y
            if key in op:
                op[key] += y
            else:
                op[key] = y
    return len(changed)


def width(key, n_modes):
    """Number of modes with an operator other than the identity."""
    return ((key | key >> n_modes) & (1 << n_modes) - 1).bit_count()


def truncate(op, delta, w_max, n_modes, record):
    """Remove the products below the cutoff, and then those on more than w_max modes."""
    if delta > 0:
        for k in [k for k, x in op.items() if abs(x) < delta]:
            record.remove("delta", abs(op.pop(k)))
    if w_max is not None:
        for k in [k for k in op if width(k, n_modes) > w_max]:
            record.remove("length", abs(op.pop(k)))


def initial_operator(source):
    """O for the source O^dag = sum s_ab c^dag_a c^dag_b with a < b and real s_ab."""
    return {1 << a | 1 << b: -complex(s) for (a, b), s in source.items() if s}


def readout(op, source):
    """<0| O O'^dag |0>. Only the products of two annihilation operators contribute."""
    return sum((-s*op.get(1 << a | 1 << b, 0) for (a, b), s in source.items()), 0j)


def propagate(factors, source, n_modes, n_steps, delta=0.0, w_max=None, max_rows=None,
              max_seconds=None, cut="factor", sinks=None, after_step=None):
    """Correlators and truncation record, with the arguments of prop_dict.propagate.

    factors is the result of compile_step of this module. The record counts the products removed by
    w_max under the name "length". With cut="term" the truncation follows every fermion term.
    """
    if cut not in ("factor", "term"):
        raise ValueError("cut has to be 'factor' or 'term'")
    record = TruncationRecord()
    start = time.perf_counter()
    op = initial_operator(source)
    sinks = sinks or [source]
    out = [[readout(op, s) for s in sinks]]
    record.peak_rows = len(op)

    def one_step(k):
        for factor in factors:
            for action in factor:
                n = apply_term(op, action, n_modes)
                record.peak_rows = max(record.peak_rows, len(op))
                if max_rows is not None and len(op) > max_rows:
                    raise RowBudgetExceeded(len(op), max_rows, k)
                if cut == "term" and n:
                    truncate(op, delta, w_max, n_modes, record)
            if cut == "factor":
                truncate(op, delta, w_max, n_modes, record)
            if max_seconds is not None and time.perf_counter() - start > max_seconds:
                raise TimeBudgetExceeded(f"{max_seconds} seconds were exceeded in step {k}")

    def finish():
        record.final_rows = len(op)
        record.wall_time = time.perf_counter() - start
        return np.array(out), record

    for k in range(n_steps):
        try:
            one_step(k)
        except PropagationStopped as stop:
            stop.out, stop.record = finish()
            raise
        out.append([readout(op, s) for s in sinks])
        if after_step is not None:
            after_step(k + 1, op, record)
    return finish()
