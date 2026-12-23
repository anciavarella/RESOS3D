"""Majorana propagation of O(t) with a dictionary (Section VI of the note).

The operator is a dictionary from a monomial to its complex coefficient. A monomial is stored as a
Python integer in which bit k is set if the Majorana index k is contained, which is equivalent to the
sorted tuple of indices used in majorana.py. Every rotation scans all stored monomials. This engine is
the reference for the fast engine and provides the statistics of the rows. No pruning that uses
the vacuum is applied.
"""
import math
import time
from typing import NamedTuple

import numpy as np

from .majorana import _phase_exponent, expand, vacuum_state_value
from .records import (PropagationStopped, RowBudgetExceeded, TimeBudgetExceeded,
                      TruncationRecord)


def to_mask(A):
    """Integer with the bits of the index set A."""
    m = 0
    for x in A:
        m |= 1 << x
    return m


def to_tuple(mask):
    """Sorted tuple of the indices of a monomial."""
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return tuple(out)


class Generator(NamedTuple):
    """One rotation exp(-i theta Gamma_Q) for |Q| = 2, 4, or 6."""
    mask: int
    below: int      # the parity of the overlap with this mask is the parity of inv(Q, A)
    quartic: bool
    cos: float      # cos(2 theta)
    sin: float      # sin(2 theta)


def make_generator(Q, theta):
    below = 0
    for q in Q:
        below ^= (1 << q) - 1
    if len(Q) not in (2, 4, 6):
        raise ValueError("only generators with 2, 4, or 6 indices occur")
    return Generator(to_mask(Q), below, len(Q) == 4, math.cos(2*theta), math.sin(2*theta))


def partner_sign(g, A, B):
    """Sign s of Eq. (rotation) for the monomial A with the partner B.

    The factor i^(e+1) is real, where e contains the phases in the definition of the three monomials.
    """
    e = _phase_exponent(g.mask.bit_count()) + _phase_exponent(A.bit_count()) - _phase_exponent(B.bit_count())
    sign = 1 if (e + 1) % 4 == 0 else -1
    return -sign if (A & g.below).bit_count() & 1 else sign


def rotate(op, g):
    """Apply R^dag O R in place. Return the numbers of anticommuting and of new monomials."""
    Q, c, s = g.mask, g.cos, g.sin
    anti = [A for A in op if (A & Q).bit_count() & 1]
    n_old = len(op)
    low = Q & -Q
    for A in anti:
        B = A ^ Q
        x = op[A]
        y = op.get(B)
        if y is None:
            op[A] = c*x
            op[B] = partner_sign(g, A, B)*s*x
        elif A & low:       # one member of each stored pair contains the lowest index of Q
            t = partner_sign(g, A, B)*s
            op[A] = c*x - t*y       # the partner has the opposite sign
            op[B] = c*y + t*x
    return len(anti), len(op) - n_old


def truncate(op, delta, k_max, record):
    """Remove the monomials below the cutoff, and then those longer than k_max."""
    if delta > 0:
        for A in [A for A, x in op.items() if abs(x) < delta]:
            record.remove("delta", abs(op.pop(A)))
    if k_max is not None:
        for A in [A for A in op if A.bit_count() > k_max]:
            record.remove("length", abs(op.pop(A)))


def normalized_source(source):
    """The source divided by its norm, so that C(0) = 1, and the norm."""
    norm = math.sqrt(sum(x*x for x in source.values()))
    return {k: x/norm for k, x in source.items()}, norm


def initial_operator(source):
    """O for the source O^dag = sum s c^dag_{m_1} c^dag_{m_2} ... with real coefficients s."""
    out = {}
    for modes, s in source.items():
        expand(s, [], list(modes[::-1]), out)
    return {to_mask(A): x for A, x in out.items() if x != 0}


class Readout:
    """sum_A o_A <0| Gamma_A O^dag |0> (Eq. readout) for a source O^dag.

    Only monomials with exactly A singly occupied modes contribute, where A is the number of nucleons. Each doubly
    occupied mode gives the factor -1 if A is even and +1 if A is odd, so the value for the single indices is
    stored and used again.
    """

    def __init__(self, source, n_modes):
        self.source = source
        self.A = len(next(iter(source)))
        self.even = sum(1 << 2*j for j in range(n_modes))
        self.values = {}

    def singles(self, A):
        """Mask of the first index of every singly occupied mode."""
        return (A ^ (A >> 1)) & self.even

    def _value(self, A):
        single = to_tuple(A)
        modes = tuple(x//2 for x in single)
        s = self.source.get(modes, 0.0)
        return s*vacuum_state_value(single, modes) if s else 0.0

    def __call__(self, op):
        total = 0j
        for A, x in op.items():
            s = self.singles(A)
            if s.bit_count() != self.A:
                continue
            pair = A & (s | s << 1)
            v = self.values.get(pair)
            if v is None:
                v = self.values[pair] = self._value(pair)
            if v:
                total += -v*x if self.A % 2 == 0 and (A.bit_count() - self.A) & 2 else v*x
        return total


def compile_step(step):
    """The factors of a Trotter step as lists of generators, in the order of their application.

    With U = R_1 R_2 ... the operator is mapped to ... R_2^dag R_1^dag O R_1 R_2 ..., so the first
    factor is applied first. The constants of the factors cancel in U^dag O U.
    """
    return [[make_generator(Q, h*tau) for Q, h in f.rotations] for f, tau in step.factors]


def propagate(factors, source, n_modes, n_steps, delta=0.0, k_max=None, max_rows=None,
              max_seconds=None, cut="factor", sinks=None, monitor=None, after_step=None):
    """Correlators <0| O(t) O'^dag |0> for t = 0, dt, ..., n_steps dt, and the truncation record.

    factors   result of compile_step
    source    dictionary of O^dag, which also defines O(0)
    cut       "factor" applies the truncation after every Trotter factor, and "rotation" after every
              rotation that changes a monomial. Within a factor the number of rows is not limited
              by the truncation in the first case
    delta     cutoff in the units of the coefficients. The source is normalized by the caller if a
              relative cutoff is intended (normalized_source)
    sinks     list of the sources O'^dag of the readout. The default is the source itself
    monitor   function monitor(step, factor, generator, op, n_anti, n_new) called after every rotation
    after_step  function after_step(steps, op, record) called after every step
    max_rows, max_seconds  budgets. If one is exceeded, an exception with the partial result is raised

    The correlator has one row per time and one column per sink.
    """
    if cut not in ("factor", "rotation"):
        raise ValueError("cut has to be 'factor' or 'rotation'")
    record = TruncationRecord()
    start = time.perf_counter()
    op = initial_operator(source)
    readouts = [Readout(s, n_modes) for s in (sinks or [source])]
    out = [[r(op) for r in readouts]]
    record.peak_rows = len(op)

    def one_step(k):
        for i, factor in enumerate(factors):
            for g in factor:
                n_anti, n_new = rotate(op, g)
                record.peak_rows = max(record.peak_rows, len(op))
                if max_rows is not None and len(op) > max_rows:
                    raise RowBudgetExceeded(len(op), max_rows, k)
                if monitor is not None:
                    monitor(k, i, g, op, n_anti, n_new)
                if cut == "rotation" and n_anti:
                    truncate(op, delta, k_max, record)
            if cut == "factor":
                truncate(op, delta, k_max, record)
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
        out.append([r(op) for r in readouts])
        if after_step is not None:
            after_step(k + 1, op, record)
    return finish()
