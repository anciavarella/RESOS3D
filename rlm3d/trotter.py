"""Factors and rotations of one symmetric second-order Trotter step.

Every factor is the exponential of a sum of Hermitian fermion terms whose Majorana monomials commute
with each other. Therefore, a factor is an exact product of rotations, conserves the particle
number, and leaves the vacuum invariant. Two forms are provided.

grouped   The fermion terms that commute and share monomials are placed in one factor, and equal
          monomials of a factor are merged into one rotation. This is the settled form and the
          default.
fermion   Each Hermitian fermion term is one factor. This form is kept as a check.

The two forms give the same unitary operator if the fermion terms are applied in the order of the
groups.
"""
from typing import NamedTuple

from .hamiltonian import one_body_terms, two_body_terms
from .majorana import merge_terms

FORMS = ("fermion", "grouped")


class Factor(NamedTuple):
    """One factor exp(-i tau sum terms) = exp(-i tau const) prod_Q exp(-i tau h_Q Gamma_Q)."""
    terms: tuple        # Hermitian fermion terms
    const: float        # coefficient of the identity
    rotations: tuple    # pairs (Q, h_Q)


class Step(NamedTuple):
    """One Trotter step as the ordered list of pairs (factor, time of the factor)."""
    factors: list

    def rotations(self):
        """Ordered pairs (Q, theta) of the rotations exp(-i theta Gamma_Q)."""
        return [(Q, h*tau) for f, tau in self.factors for Q, h in f.rotations]

    def phase(self):
        """Sum of const times time. The step is exp(-i phase) times the product of the rotations."""
        return sum(f.const*tau for f, tau in self.factors)


def make_factor(terms):
    merged = merge_terms(terms)
    const = merged.pop((), 0.0)
    return Factor(tuple(terms), const, tuple(sorted(merged.items())))


def group_key(term):
    """Label of the commuting group of a two-body term.

    Terms on four distinct modes are labeled by the set of the modes. The at most three terms with
    the same set are sums of the same 8 monomials, which commute. A term with one shared mode b is
    n_b times a hopping term, and the terms with the same hopping term and different b commute. The
    terms n_a n_b all commute. A three-body term is one group, unless it is a product of densities.
    """
    if term.diagonal:
        return ("density",)
    if len(term.cre) == 3:
        return ("three", term.cre, term.ann)
    shared = set(term.cre) & set(term.ann)
    support = tuple(sorted(set(term.cre) | set(term.ann)))
    if shared:
        return ("hop",) + tuple(j for j in support if j not in shared)
    return ("pair",) + support


def two_body_groups(terms, form="grouped"):
    """Lists of the fermion terms of each factor of H_2, in the order of the factors.

    The groups are in the order of their first appearance. The monomials are not computed, so this
    list is also used for the exact reference at sizes for which the expansion is slow.
    """
    if form not in FORMS:
        raise ValueError(f"form has to be one of {FORMS}")
    groups = {}
    for t in terms:
        groups.setdefault(group_key(t), []).append(t)
    if form == "grouped":
        return list(groups.values())
    return [[t] for g in groups.values() for t in g]


def two_body_factors(terms, form="grouped"):
    """Factors of H_2 with their rotations."""
    return [make_factor(g) for g in two_body_groups(terms, form)]


def symmetric_order(h1, h2, dt):
    """Pairs (factor, time) of the symmetric step for the factors h1 of H_1 and h2 of H_2.

    The factors of H_2 are applied for dt/2 in one order and for dt/2 in the opposite order, with
    the two adjacent copies of the last factor combined.
    """
    half = [(f, dt/2) for f in h1] + [(f, dt/2) for f in h2[:-1]]
    middle = [(h2[-1], dt)] if h2 else []
    return half + middle + half[::-1]


def trotter_terms(p, dt, form="grouped"):
    """The symmetric step as pairs (list of fermion terms, time), without the Majorana form."""
    return symmetric_order([[t] for t in one_body_terms(p)],
                           two_body_groups(two_body_terms(p), form), dt)


def trotter_step(p, dt, form="grouped"):
    """Symmetric step exp(-i H_1 dt/2) exp(-i H_2 dt) exp(-i H_1 dt/2) (Eq. trotter).

    H_1 contains the one-body terms. The quadratic monomials from normal ordering remain in the
    two-body factors, since a two-body factor would otherwise change the vacuum by a phase.
    """
    return Step(symmetric_order([make_factor([t]) for t in one_body_terms(p)],
                                two_body_factors(two_body_terms(p), form), dt))
