"""Exactness and symmetries of the Trotter factors."""
import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.hamiltonian import FermionTerm, hamiltonian_terms, two_body_terms
from rlm3d.majorana import commutes, majorana_form, vacuum_value
from rlm3d.trotter import FORMS, group_key, make_factor, trotter_step, two_body_factors
from .helpers import Fock, max_abs


def params(l_max, n_r, omega=4.0):
    return Params(a=0.5, n_r=n_r, l_max=l_max, omega=omega, c_s=-250.0, c_t=80.0)


_FOCK = {}


def fock_space(n):
    return _FOCK.setdefault(n, Fock(n))


def rotation_product(F, factor, tau):
    U = np.exp(-1j*factor.const*tau)*F.one
    for Q, h in factor.rotations:
        U = U @ (np.cos(h*tau)*F.one - 1j*np.sin(h*tau)*F.monomial(Q))
    return U


def exponential(F, H, tau):
    """exp(-i tau H) from the Taylor series with scaling and squaring."""
    X = -1j*tau*H
    squarings = max(0, int(np.ceil(np.log2(max(abs(X).sum(axis=1).max(), 1e-300)))) + 1)
    X = X/2**squarings
    U, term = F.one, F.one
    for k in range(1, 20):      # the norm of X is at most 1/2, so the remainder is below 1e-24
        term = term @ X/k
        U = U + term
    for _ in range(squarings):
        U = U @ U
    return U


def check_factor(F, factor, tau):
    """The product of rotations is the exponential of the fermion terms and conserves the number."""
    H = F.total(F.term(t) for t in factor.terms)
    U = rotation_product(F, factor, tau)
    assert max_abs(U - exponential(F, H, tau)) < 1e-11
    assert max_abs(U @ F.number - F.number @ U) < 1e-12
    assert np.abs(U @ F.vac - F.vac).max() < 1e-12


@pytest.mark.parametrize("n_r", [1, 2, 3])
def test_full_fock_space_at_l_max_0(n_r):
    p = params(0, n_r)
    F = fock_space(p.n_modes)
    terms = hamiltonian_terms(p)
    H = F.total(F.term(t) for t in terms)
    h0, h1, h2 = majorana_form(terms)
    M = h0*F.one + F.total(v*F.monomial(q) for h in (h1, h2) for q, v in h.items())
    assert max_abs(H - M) < 1e-10
    assert np.abs(H @ F.vac).max() < 1e-10
    assert np.abs(M @ F.vac).max() < 1e-10
    assert abs(h0 + sum(v*vacuum_value(q) for h in (h1, h2) for q, v in h.items())) < 1e-10


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("n_r", [1, 2, 3])
def test_factors_at_l_max_0(n_r, form):
    p = params(0, n_r)
    F = fock_space(p.n_modes)
    step = trotter_step(p, 0.02, form)
    for factor in {f for f, _ in step.factors}:
        check_factor(F, factor, 0.013)


def relabel(terms):
    """The same terms on the modes 0, 1, ..., in the original order of the modes."""
    modes = sorted({j for t in terms for j in t.cre + t.ann})
    new = {j: i for i, j in enumerate(modes)}
    return len(modes), [FermionTerm(t.coef, tuple(new[j] for j in t.cre), tuple(new[j] for j in t.ann))
                        for t in terms]


def distinct_factors(terms, form, max_modes):
    """Factors on at most max_modes modes, relabeled, with equal factors kept once."""
    kinds = {}
    for f in two_body_factors(terms, form):
        n, new = relabel(f.terms)
        if n <= max_modes:
            kinds[tuple((round(t.coef, 9), t.cre, t.ann) for t in new)] = (n, new)
    return list(kinds.values())


@pytest.mark.parametrize("form", FORMS)
def test_factors_at_l_max_1(form):
    """Contact interaction and penalty at equal and at different radii.

    A factor acts only on its own modes, so it is checked on the Fock space of these modes. The
    density group acts on all modes and is checked in
    test_grouped_factors_are_products_of_commuting_terms.
    """
    factors = distinct_factors(two_body_terms(params(1, 2)), form, 8)
    assert any(len(make_factor(t).rotations) == 8 for _, t in factors)
    for n, terms in factors:
        check_factor(fock_space(n), make_factor(terms), 0.013)


def test_factors_with_one_shared_mode():
    """The terms n_b (c^dag_a c_c + h.c.), which first occur at l_max = 2.

    A complete group acts on 29 modes. Therefore, the exponential is compared for the single terms
    and for sets of 5 terms of each group.
    """
    hops = [t for t in two_body_terms(params(2, 1)) if group_key(t)[0] == "hop"]
    assert len(hops) == 108
    for n, terms in distinct_factors(hops, "fermion", 3):
        check_factor(fock_space(n), make_factor(terms), 0.013)
    groups = two_body_factors(hops, "grouped")
    assert [len(f.terms) for f in groups] == [27]*4
    for f in groups:
        assert all(len(q) == 4 for q, _ in f.rotations)     # the quadratic monomials cancel
        for start in range(0, 25, 5):
            n, terms = relabel(f.terms[start:start + 5])
            check_factor(fock_space(n), make_factor(terms), 0.013)


@pytest.mark.parametrize("l_max,n_r", [(0, 3), (1, 2), (2, 1)])
def test_grouped_factors_are_products_of_commuting_terms(l_max, n_r):
    """The two forms contain the same terms, and all monomials of a factor commute.

    Since the monomials of all terms of a group commute, the grouped factor is the product of the
    exponentials of its terms. Each of these conserves the particle number.
    """
    terms = two_body_terms(params(l_max, n_r))
    fermion, grouped = (two_body_factors(terms, form) for form in FORMS)
    assert [t for f in grouped for t in f.terms] == [f.terms[0] for f in fermion]
    assert sorted(t for f in grouped for t in f.terms) == sorted(terms)
    for f in grouped:
        monomials = sorted({q for t in f.terms for q, _ in make_factor([t]).rotations})
        assert all(commutes(A, B) for A in monomials for B in monomials)
        vacuum = f.const + sum(h*vacuum_value(q) for q, h in f.rotations)
        assert abs(vacuum) < 1e-9


@pytest.mark.parametrize("l_max,n_r", [(0, 2), (1, 2), (2, 1)])
def test_grouped_form_has_one_rotation_per_merged_monomial(l_max, n_r):
    terms = two_body_terms(params(l_max, n_r))
    _, h1, h2 = majorana_form(terms)
    rotations = [r for f in two_body_factors(terms, "grouped") for r in f.rotations]
    quartic = [r for r in rotations if len(r[0]) == 4]
    quadratic = [r for r in rotations if len(r[0]) == 2]
    assert len(quartic) == len(h2) and len(quadratic) == len(h1)
    for q, h in quartic + quadratic:
        assert h == pytest.approx((h1 if len(q) == 2 else h2)[q], rel=1e-9)


def test_single_quartic_rotation_does_not_conserve_the_number():
    """The reason for the choice of the factors. One monomial changes the vacuum."""
    F = fock_space(4)
    f = make_factor([FermionTerm(1.0, (0, 3), (1, 2))])
    Q, h = f.rotations[0]
    U = np.cos(0.3)*F.one - 1j*np.sin(0.3)*F.monomial(Q)
    assert max_abs(U @ F.number - F.number @ U) > 0.1
    assert np.abs(U @ F.vac - np.vdot(F.vac, U @ F.vac)*F.vac).max() > 0.1


@pytest.mark.parametrize("form", FORMS)
def test_step_is_symmetric_and_of_second_order(form):
    p = params(0, 2)
    F = fock_space(p.n_modes)
    H = F.total(F.term(t) for t in hamiltonian_terms(p)).toarray()
    w, v = np.linalg.eigh(H)
    errors = []
    for n_steps in (8, 16):
        dt = 0.02/n_steps
        step = trotter_step(p, dt, form)
        assert step.factors == step.factors[::-1]
        U = np.exp(-1j*step.phase())*np.eye(2**p.n_modes, dtype=complex)
        for Q, theta in step.rotations():
            U = np.cos(theta)*U - 1j*np.sin(theta)*(F.monomial(Q) @ U)
        exact = (v*np.exp(-1j*w*0.02)) @ v.conj().T
        errors.append(np.abs(np.linalg.matrix_power(U, n_steps) - exact).max())
    assert errors[1] < 0.05
    assert errors[0]/errors[1] == pytest.approx(4, rel=0.15)
