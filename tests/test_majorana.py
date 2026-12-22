"""Section F of the check script and the monomial counts of Table I of the note."""
import itertools

import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.hamiltonian import (FermionTerm, contact_matrix, different_radii_terms, penalty_matrix,
                               same_radius_terms, two_body_terms)
from rlm3d.majorana import (commutes, expand, expand_term, majorana_form, multiply,
                            rotation_partner, vacuum_pair_value, vacuum_value)
from .helpers import Fock, max_abs


@pytest.fixture(scope="module")
def fock():
    return Fock(4)


ALL = list(itertools.chain.from_iterable(itertools.combinations(range(8), k) for k in range(9)))


def test_monomials_are_hermitian_and_square_to_one(fock):
    for A in ALL:
        G = fock.monomial(A)
        assert max_abs(G - G.conj().T) < 1e-14
        assert max_abs(G @ G - fock.one) < 1e-14


def test_commutation_product_and_rotation(fock):
    G = {A: fock.monomial(A).toarray() for A in ALL}
    theta = 0.37
    for Q in ALL:
        if len(Q) not in (2, 4):
            continue
        R = np.cos(theta)*np.eye(16) - 1j*np.sin(theta)*G[Q]
        for A in ALL[::3]:
            QA = G[Q] @ G[A]
            assert np.allclose(QA, G[A] @ G[Q]) == commutes(A, Q)
            phase, B = multiply(Q, A)
            assert np.allclose(QA, phase*G[B])
            rotated = R.conj().T @ G[A] @ R
            partner = rotation_partner(Q, A)
            if partner is None:
                assert np.allclose(rotated, G[A])
            else:
                s, B = partner
                assert s in (1, -1) and set(B) == set(A) ^ set(Q)
                assert np.allclose(rotated, np.cos(2*theta)*G[A] + s*np.sin(2*theta)*G[B])


def test_product_for_odd_lengths(fock):
    rng = np.random.default_rng(3)
    for _ in range(300):
        A, Q = (ALL[i] for i in rng.integers(0, len(ALL), 2))
        phase, B = multiply(Q, A)
        assert max_abs(fock.monomial(Q) @ fock.monomial(A) - phase*fock.monomial(B)) < 1e-14


def test_one_body_forms():
    assert expand_term(FermionTerm(1.0, (1,), (1,))) == {(): 0.5, (2, 3): 0.5}
    assert expand_term(FermionTerm(1.0, (0,), (2,))) == {(0, 5): 0.5, (1, 4): -0.5}


def test_expansion_of_fermion_terms(fock):
    rng = np.random.default_rng(2)
    out, ref = {}, 0
    for _ in range(30):
        a, b, c, d = rng.integers(0, 4, 4).tolist()
        x = rng.normal()
        expand(x, [a, b], [d, c], out)
        ref = ref + x*fock.cd[a] @ fock.cd[b] @ fock.c[d] @ fock.c[c]
    assert max_abs(ref - fock.total(v*fock.monomial(k) for k, v in out.items())) < 1e-13


def test_number_of_monomials_per_term(fock):
    """n_a n_b, a hopping term with one shared mode, and four distinct modes."""
    for cre, ann, lengths in (((0, 1), (0, 1), [0, 2, 2, 4]), ((0, 1), (1, 2), [2, 2, 4, 4]),
                              ((0, 3), (1, 2), [4]*8)):
        t = FermionTerm(0.7, cre, ann)
        out = expand_term(t)
        assert sorted(map(len, out)) == lengths
        assert all(commutes(A, B) for A in out for B in out)
        assert max_abs(fock.term(t) - fock.total(v*fock.monomial(k) for k, v in out.items())) < 1e-14


def test_vacuum_values(fock):
    vac = fock.vac
    for A in ALL:
        bra = vac.conj() @ fock.monomial(A)
        assert abs(bra @ vac - vacuum_value(A)) < 1e-14
        for a in range(4):
            for b in range(4):
                exact = bra @ (fock.cd[a] @ (fock.cd[b] @ vac))
                assert abs(exact - vacuum_pair_value(A, a, b)) < 1e-14


TABLE = {0: (14, 0, 14, 0), 1: (856, 228, 868, 576), 2: (13862, 4088, 14494, 9216)}


@pytest.mark.parametrize("l_max", [0, 1, 2])
def test_counts_of_table_1(l_max):
    """Contact, penalty, their sum at one radius, and the penalty at a pair of different radii."""
    p = Params(a=0.5, n_r=3, l_max=l_max, omega=4.0, c_s=-250.0, c_t=80.0)
    d = p.modes_per_radius
    con, pen = contact_matrix(p, 2), penalty_matrix(p, 2, 2)
    lists = (same_radius_terms(con), same_radius_terms(pen), same_radius_terms(con + pen),
             different_radii_terms(penalty_matrix(p, 2, 3), 0, d))
    counts = []
    for terms in lists:
        h0, h1, h2 = majorana_form(terms)
        counts.append(len(h2))
        assert all(q[0] % 2 == 0 and q[1] == q[0] + 1 for q in h1)
        vacuum = h0 + sum(v*vacuum_value(q) for h in (h1, h2) for q, v in h.items())
        assert abs(vacuum) < 1e-10*max(1.0, abs(h0))
    assert tuple(counts) == TABLE[l_max]


def test_no_penalty_terms_at_zero_frequency():
    p = Params(a=0.5, n_r=2, l_max=1, omega=0.0, c_s=-250.0, c_t=80.0)
    d = p.modes_per_radius
    assert all(len({j//d for j in t.cre + t.ann}) == 1 for t in two_body_terms(p))
