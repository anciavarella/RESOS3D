"""Separate evolution of the annihilation operators against the full Fock space and the dictionary engine."""
import numpy as np
import pytest

from rlm3d import factorized
from rlm3d.angular import orbitals
from rlm3d.basis import Params
from rlm3d.factorized import FourNucleons, coefficient_counts, evolve_annihilator, subset_weights
from rlm3d.hamiltonian import hamiltonian_terms
from rlm3d.prop_opbasis import compile_step
from rlm3d.trotter import trotter_terms
from .helpers import Fock, max_abs


def spin_up(term):
    """The term with the modes relabeled as 2*orbital + (0 for p, 1 for n), or None if it contains spin down."""
    if any(j % 4 > 1 for j in term.cre + term.ann):
        return None
    return term._replace(cre=tuple(j//4*2 + j % 4 for j in term.cre), ann=tuple(j//4*2 + j % 4 for j in term.ann))


def setup(n_r, l_max, omega):
    c = -np.linspace(900, 1500, n_r)
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=omega, c_s=tuple(0.7*c), c_t=tuple(0.3*c), n_nucleons=4)
    return p, FourNucleons(p, c)


def bra(F, x):
    """<0| sum x[p1, n1, p2, n2] c_p1 c_n1 c_p2 c_n2 from the definition.

    The terms with two equal modes are included, since truncated operators c(t) do not anticommute.
    """
    out = 0
    for (i, j, k, m), y in np.ndenumerate(x):
        if y != 0:
            out = out + y*((((F.vac @ F.c[2*i]) @ F.c[2*j + 1]) @ F.c[2*k]) @ F.c[2*m + 1])
    return out


@pytest.mark.parametrize("n_r,l_max,omega", [(4, 0, 0.0), (4, 0, 4.0), (1, 1, 4.0)])
def test_exact_evolution_against_fock_space(n_r, l_max, omega):
    p, Q = setup(n_r, l_max, omega)
    F = Fock(2*Q.dim)
    H = F.total(F.term(s) for s in map(spin_up, hamiltonian_terms(p)) if s).toarray()
    w, v = np.linalg.eigh(H)
    x = np.random.default_rng(1).normal(size=(Q.dim,)*4)
    want = ((bra(F, x) @ v)*np.exp(-1j*0.1*w)) @ v.conj().T
    direct = Q.evolve(x.astype(complex), (0, 1, 2, 3), 0.1)
    assert max_abs(bra(F, direct) - want) < 1e-10
    assert np.abs(Q.factorized(x, 0.1, 3) - direct).max() < 1e-10
    assert np.abs(Q.factorized(x, 0.1, 2, "pair") - direct).max() < 1e-10


@pytest.mark.parametrize("r_max", [1, 2, 3])
def test_truncated_product_against_the_dictionary_engine(r_max):
    """The operators c_a(t) are evolved one by one with the engine, truncated, and multiplied as matrices."""
    p, Q = setup(4, 0, 4.0)
    F, t = Fock(8), 0.05
    x = np.random.default_rng(2).normal(size=(Q.dim,)*4)
    got = []
    for n in (4, 8, 16):
        terms = [([s for s in map(spin_up, g) if s], tau) for g, tau in trotter_terms(p, t/n)]
        step = compile_step([g for g in terms if g[0]], 8)
        full = evolve_annihilator(step, 0, 8, n)
        ops = [evolve_annihilator(step, a, 8, n, r_max) for a in range(8)]
        kept = {k: y for k, y in full.items() if (k & 255).bit_count() <= r_max}
        assert max(abs(kept.get(k, 0) - ops[0].get(k, 0)) for k in kept.keys() | ops[0].keys()) < 1e-13
        C = []
        for op in ops:
            M = F.total([])
            for k, y in op.items():
                m = y*F.one
                for j in range(8):
                    m = m @ F.cd[j] if k >> j + 8 & 1 else m
                    m = m @ F.c[j] if k >> j & 1 else m
                M = M + m
            C.append(M)
        G = type("Operators", (), dict(vac=F.vac, c=C))
        got.append(bra(G, x))
    a, b = (4*got[1] - got[0])/3, (4*got[2] - got[1])/3
    want = bra(F, Q.factorized(x, t, r_max - 1))
    assert max_abs((16*b - a)/15 - want) < 1e-6*max_abs(want)


def test_diagonalization_against_the_chebyshev_expansion(monkeypatch):
    _, Q = setup(2, 1, 4.0)
    x = np.random.default_rng(3).normal(size=(Q.dim,)*4).astype(complex)
    subsets = [(1,), (0, 2), (1, 2), (0, 1, 3)]
    dense = [Q.evolve(x, s, -0.2) for s in subsets]
    monkeypatch.setattr(factorized, "DENSE_MAX", 0)
    assert all(np.abs(Q.evolve(x, s, -0.2) - y).max() < 1e-11 for s, y in zip(subsets, dense))


def test_weights():
    assert subset_weights(3, 1) == [-2, 1] and subset_weights(3, 2) == [1, -1, 1]
    assert all(subset_weights(s, s) == [0]*s + [1] for s in range(4))


def test_source_is_symmetric_and_has_no_angular_momentum():
    _, Q = setup(2, 1, 0.0)
    x = Q.source(k=0.3, b=3.0)
    assert np.abs(x - x.transpose(2, 3, 0, 1)).max() < 1e-13
    m = np.tile([m for _, m in orbitals(1)], 2)
    total = m[:, None, None, None] + m[:, None, None] + m[:, None] + m
    assert np.abs(x[total != 0]).max() < 1e-13
    y = Q.antisymmetrize(Q.evolve(x.astype(complex), (0, 1, 2, 3), 0.2))
    z = Q.evolve(Q.antisymmetrize(x).astype(complex), (0, 1, 2, 3), 0.2)
    assert np.abs(y - z).max() < 1e-11


def test_counts():
    """The numbers of coefficients from an enumeration."""
    from itertools import combinations, product
    m = [m for _, m in orbitals(1)]*2
    pairs = [m[i] + m[j] for i, j in combinations(range(8), 2)]
    states, ranks = coefficient_counts(2, 1)
    assert states == sum(a + b == 0 for a, b in product(pairs, pairs))
    assert ranks[2] == sum(a + n == q + s for a, n, q, s in product(m, repeat=4))
    assert ranks[3] == (sum(a + q + n == P + s for a, q, n, P, s in product(m, m, m, pairs, m))
                        + sum(a + P == q + S for a, P, q, S in product(m, pairs, m, pairs)))
