"""Products of separately evolved operators against the evaluation with the state of A nucleons."""
import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.hamiltonian import hamiltonian_terms
from rlm3d.operator_product import Operator, apply_hamiltonian, connected, matrix_element, product_bra, residual, sector_hamiltonian
from rlm3d.separate_field import SparseSectors, evolve, exact

s = 0.5**0.5
CASES = [(0, 3, [{0: 1.0}, {1: 1.0}, {4: 1.0}, {5: 1.0}, {9: 1.0}, {8: 1.0}], 2),
         (1, 1, [{0: s, 8: s}, {1: s, 9: s}, {0: s, 8: -s}, {1: s, 9: -s}, {2: 1.0}], 3)]


@pytest.mark.parametrize("l_max, n_r, modes, rank", CASES)
def test_against_the_state(l_max, n_r, modes, rank):
    A = len(modes)
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=A)
    S, terms = SparseSectors(hamiltonian_terms(p), p.n_modes, A), {}
    kept = lambda i, y: terms.update({i: [Operator(S, x) for x in y]})   # noqa: E731
    psi = evolve(S, modes, (1,)*A, rank, "separate", 0.0025, 12, after_step=kept)
    source = product_bra(terms[0])
    assert len(source) <= 2**A and abs(source.values.imag).max() == 0
    ref = psi @ psi[0].real
    for i in (0, 4, 12):
        for left in range(A + 1):
            assert abs(matrix_element(terms[i], source, left) - ref[i]) < 1e-12
    bra = product_bra(terms[12])
    index = [S.index[A][tuple(x)] for x in bra.sets.tolist()]
    dense = np.zeros(S.dim[A], complex)
    dense[index] = bra.values
    assert abs(dense - psi[12]).max() < 1e-12


def test_evolution_without_states():
    """The operators do not require the sectors with more than R + 1 nucleons, and the maximal rank gives the exact correlator."""
    p = Params(a=2.0, n_r=2, l_max=0, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=4)
    modes = ({0: 1.0}, {1: 1.0}, {4: 1.0}, {5: 1.0})
    for rank, n_max, field in ((2, 3, "separate"), (4, 4, "vacuum")):
        S, last = SparseSectors(hamiltonian_terms(p), p.n_modes, n_max), {}
        assert evolve(S, modes, (1,)*4, rank, field, 0.0025, 20, after_step=lambda i, y: last.update({i: y}), states=False) is None
        source = product_bra([Operator(S, x) for x in last[0]])
        got = matrix_element([Operator(S, x) for x in last[20]], source)
        full = SparseSectors(hamiltonian_terms(p), p.n_modes, 4)
        psi = evolve(full, modes, (1,)*4, rank, field, 0.0025, 20)
        assert abs(got - psi[20] @ psi[0]) < 1e-12
        if rank == 4:
            assert abs(got - exact(full, psi[0].real, 4, [0.0, 0.05])[1]) < 1e-6
    with pytest.raises(ValueError):
        evolve(full, modes, (1,)*4, 2, "state", 0.0025, 1, states=False)


def test_connected_parts():
    rng = np.random.default_rng(1)
    c = {k: complex(*rng.normal(size=2)) for k in [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]}
    a, b, d = c[0,], c[1,], c[2,]
    assert abs(connected(c, 3, 3) - c[0, 1, 2]) < 1e-14
    assert abs(connected(c, 3, 2) - (c[0, 1]*d + c[0, 2]*b + c[1, 2]*a - 2*a*b*d)) < 1e-14
    assert abs(connected(c, 3, 1) - a*b*d) < 1e-14


@pytest.mark.parametrize("l_max, n_r, modes", [(0, 3, (0, 1, 6, 7)), (1, 1, (0, 1, 2, 3, 8))])
def test_hamiltonian_of_the_sector(l_max, n_r, modes):
    A = len(modes)
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=A)
    S = SparseSectors(hamiltonian_terms(p), p.n_modes, A)
    source = product_bra([Operator(S, {1: np.eye(p.n_modes)[[m]]}) for m in modes])
    sets, h = sector_hamiltonian(hamiltonian_terms(p), source, p.n_modes)
    i = [S.index[A][tuple(x)] for x in sets.tolist()]
    assert 1 < len(i) < S.dim[A]
    assert abs(h - S.h[A][i][:, i]).max() < 1e-12
    others = np.setdiff1d(np.arange(S.dim[A]), i)
    assert abs(S.h[A][others][:, i]).max() == 0


def test_separate_pairs():
    """Products of evolved pairs against scripts/measure_separated.py."""
    from scripts.measure_separated import separate_pairs
    p = Params(a=2.0, n_r=2, l_max=0, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=6)
    S, orbitals = SparseSectors(hamiltonian_terms(p), p.n_modes, 6), [{m: 1.0} for m in (0, 1, 4, 5, 2, 7)]
    pairs = []
    for i in (0, 2, 4):
        last = {}
        evolve(S, orbitals[i:i + 2], (1, 1), 2, "vacuum", 0.0025, 20, after_step=lambda k, y: last.update({k: y}), states=False)
        pairs.append({k: Operator.from_bra(product_bra([Operator(S, x) for x in last[k]]), p.n_modes) for k in (0, 20)})
    got = matrix_element([x[20] for x in pairs], product_bra([x[0] for x in pairs]))
    ref = separate_pairs(S, orbitals, [0.0, 0.05])
    assert abs(got - ref[1] @ ref[0]) < 1e-7 and abs(got - 1) > 1e-3


def test_estimate_of_the_error():
    """The residual is zero for the complete operators and has the size of the error for truncated operators."""
    p = Params(a=2.0, n_r=1, l_max=1, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=4)
    terms, modes, dt, n = hamiltonian_terms(p), ({0: s, 8: s}, {1: s, 9: s}, {2: s, 10: -s}, {3: s, 11: -s}), 0.0025, 24
    t = dt*np.arange(n + 1)
    S = SparseSectors(terms, p.n_modes, 4)
    for rank in (4, 2):
        ops = {}
        evolve(S, modes, (1,)*4, rank, "separate", dt, n, after_step=lambda i, y: ops.update({i: [Operator(S, x) for x in y]}), states=False)
        source = product_bra(ops[0])
        h_source = apply_hamiltonian(terms, source, p.n_modes)
        dense = np.zeros(S.dim[4])
        dense[[S.index[4][tuple(x)] for x in source.sets.tolist()]] = source.values.real
        full = S.h[4] @ dense
        assert abs(full[[S.index[4][tuple(x)] for x in h_source.sets.tolist()]] - h_source.values).max() < 1e-12
        assert abs(np.linalg.norm(full) - np.linalg.norm(h_source.values)) < 1e-10
        c, c_h = (np.array([matrix_element(ops[i], v) for i in range(n + 1)]) for v in (source, h_source))
        estimate, error = residual(t, c, c_h), abs(c - exact(S, dense, 4, t))
        if rank == 4:
            assert estimate[-1] < 5e-4 and error[-1] < 1e-5
        else:
            assert error[-1] > 0.02 and 1/3 < estimate[-1]/error[-1] < 3
