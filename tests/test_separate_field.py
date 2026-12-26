"""Separately evolved clusters with a mean field against the full Fock space and the exact evolution."""
from itertools import combinations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import expm

from rlm3d.basis import Params
from rlm3d.hamiltonian import hamiltonian_terms
from rlm3d.separate_field import Sectors, SparseSectors, cluster, correlators, derivative, evolve, exact, point_source
from rlm3d.triton_propagation import three_body_terms
from .helpers import Fock

N = 8


def setup(n_nucleons, d_3=3000.0):
    p = Params(a=2.0, n_r=2, l_max=0, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=n_nucleons)
    terms = hamiltonian_terms(p) + (three_body_terms(p, np.full(2, d_3)) if d_3 else [])
    return p, terms, Sectors(terms, N, max(n_nucleons, 5))


@pytest.fixture(scope="module")
def fock():
    return Fock(N)


def matrix(F, g, x):
    """sum x_r[K, M] c^dag_K c_M on the Fock space, with c^dag_K c_M |M> = |K>."""
    out = 0*F.one
    for r, v in x.items():
        K, M = (list(combinations(range(N), k)) for k in (r - g, r))
        for i, j in zip(*np.nonzero(v)):
            m = v[i, j]*F.one
            for a in K[i]:
                m = m @ F.cd[a]
            for a in M[j][::-1]:
                m = m @ F.c[a]
            out = out + m
    return out


def amplitudes(F, x, n):
    """Amplitudes of a bra on the Fock space in the states c^dag_a c^dag_b ... |0> with a < b < ..."""
    out = []
    for s in combinations(range(N), n):
        v = F.vac
        for a in s[::-1]:
            v = F.cd[a] @ v
        out.append(x @ v)
    return np.array(out)


@pytest.mark.parametrize("modes", [(1,), (5, 0)])
def test_ranks_without_field_are_those_of_the_exact_operator(fock, modes):
    """The coefficients up to a cutoff do not depend on the terms above it."""
    _, terms, S = setup(4)
    g, t, F = len(modes), 0.05, fock
    H = F.total(F.term(x) for x in terms).toarray()
    X = F.one
    for a in modes:
        X = X @ F.c[a]
    U = expm(-1j*t*H)
    X = U.conj().T @ X.toarray() @ U
    x = cluster(S, modes, 3)
    n, h = 20, t/20
    add = lambda a, s, b: {r: a[r] + s*b[r] for r in a}
    f = lambda a: derivative(S, g, a, 3, 3, None)
    for _ in range(n):
        k1 = f(x); k2 = f(add(x, h/2, k1)); k3 = f(add(x, h/2, k2)); k4 = f(add(x, h, k3))
        for s, k in ((h/6, k1), (h/3, k2), (h/3, k3), (h/6, k4)):
            x = add(x, s, k)
    M = matrix(F, g, x).toarray()
    number = F.number.diagonal().real.round()
    few = number <= 3
    assert abs((M - X)[:, few]).max() < 1e-6
    assert abs((M - X)[:, number == 4]).max() > 1e-4       # the terms of rank 4


@pytest.mark.parametrize("g, r", [(1, 2), (1, 3), (2, 3), (2, 4)])
def test_contraction_is_normal_ordering(fock, g, r):
    """The operator exp(-C) x has no matrix elements <D| X c^dag ... |D> with g operators c^dag for a determinant D."""
    _, _, S = setup(4)
    rng = np.random.default_rng(1)
    q = np.linalg.qr(rng.normal(size=(N, 3)) + 1j*rng.normal(size=(N, 3)))[0]
    F = fock
    bra = F.vac
    for i in range(3):
        bra = sum(q[j, i]*F.c[j].T for j in range(N)) @ bra        # <0| d_1 d_2 d_3 with d_i = sum_j q_ji c_j
    psi = amplitudes(F, bra, 3)
    rho = S.density(psi, 3)
    assert abs(rho @ rho - rho).max() < 1e-12
    assert abs(rho - np.array([[bra @ (F.cd[l] @ (F.c[o] @ bra.conj())) for o in range(N)] for l in range(N)])).max() < 1e-12
    x = {r: rng.normal(size=(S.dim[r - g], S.dim[r])) + 0j}
    z = x[r]
    for n in range(1, r - g + 1):
        z = -S.contract(g, z, r - n + 1, rho)/n
        x[r - n] = z
    row = matrix(F, g, x).T @ bra
    plain = matrix(F, g, {r: x[r]}).T @ bra
    out = [[abs(v @ (F.cd[a] @ (F.cd[b] @ bra.conj() if g == 2 else bra.conj()))) for a in range(N) for b in range(N if g == 2 else 1)] for v in (row, plain)]
    assert max(out[0]) < 1e-11 and max(out[1]) > 0.01


@pytest.mark.parametrize("A, groups, rank, field", [(2, (1, 1), 2, "vacuum"), (3, (1, 1, 1), 3, "state"), (3, (1, 2), 3, "separate"),
                                                    (4, (2, 2), 4, "state"), (4, (3, 1), 4, "vacuum"), (4, (4,), 4, "vacuum")])
def test_exact_without_removed_terms(A, groups, rank, field):
    p, _, S = setup(A)
    source = point_source(p, A)
    psi = sum(x*evolve(S, m, groups, rank, field, 0.0025, 80, 40) for x, m in source)
    assert abs(np.sum(psi[0]**2) - 1) < 1e-14
    ref = exact(S, psi[0].real, A, np.arange(5)*0.1)
    c, twice = correlators(psi)
    assert abs(c - ref[:3]).max() < 1e-6
    assert abs(twice - ref[::2]).max() < 1e-6
    e, u = np.linalg.eigh(S.h[A].toarray())
    assert abs(ref - np.exp(-1j*np.outer(np.arange(5)*0.1, e)) @ np.abs(u.T @ psi[0])**2).max() < 1e-10


@pytest.mark.parametrize("A, rank, field, power", [(3, 1, "vacuum", 1), (3, 1, "state", 3), (3, 2, "state", 4), (4, 3, "state", 5), (4, 3, "separate", 4)])
def test_error_at_short_times(A, rank, field, power):
    """The error increases with at least this power of the time."""
    p, _, S = setup(A, 0.0)
    psi = sum(x*evolve(S, m, (1,)*A, rank, field, 0.0025, 16, 4) for x, m in point_source(p, A))
    err = abs(correlators(psi)[0] - exact(S, psi[0].real, A, np.arange(5)*0.01))
    found = np.log2(err[4]/err[2])
    assert found > power - 0.3
    if power == 1:
        assert found < 1.3


def test_errors():
    p, _, S = setup(3)
    with pytest.raises(ValueError):
        evolve(S, (0, 1), (1, 1), 1, "mean", 0.01, 1)
    with pytest.raises(ValueError):
        evolve(S, (0, 1), (1,), 1, "vacuum", 0.01, 1)


@pytest.mark.parametrize("field", ["vacuum", "state", "separate"])
def test_sparse_tensors_agree_with_dense_tensors(field):
    p = Params(a=2.0, n_r=1, l_max=1, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=4)
    terms, modes = hamiltonian_terms(p), point_source(p, 4)[0][1]
    dense, sparse = (evolve(S(terms, p.n_modes, 4), modes, (1,)*4, 2, field, 0.0025, 4) for S in (Sectors, SparseSectors))
    assert abs(dense - sparse).max() < 1e-12


def test_number_of_products():
    """The count of scripts/measure_weight.py against an enumeration."""
    from itertools import combinations
    from scripts.measure_weight import labels, products
    p = Params(a=2.0, n_r=1, l_max=1, omega=4.0, c_s=0.0, c_t=0.0, n_nucleons=4)
    code = labels(p)
    assert [x[1] for x in code] == [0]*4 + [1]*12
    for r in (1, 2, 3):
        n = sum(sum(x[0] for x in M) - sum(x[0] for x in K) == code[0][0] and sum(x[1] for x in M + K) % 2 == 0 for K in combinations(code, r - 1) for M in combinations(code, r))
        assert products(p, r)[0][-1] == n


def test_orbitals_are_linear_combinations():
    """Two orbitals on opposite sides of the origin are the same determinant as l = 0 and l = 1, and the exact evolution agrees."""
    p = Params(a=2.0, n_r=1, l_max=1, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=3)
    S = SparseSectors(hamiltonian_terms(p), p.n_modes, 3)
    s = 0.5**0.5
    a = evolve(S, [{0: s, 8: s}, {0: s, 8: -s}, {1: 1.0}], (1,)*3, 3, "vacuum", 0.0025, 4)
    b = evolve(S, (0, 8, 1), (1,)*3, 3, "vacuum", 0.0025, 4)
    assert abs(a + b).max() < 1e-8 and abs(a).max() > 0.1


def test_cutoff_during_the_evolution():
    p = Params(a=2.0, n_r=1, l_max=1, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=4)
    S, modes, counts = SparseSectors(hamiltonian_terms(p), p.n_modes, 4), point_source(p, 4)[0][1], []
    ref = evolve(S, modes, (1,)*4, 2, "state", 0.0025, 8)
    errors = []
    for delta in (0.01, 0.003, 1e-8):
        psi = evolve(S, modes, (1,)*4, 2, "state", 0.0025, 8, delta=delta, after_step=lambda i, y: counts.append((i, sum(v.nnz for x in y for v in x.values()))))
        errors.append(abs(psi - ref).max())
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-6
    assert [i for i, _ in counts] == [*range(9)]*3 and counts[8][1] < counts[17][1] < counts[26][1]
    with pytest.raises(ValueError):
        evolve(Sectors(hamiltonian_terms(p), p.n_modes, 4), modes, (1,)*4, 2, "state", 0.0025, 1, delta=0.1)


@pytest.mark.parametrize("l_max, n_r, rank", [(0, 3, 1), (0, 3, 2), (0, 3, 3), (1, 1, 1), (1, 1, 2), (1, 1, 3)])
def test_fast_derivative(l_max, n_r, rank):
    """The contraction of the removed terms against the explicit tensors, for random coefficients and a random density."""
    from rlm3d.separate_field import fast_derivative
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=5)
    S, rng = SparseSectors(hamiltonian_terms(p), p.n_modes, rank + 1), np.random.default_rng(rank)
    x = {}
    for r in range(1, rank + 1):
        i, j = rng.integers(S.dim[r - 1], size=30), rng.integers(S.dim[r], size=30)
        x[r] = sp.csr_matrix((rng.normal(size=30) + 1j*rng.normal(size=30), (i, j)), shape=(S.dim[r - 1], S.dim[r]))
    a = rng.normal(size=(p.n_modes, 3)) + 1j*rng.normal(size=(p.n_modes, 3))
    a[rng.random(size=len(a)) < 0.5] = 0
    rho = a @ a.conj().T/20
    small = SparseSectors(hamiltonian_terms(p), p.n_modes, max(rank, 2))       # the next rank is not available
    ref, got = derivative(S, 1, x, rank, rank + 1, rho), fast_derivative(small, x, rank, rho)
    vacuum, deleted = derivative(S, 1, x, rank, rank, None), fast_derivative(small, x, rank)
    for r in ref:
        assert abs(ref[r] - got[r]).max() < 1e-10*abs(ref[r]).max()
        assert abs(vacuum[r] - deleted[r]).max() < 1e-10*abs(vacuum[r]).max()
        assert abs(ref[r] - vacuum[r]).max() > 1e-8*abs(ref[r]).max()


def test_threads_and_charges():
    """Threads do not change the result, and the quantum numbers from the terms are those of prop_numba.py."""
    from rlm3d.prop_numba import quantum_number_codes
    p = Params(a=2.0, n_r=2, l_max=1, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=3)
    S, got = SparseSectors(hamiltonian_terms(p), p.n_modes, 2), []
    for threads in (1, 3):
        last = {}
        evolve(S, (0, 1, 3), (1,)*3, 2, "separate", 0.0025, 4, after_step=lambda i, y: last.update({i: y}), states=False, threads=threads)
        got.append(last[4])
    assert all(abs(a[r] - b[r]).max() == 0 for a, b in zip(*got) for r in a)
    a, b = S.space.mode_charge, quantum_number_codes(p)
    assert np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])
