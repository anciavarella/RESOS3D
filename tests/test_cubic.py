"""The periodic cubic lattice against its definition in the Fock space, the solution of the pair, and the propagation engines."""
import itertools
import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from rlm3d.basis import HBARC, M_N
from rlm3d.cubic import (N_DOWN, N_UP, P_UP, WATSON, CubicParams, contact_coupling, hamiltonian_terms, inverse_amplitude, lattice_params, loop,
                         one_body_terms, p_cot_delta_lattice, pair_correlator, pair_source, pair_spectrum, point_nucleons, product_source, quantum_number_codes,
                         relative_levels, site_terms, trotter_step, trotter_terms)
from rlm3d.estimator import p_cot_delta_complex
from rlm3d.prop_cubic import CubicPropagation
from rlm3d.prop_dict import compile_step
from rlm3d.prop_mean_field import propagate
from rlm3d.prop_numba import NucleonBasis
from rlm3d.prop_numba import propagate as propagate_state
from rlm3d.separate_cubic import SeparateOperators
from rlm3d.separate_sparse import SparseOperators, _links, _links_block
from rlm3d.separate_field import SparseSectors, evolve
from .helpers import SX, SY, SZ, Fock, max_abs

P2 = lattice_params(2.0, 2, d_3=500.0)


def basis(p, source):
    return NucleonBasis(p, next(iter(source)), codes=quantum_number_codes(p))


def test_interaction_in_the_fock_space():
    """The terms of one site are (C_S/2) :N^2: + (C_T/2) :S.S: + D n n n with the spin on the first factor of the components."""
    p, F = P2, Fock(4)
    H = F.total(F.term(t) for t in site_terms(p)[0])
    ref = 0
    for coef, matrices in ((p.c_s, [np.eye(2)]), (p.c_t, [SX, SY, SZ])):
        for s in matrices:
            m = np.kron(s, np.eye(2))
            for a, b, c, d in itertools.product(range(4), repeat=4):    # normal order c^dag_a c^dag_c c_d c_b
                if m[a, b]*m[c, d] != 0:
                    ref = ref + coef/(2*p.a**3)*m[a, b]*m[c, d]*(F.cd[a] @ F.cd[c] @ F.c[d] @ F.c[b])
    n = [F.cd[j] @ F.c[j] for j in range(4)]
    for a, b, c in itertools.combinations(range(4), 3):
        ref = ref + p.d_3/p.a**6*(n[a] @ n[b] @ n[c])
    assert max_abs(H - ref) < 1e-11
    parts = [F.total(F.term(t) for t in g) for g, _ in trotter_terms(p, 1.0) if len(g[0].cre) > 1 and max(g[0].cre) < 4]
    assert len(parts) >= 2
    for A, B in itertools.combinations(parts, 2):
        assert max_abs(A @ B - B @ A) < 1e-11


@pytest.mark.parametrize("L", [2, 3, 4])
def test_kinetic_term(L):
    p = CubicParams(1.7, L, 0.0, 0.0)
    h = np.zeros((p.n_modes,)*2)
    for t in one_body_terms(p):
        i, j = t.cre[0], t.ann[0]
        h[i, j] += t.coef
        if i != j:
            h[j, i] += t.coef
    e = 2*p.hopping*(1 - np.cos(2*np.pi*np.arange(L)/L))
    ref = np.repeat([sum(x) for x in itertools.product(e, repeat=3)], 4)
    assert np.allclose(np.linalg.eigvalsh(h), np.sort(ref), atol=1e-10)
    # the links of one group share no mode
    last, group = None, set()
    links = [t for t in one_body_terms(p) if not t.diagonal]
    n_groups = 1
    for t in links:
        if group & {t.cre[0], t.ann[0]}:
            n_groups, group = n_groups + 1, set()
        group |= {t.cre[0], t.ann[0]}
    assert n_groups <= (9 if L % 2 else 6) and len(links) == 12*L**3


def test_coupling_and_scattering_length():
    """WATSON is the integral over the zone, and the amplitude of a large lattice has the scattering length of the fit."""
    x = (np.arange(200) + 0.5)/200
    c = np.cos(2*np.pi*x)
    lam = 2*(3 - c[:, None, None] - c[None, :, None] - c[None, None, :])
    # the midpoint rule converges as 1/n for the singularity at k = 0, and the next value removes this term
    half = lam_mean(100)
    assert 2*np.mean(1/lam) - half == pytest.approx(WATSON, abs=1e-6)
    p = lattice_params(2.0, 80)
    z = np.array([-1.5, -2.0, -2.5, -3.0])
    for name, a_s in (("1S0", -23.7), ("3S1", 5.42)):
        c = p.c_s - 3*p.c_t if name == "1S0" else p.c_s + p.c_t
        assert c == pytest.approx(contact_coupling(2.0, a_s))
        y = p_cot_delta_complex(1/c - loop(p, z), z, 0.0).real
        assert np.polyfit(z, y, 2)[-1] == pytest.approx(-1/a_s, abs=1e-3)


def test_lattice_form_of_the_estimator():
    """With the loop of the lattice the exact correlator gives -1/a_s at every energy. The error of the continuum form does not depend on the coupling."""
    z, bias = np.array([1 + 1j, 2 + 4j, 5 + 10j]), []
    for a_s in (5.42, -23.7, 12.0):
        p = lattice_params(3.0, 12, a_3s1=a_s)
        E, w = pair_spectrum(p, "3S1")
        T_inv = inverse_amplitude(p, "3S1", np.sum(w/(z[:, None] - E), axis=1))
        assert np.allclose(p_cot_delta_lattice(p, T_inv, z), -1/a_s, atol=1e-10)
        bias.append(p_cot_delta_complex(T_inv, z.real, z.imag) + 1/a_s)
    assert np.allclose(bias[0], bias[1:], atol=1e-10) and np.abs(bias[0]).min() > 1e-3


def lam_mean(n):
    c = np.cos(2*np.pi*(np.arange(n) + 0.5)/n)
    return np.mean(1/(2*(3 - c[:, None, None] - c[None, :, None] - c[None, None, :])))


@pytest.mark.parametrize("name", ["1S0", "3S1"])
def test_pair_solution(name):
    """The spectrum of the relative motion against the state of two nucleons and the amplitude 1/(1/C - I)."""
    for L in (2, 3):
        p = lattice_params(2.0, L)
        source = pair_source(p, name)
        B = basis(p, source)
        v = B.vector(source)
        assert v @ v == pytest.approx(1)
        times = np.linspace(0, 0.3, 7)
        y = expm_multiply(-1j*B.hamiltonian(hamiltonian_terms(p)), v.astype(complex), start=0, stop=0.3, num=7) @ v
        assert np.abs(pair_correlator(p, name, times) - y).max() < 1e-10
    p = lattice_params(2.0, 12)
    c = p.c_s - 3*p.c_t if name == "1S0" else p.c_s + p.c_t
    E, w = pair_spectrum(p, name)
    z = np.array([1 + 4j, 5 + 2j, -4])
    G = np.sum(w/(z[:, None] - E), axis=1)
    assert np.allclose(inverse_amplitude(p, name, G), 1/c - loop(p, z), rtol=1e-9)
    assert relative_levels(p)[1].sum() == 12**3


def test_sources():
    p = lattice_params(2.0, 3)
    for A in range(1, 9):
        s = product_source(p, point_nucleons(A))
        assert len(s) == p.n_sites and sum(x*x for x in s.values()) == pytest.approx(1)
        assert all(len(k) == A and list(k) == sorted(k) for k in s)
    a, b = ((0, 0, 0), P_UP), ((0, 0, 1), N_UP)
    assert product_source(p, [a, b], False) == {k: -x for k, x in product_source(p, [b, a], False).items()}
    with pytest.raises(ValueError):
        product_source(p, [a, a])
    with pytest.raises(ValueError):     # two equal nucleons at opposite sites of a lattice with L = 2 have no state with zero momentum
        product_source(P2, [a, ((0, 0, 1), P_UP)])
    with pytest.raises(ValueError):
        CubicParams(2.0, 1, 0.0, 0.0)


def test_trotter_error_is_second_order():
    p = lattice_params(2.0, 2)
    source = pair_source(p, "1S0")
    B = basis(p, source)
    v = B.vector(source)
    ref = pair_correlator(p, "1S0", [0.2])[0]
    e = [abs(propagate_state(B.compile(trotter_terms(p, 0.2/n)), v, n)[0][-1, 0] - ref) for n in (10, 20, 40)]
    assert e[0]/e[1] == pytest.approx(4, rel=0.1) and e[1]/e[2] == pytest.approx(4, rel=0.1)


@pytest.mark.parametrize("nucleons,L", [("1S0", 2), ("3S1", 2), ("3S1", 3), (3, 2)])
@pytest.mark.parametrize("local", ["paired", "all"])
def test_exact_replacements(nucleons, L, local):
    """The Majorana propagation without a cutoff agrees with the state, for the source at the origin and both sinks."""
    p = lattice_params(2.0, L, d_3=500.0)
    make = (lambda q: pair_source(p, nucleons, q)) if isinstance(nucleons, str) else (lambda q: product_source(p, point_nucleons(nucleons), q))
    source, sink = make(False), make(True)
    B, steps = basis(p, source), 2 if nucleons == 3 or L == 3 else 5
    v, w = B.vector(source), B.vector(sink)
    ref, _ = propagate_state(B.compile(trotter_terms(p, 0.02)), v, steps, sinks=np.array([v, w]))
    out, _ = propagate(compile_step(trotter_step(p, 0.02)), source, p.n_modes, steps, local=local, sinks=[source, sink])
    assert np.abs(out - ref).max() < 1e-11
    assert abs(ref[0, 1] - p.L**-1.5) < 1e-12 and np.abs(ref[-1] - ref[0]).max() > 1e-3


def test_mean_field_reduces_the_error():
    p = lattice_params(2.0, 2)
    source = pair_source(p, "3S1", False)
    B = basis(p, source)
    v = B.vector(source)
    ref = propagate_state(B.compile(trotter_terms(p, 0.01)), v, 15)[0][:, 0]
    f = compile_step(trotter_step(p, 0.01))
    err = {r: np.abs(propagate(f, source, p.n_modes, 15, k_max=2, delta=1e-6, replace=r)[0][:, 0] - ref).max() for r in (None, "mean")}
    assert err["mean"] < 0.01 < 0.1 < err[None]


def test_separate_operators():
    """The product of the evolved operators c(t) is exact at the full rank, and the field reduces the error of a cutoff."""
    p = lattice_params(2.0, 2)
    modes = [p.mode(x, s) for x, s in point_nucleons(2)]
    S = SparseSectors(hamiltonian_terms(p), p.n_modes, 2)
    ref = expm_multiply(-1j*S.h[2], evolve(S, modes[::-1], (1, 1), 2, "vacuum", 0.0025, 0)[0], start=0, stop=0.025, num=11)
    err = {(r, f): np.abs(evolve(S, modes[::-1], (1, 1), r, f, 0.0025, 10) - ref).max() for r, f in ((2, "vacuum"), (1, "vacuum"), (1, "state"))}
    assert err[2, "vacuum"] < 1e-6      # error of the Runge-Kutta steps, proportional to dt^4
    assert err[1, "state"] < 0.5*err[1, "vacuum"]


@pytest.mark.parametrize("source,L", [("3S1", 2), ("1S0", 3), ("1S0", 4), (3, 2)])
def test_translation_engine(source, L):
    """The engine for total momentum zero agrees with the state, with one monomial for each set of translated amplitudes."""
    p = lattice_params(2.0, L, d_3=500.0)
    s = pair_source(p, source) if isinstance(source, str) else product_source(p, point_nucleons(source))
    B = basis(p, s)
    v = B.vector(s)
    ref = propagate_state(B.compile(trotter_terms(p, 0.02)), v, 3)[0][:, 0]
    for local, factor in (("all", 1), ("paired", 2**B.A)):
        out, record = CubicPropagation(p, 0.02, local).propagate(s, 3)
        assert np.abs(out - ref).max() < 1e-12
        assert record.final_rows <= factor*B.dim/(1 if L % 2 else (L//2)**3)
    assert np.abs(ref - ref[0]).max() > 1e-2


def test_translation_engine_truncation():
    """The replacement by the vacuum value has no error at the end of a group, and the deletion has one."""
    p = lattice_params(2.0, 2)
    s = pair_source(p, "3S1")
    ref, _ = CubicPropagation(p, 0.01, "all").propagate(s, 8)
    P = CubicPropagation(p, 0.01, None, width=4)
    out, record = P.propagate(s, 8, k_max=2, replace="mean")
    assert np.abs(out - ref).max() < 1e-12 and record.n_replaced > 0
    out, record = P.propagate(s, 8, k_max=2)
    assert np.abs(out - ref).max() > 0.05 and record.n_deleted > 0
    errors = [np.abs(CubicPropagation(p, 0.01).propagate(s, 8, delta=d)[0] - ref).max() for d in (1e-2, 1e-4)]
    assert errors[1] < 0.1*errors[0] and errors[0] > 1e-5
    with pytest.raises(ValueError):
        P.propagate(pair_source(p, "3S1", False), 1)


@pytest.mark.parametrize("A,spread", [(2, False), (3, False), (3, True)])
def test_separate_operators_without_the_state(A, spread):
    """separate_cubic.py against separate_field.py for all fields and ranks. The difference is the error of the Runge-Kutta steps."""
    p, dt = lattice_params(3.0, 2), 0.0025
    nucleons = [((0, 0, 0), 0), ((0, 0, 1), 1), ((0, 1, 0), 1)] if spread else point_nucleons(A)
    modes = next(iter(product_source(p, nucleons, False)))
    S = SparseSectors(hamiltonian_terms(p), p.n_modes, A)
    for rank, field in ((1, "vacuum"), (1, "separate"), (2, "vacuum"), (2, "separate")):
        psi = evolve(S, modes[::-1], (1,)*A, rank, field, dt/2, 8)[-1]
        X = SeparateOperators(p, modes[::-1], rank, field)
        for _ in range(4):
            X.step(dt)
        states = np.argsort(-np.abs(psi))[[0, 1, 5, 20, 60]]
        out = np.array([X.vacuum_element(S.sets[A][k]) for k in states])
        assert np.abs(out - psi[states]).max() < 1e-5
        assert np.abs(psi[states[:4]]).min() > 1e-4 or rank == 1


def test_vacuum_element():
    """The product of four operators with random coefficients against the state of four nucleons."""
    p, rng = lattice_params(2.0, 2), np.random.default_rng(3)
    modes = next(iter(product_source(p, point_nucleons(4), False)))
    S = SparseSectors([t for t in one_body_terms(p)], p.n_modes, 4)
    X = SeparateOperators(p, modes[::-1])
    psi = np.ones(1, complex)
    for j in range(4):
        X.x1[j] = rng.normal(size=8) + 1j*rng.normal(size=8)
        first = np.zeros((1, p.n_modes), complex)
        first[0, X.kinds[j]::4] = X.x1[j]
        second = np.zeros((p.n_modes, S.dim[2]), complex)
        for k, m, l in X.x2[j]:
            v = rng.normal(size=(8, 8, 8)) + 1j*rng.normal(size=(8, 8, 8))
            X.x2[j][k, m, l] = v - v.transpose(0, 2, 1) if m == l else v
        for q, (a, b) in enumerate(S.sets[2]):
            for k in range(4):
                x, sign = X._antisymmetric(X.x2[j], k, a % 4, b % 4)
                if x is not None:
                    second[k::4, q] = sign*x[:, a//4, b//4]
        psi = S.multiply(1, psi, j, {1: sp.csr_matrix(first), 2: sp.csr_matrix(second)})
    for k in np.argsort(-np.abs(psi))[:6]:
        assert X.vacuum_element(S.sets[4][k]) == pytest.approx(psi[k], rel=1e-10)


@pytest.mark.parametrize("links", ["hash", "block"])
@pytest.mark.parametrize("A,rank,field", [(3, 1, "separate"), (3, 2, "vacuum"), (3, 2, "separate"), (4, 2, "separate"), (4, 3, "separate")])
def test_sparse_operators(A, rank, field, links):
    """separate_sparse.py against separate_field.py or separate_cubic.py. The difference is the error of the Trotter step, which is of second order."""
    p, T = lattice_params(3.0, 2), 0.01 if rank < 3 else 0.005
    modes = next(iter(product_source(p, point_nucleons(A), False)))
    if rank == 2:
        X = SeparateOperators(p, modes[::-1], 2, field)
        for _ in range(8):
            X.step(T/8)
        states = [modes, tuple(sorted([*modes[:-1], modes[-1] + 4])), tuple(sorted([modes[0] + 4, *modes[1:]]))]
        ref = np.array([X.vacuum_element(m) for m in states])
    else:
        S = SparseSectors(hamiltonian_terms(p), p.n_modes, A)
        psi = evolve(S, modes[::-1], (1,)*A, rank, field, T/4, 4)[-1]
        k = np.argsort(-np.abs(psi))[[0, 1, 5, 20]]
        states, ref = [S.sets[A][i] for i in k], psi[k]
    errors = []
    for n in (2, 4):
        X = SparseOperators(p, modes[::-1], T/n, rank, field, 1e-10, links=links)
        for _ in range(n):
            X.step()
        errors.append(np.abs(np.array([X.vacuum_element(m) for m in states]) - ref).max())
    assert errors[1] < 2e-4 and errors[1] < 0.3*errors[0]


@pytest.mark.parametrize("A, rank", [(3, 1), (4, 1), (4, 2)])
@pytest.mark.parametrize("field", ["vacuum", "separate"])
def test_sparse_operators_with_a_three_body_coupling(A, rank, field):
    """The products of rank R + 2 from D for nucleons at one site against the general form of separate_field.py, which contains all ranks. The difference is the error of the Trotter step, and it is smaller than the contribution of D and of the products of rank R + 2."""
    p, T = lattice_params(4.0, 2, d_3=7.0*4.0**6), 0.02
    modes = next(iter(product_source(p, point_nucleons(A), False)))
    S = SparseSectors(hamiltonian_terms(p), p.n_modes, A)
    psi = evolve(S, modes[::-1], (1,)*A, rank, field, T/4, 4)[-1]
    k = np.argsort(-np.abs(psi))[[0, 1, 5, 20]]
    errors = []
    for n in (2, 4):
        X = SparseOperators(p, modes[::-1], T/n, rank, field, 1e-10)
        for _ in range(n):
            X.step()
        errors.append(np.abs(np.array([X.vacuum_element(S.sets[A][i]) for i in k]) - psi[k]).max())
    assert errors[1] < 1e-3 and errors[1] < max(0.3*errors[0], 1e-6)       # no error of the Trotter step for the rank 1 without a field
    assert (X.lost[:, 2].sum() > 0) == (field == "vacuum")


def test_three_body_coupling_at_the_full_rank():
    """Three nucleons at one site with D without removed products against the state with the same Trotter circuit."""
    p = lattice_params(4.0, 2, d_3=7.0*4.0**6)
    source = product_source(p, point_nucleons(3), False)
    modes = next(iter(source))
    B = basis(p, source)
    ref = propagate_state(B.compile(trotter_terms(p, 0.01)), B.vector(source), 4)[0][-1, 0]
    X = SparseOperators(p, modes[::-1], 0.01, 3, "separate", 1e-7)
    for _ in range(4):
        X.step()
    assert abs(X.vacuum_element(modes) - ref) < 1e-5


@pytest.mark.parametrize("links", ["hash", "block"])
def test_sparse_operators_at_the_full_rank(links):
    """Without removed products the operators give the state with the same Trotter circuit, and the cutoff has a small error."""
    p = lattice_params(3.0, 3)
    nucleons = [((0, 0, 0), 0), ((0, 0, 1), 3), ((2, 1, 0), 1)]
    source = product_source(p, nucleons, False)
    modes = next(iter(source))
    B = basis(p, source)
    ref = propagate_state(B.compile(trotter_terms(p, 0.01)), B.vector(source), 3)[0][-1, 0]
    errors = []
    for delta in (1e-3, 1e-6):
        X = SparseOperators(p, modes[::-1], 0.01, 3, "separate", delta, links=links)
        for _ in range(3):
            X.step()
        errors.append(abs(X.vacuum_element(modes) - ref))
        assert X.record[0] > 0
    assert errors[1] < 1e-5 and errors[1] < 0.1*errors[0]


@pytest.mark.parametrize("L", [2, 3, 4])
def test_links_as_blocks(L):
    """The two forms of a group of links without the removal of small contributions, for random products that contain two legs with one component at both sites of a link."""
    X, rng = SparseOperators(lattice_params(4.0, L), [0], 0.05, 1), np.random.default_rng(L)
    c, s, bits = np.cos(X.angle), np.sin(X.angle), X.bits
    for q in X.partners:
        linked = np.flatnonzero(q >= 0)
        products, both = {}, 0
        for i in range(600):
            r = rng.integers(1, 4)
            K, M = (rng.choice(4*L**3, m, replace=False) for m in (r - 1, r))
            if i % 3 == 0:              # both sites of one link in M, and in K for rank 3
                for part in (K, M):
                    if len(part) > 1:
                        site, spin = rng.choice(linked), rng.integers(4)
                        part[:] = [4*site + spin, 4*q[site] + spin, *[v for v in part if v not in (4*site + spin, 4*q[site] + spin)][:max(len(part) - 2, 0)]]
                        both += 1
            key = int(r)
            for v in [*sorted(K), *sorted(M)]:
                key = key << bits | int(v)
            products[key] = rng.normal() + 1j*rng.normal()
        assert both > 100
        keys, x = np.array(list(products)), np.array(list(products.values()))
        a = dict(zip(*(y.tolist() for y in X._list(_links(keys, x, q, c, s, 0.0, bits)))))
        new = _links_block(keys, x, q, c, s, 0.0, bits)
        b = dict(zip(*(y.tolist() for y in new)))
        assert len(b) == len(new[0])            # no product is given twice
        assert max(abs(a.get(k, 0) - b.get(k, 0)) for k in a.keys() | b.keys()) < 1e-13
        assert np.sum(np.abs(new[1])**2) == pytest.approx(np.sum(np.abs(x)**2), rel=1e-12)


@pytest.mark.parametrize("links, field", [("hash", "separate"), ("block", "separate"), ("block", "transition"), ("block", "source")])
def test_threads(links, field):
    """The operators, the record, and the correlator are identical with 1 and 4 threads."""
    p = lattice_params(4.0, 2)
    modes = next(iter(product_source(p, point_nucleons(4), False)))
    X, Y = (SparseOperators(p, modes[::-1], 0.01, 3 if field == "separate" else 2, field, 1e-4, 0.1, links=links, threads=n) for n in (1, 4))
    assert SparseOperators(p, modes[::-1], 0.01).links == "block"
    for _ in range(4):
        X.step()
        Y.step()
        assert X.vacuum_element(modes) == Y.vacuum_element(modes)
    assert X.fallbacks == Y.fallbacks and np.array_equal(X.record, Y.record) and all(np.array_equal(a, b) for x, y in zip(X.ops, Y.ops) for a, b in zip(x, y))


@pytest.mark.parametrize("links", ["hash", "block"])
def test_transition_field(links):
    """The densities for the fields transition and source, and the error of three nucleons at one site against the state with the same Trotter circuit."""
    p = lattice_params(4.0, 2)
    source = product_source(p, point_nucleons(3), False)
    (modes, x0), = source.items()
    B = basis(p, source)
    ref = propagate_state(B.compile(trotter_terms(p, 0.01)), B.vector(source), 10)[0][:, 0]
    errors = {}
    for field in ("separate", "transition", "source"):
        X = SparseOperators(p, modes[::-1], 0.01, 2, field, links=links)
        for _ in range(10):
            X.step()
        errors[field] = abs(x0**2*X.vacuum_element(modes) - ref[10])
        orbitals = [X._orbital(op) for op in X.ops[:2]]
        rho = sum(np.outer(phi, phi.conj()) for phi in orbitals)
        D, sink = X._density(rho, orbitals), X.modes[:2]
        if field == "transition":
            # a projector that does not change the orbitals and vanishes outside the modes of the sink
            Phi = np.array(orbitals).T
            assert np.abs(D @ D - D).max() < 1e-12 and np.abs(D @ Phi - Phi).max() < 1e-12 and np.trace(D) == pytest.approx(2)
            assert np.abs(np.delete(D, sink, axis=1)).max() == 0 and X.fallbacks == 0
        elif field == "source":
            assert D[sink, sink].sum() == 2 and np.abs(D).sum() == 2
        else:
            assert D is rho
    assert errors["transition"] < errors["source"] < errors["separate"] and errors["transition"] < 0.3*errors["separate"]
