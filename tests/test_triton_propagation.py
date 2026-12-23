"""The propagation of the triton against the full Fock space and the exact reference for three nucleons."""
from itertools import combinations

import numpy as np
import pytest
import scipy.linalg as la

from rlm3d.basis import HBARC, Params
from rlm3d.exact3b import ThreeNucleons
from rlm3d.majorana import rotation_partner, vacuum_pair_value, vacuum_state_value
from rlm3d.pair_coupling import allowed
from rlm3d.prop_dict import (compile_step, initial_operator, make_generator, partner_sign, propagate as propagate_majorana, rotate,
                             Readout, to_mask, to_tuple)
from rlm3d.trotter import Step, make_factor, symmetric_order, two_body_groups
from rlm3d.triton_propagation import TritonPropagation, exact_correlator, levels, three_body_terms
from .helpers import Fock, max_abs


def setup(l_max, n_r, cutoff=None, omega=5.0):
    """Couplings that depend on the radius and, for the pairs, on the angular momentum."""
    p = Params(a=1.3, n_r=n_r, l_max=l_max, omega=omega, c_s=0, c_t=0, n_nucleons=3)
    grid = np.add.outer(np.arange(l_max + 1.0), 2*np.arange(n_r))
    c = -260.0 + 11*grid, -190.0 - 7*grid
    d_3 = 900.0 - 130.0*np.arange(n_r)
    on = None if cutoff is None else allowed(p, cutoff)
    T = ThreeNucleons(p, "doublet", d_3, allowed=on)
    T.set_contact(c)
    return p, TritonPropagation(p, c, d_3, on), T


def reference_source(p, T):
    b2 = HBARC**2/(3*p.m_n*p.omega)
    return T.point_state(np.exp(-T.r**2/(2*b2))/T.r)


def test_majorana_rotations_and_readout():
    F, rng = Fock(6), np.random.default_rng(1)
    for a in range(1, 7):
        for q in (2, 4, 6):
            for _ in range(40):
                A = tuple(sorted(rng.choice(12, a, replace=False).tolist()))
                Q = tuple(sorted(rng.choice(12, q, replace=False).tolist()))
                exact = rotation_partner(Q, A)
                g, m = make_generator(Q, 0.1), to_mask(A)
                assert ((m & g.mask).bit_count() % 2 == 1) == (exact is not None)
                if exact is not None:
                    assert (partner_sign(g, m, m ^ g.mask), to_tuple(m ^ g.mask)) == exact
    for A in list(combinations(range(8), 2)) + list(combinations(range(8), 4)):
        for a, b in combinations(range(4), 2):
            assert vacuum_state_value(A, (a, b)) == pytest.approx(vacuum_pair_value(A, a, b))
    source = {abc: rng.normal() for abc in combinations(range(6), 3)}
    ket = sum(s*(F.cd[a] @ (F.cd[b] @ (F.cd[c] @ F.vac))) for (a, b, c), s in source.items())
    M = sum(s*(F.cd[a] @ F.cd[b] @ F.cd[c]) for (a, b, c), s in source.items()).conj().T
    op, read = initial_operator(source), Readout(source, 6)
    for _ in range(12):
        Q = tuple(sorted(rng.choice(12, rng.choice([2, 4, 6]), replace=False).tolist()))
        theta = rng.normal()
        R = np.cos(theta)*F.one - 1j*np.sin(theta)*F.monomial(Q)
        M = R.conj().T @ M @ R
        rotate(op, make_generator(Q, theta))
        assert read(op) == pytest.approx(F.vac @ (M @ ket), abs=1e-12)
    assert max_abs(F.total(x*F.monomial(to_tuple(A)) for A, x in op.items()) - M) < 1e-12


def test_against_fock_space():
    """The step, both forms of the three-body term, and the Majorana propagation for 8 modes."""
    p, P, _ = setup(0, 2)
    F, dt, steps = Fock(8), 0.013, 3
    d3 = three_body_terms(p, P.d_3)
    assert len(d3) == 8 and all(t.diagonal for t in d3)
    h1, h2 = [[t] for t in P.one_body], two_body_groups(P.two_body)
    v = P.source()
    source = {tuple(s): x for s, x in zip(P.basis.states.tolist(), v) if x}
    ket = sum(s*(F.cd[a] @ (F.cd[b] @ (F.cd[c] @ F.vac))) for (a, b, c), s in source.items())
    U = {f: np.eye(256, dtype=complex) for f in ("exact", "terms")}
    # the three-body term is between the halves of the step, or one more group of the two-body factors
    orders = dict(exact=[(f, dt/2) for f in h1 + h2] + [(d3, dt)] + [(f, dt/2) for f in (h1 + h2)[::-1]],
                  terms=symmetric_order(h1, h2 + two_body_groups(P.three_body()), dt))
    for form, order in orders.items():
        for terms, tau in order:
            U[form] = la.expm(-1j*tau*F.total(F.term(t) for t in terms).toarray()) @ U[form]
        c, record = P.propagate(P.compile(dt, form), v, steps)
        exact = [ket.conj() @ np.linalg.matrix_power(U[form], k) @ ket for k in range(steps + 1)]
        assert np.abs(c - exact).max() < 1e-12 and record.n_delta == 0
    step = Step([(make_factor(f), tau) for f, tau in orders["exact"]])
    c, record = propagate_majorana(compile_step(step), source, p.n_modes, steps)
    # the Heisenberg picture applies the first factor to O first, which is the opposite order in U
    exact = [ket.conj() @ np.linalg.matrix_power(U["exact"], k) @ ket for k in range(steps + 1)]
    assert np.abs(c[:, 0] - exact).max() < 1e-12


@pytest.mark.parametrize("l_max,n_r,cutoff", [(1, 3, None), (2, 2, None), (2, 3, 0.8)])
def test_against_the_reference(l_max, n_r, cutoff):
    """The Hamiltonian of the sector gives the correlator and the lowest level of the reference."""
    p, P, T = setup(l_max, n_r, cutoff)
    e, u = la.eigh(P.hamiltonian().toarray())
    w = (P.source() @ u)**2
    c, E, _ = exact_correlator(T, reference_source(p, T), times := np.linspace(0, 0.3, 7))
    assert np.abs(np.exp(-1j*np.outer(times, e)) @ w - c).max() < 1e-9
    assert np.isclose(e[w > 1e-8][0], E[0], atol=1e-7)
    # the projectors and the fermion terms are the same operator
    H = P.basis.hamiltonian(P.three_body()).toarray()
    S = np.zeros_like(H)
    for rows, v, x in P.point:
        assert np.abs(v.T @ v - np.eye(v.shape[1])).max() < 1e-12
        S[np.ix_(rows, rows)] += (v*x) @ v.T
    assert np.abs(H - S).max() < 1e-10*np.abs(H).max()


def test_trotter_error_and_level():
    """The error of both forms is quadratic in dt, and the level is obtained from the correlator."""
    p, P, T = setup(1, 2)
    t = 0.24
    exact, E, _ = exact_correlator(T, reference_source(p, T), [t])
    for form in ("exact", "terms"):
        err = []
        for n in (120, 240):
            c, _ = P.propagate(P.compile(t/n, form), P.source(), n)
            err.append(abs(c[-1] - exact[0]))
        assert 3.7 < err[0]/err[1] < 4.3 and err[1] < 1e-2
    dt = 0.004
    c, _, W = exact_correlator(T, reference_source(p, T), dt*np.arange(150))
    e, w = levels(c, dt)
    assert np.isclose(e[w > 1e-6][0], E[0], atol=1e-6) and np.isclose(w[w > 1e-6][0], W[0], rtol=1e-4)


def test_cutoff_of_the_coefficients():
    p, P, _ = setup(1, 2)
    c, record = P.propagate(P.compile(0.005), P.source(), 5, delta=1e-3)
    exact, _ = P.propagate(P.compile(0.005), P.source(), 5)
    assert record.n_delta > 0 and record.final_rows < P.basis.dim and 0 < np.abs(c - exact).max() < 0.1
