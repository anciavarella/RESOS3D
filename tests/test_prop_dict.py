"""The dictionary engine against dense matrices and against the exact two-nucleon evolution."""
import itertools

import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.exact2b import PairBasis
from rlm3d.hamiltonian import one_body_terms, two_body_terms
from rlm3d.majorana import rotation_partner
from rlm3d.prop_dict import (Readout, compile_step, initial_operator, make_generator, normalized_source,
                             partner_sign, propagate, rotate, to_mask, to_tuple, truncate)
from rlm3d.records import RowBudgetExceeded, TruncationRecord
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.trotter import Step, make_factor, symmetric_order, trotter_step, two_body_groups
from rlm3d.tuning import wigner_couplings
from .helpers import Fock, max_abs


def setup(name, l_max, n_r):
    p = wigner_couplings(Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=0, c_t=0))
    ch = CHANNELS[name]
    source, _ = normalized_source(pair_source(p, ch, weight=ch.coupling(p)))
    B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
    return p, source, B, B.vector(source)


def test_masks_and_signs():
    for a, q in ((2, 2), (4, 2), (2, 4), (4, 4), (6, 4)):
        for A in itertools.combinations(range(8), a):
            for Q in itertools.combinations(range(8), q):
                assert to_tuple(to_mask(A)) == A
                exact = rotation_partner(Q, A)
                g, m = make_generator(Q, 0.1), to_mask(A)
                assert ((m & g.mask).bit_count() % 2 == 1) == (exact is not None)
                if exact is not None:
                    B = m ^ g.mask
                    assert (partner_sign(g, m, B), to_tuple(B)) == exact


@pytest.mark.parametrize("n", [4, 5, 6])
def test_rotation_and_readout_against_matrices(n):
    F, rng = Fock(n), np.random.default_rng(n)
    pairs = list(itertools.combinations(range(n), 2))
    source = {ab: rng.normal() for ab in pairs}

    def matrix(op):
        return F.total(x*F.monomial(to_tuple(A)) for A, x in op.items())

    ket = sum(s*(F.cd[a] @ (F.cd[b] @ F.vac)) for (a, b), s in source.items())
    op = initial_operator(source)
    M = sum(s*(F.cd[a] @ F.cd[b]) for (a, b), s in source.items()).conj().T
    assert max_abs(matrix(op) - M) < 1e-13
    read = Readout(source, n)
    for _ in range(12):
        Q = tuple(sorted(rng.choice(2*n, rng.choice([2, 4]), replace=False).tolist()))
        theta = rng.normal()
        R = np.cos(theta)*F.one - 1j*np.sin(theta)*F.monomial(Q)
        M = R.conj().T @ M @ R
        rotate(op, make_generator(Q, theta))
        assert read(op) == pytest.approx(F.vac @ (M @ ket), abs=1e-12)
    assert max_abs(matrix(op) - M) < 1e-12


@pytest.mark.parametrize("name", CHANNELS)
@pytest.mark.parametrize("n_r,steps,rows", [(1, 20, 32), (2, 3, 8192)])
def test_correlator_at_l_max_0(name, n_r, steps, rows):
    """Without truncation the correlator is exact, and the rows fill the symmetry bound."""
    p, source, B, v = setup(name, 0, n_r)
    out, rec = propagate(compile_step(trotter_step(p, 0.02)), source, p.n_modes, steps)
    assert np.abs(out[:, 0] - B.trotter_correlator(v, v, 0.02, steps)[:, 0]).max() < 1e-11
    assert rec.peak_rows == rec.final_rows == rows
    assert rec.n_delta == rec.n_length == 0


@pytest.mark.parametrize("name", CHANNELS)
@pytest.mark.parametrize("n_r,seed", [(1, 0), (1, 1), (2, 2), (2, 3)])
def test_subsets_of_factors_at_l_max_1(name, n_r, seed):
    """Exactness at l_max = 1 for circuits with part of the factors of H_2.

    The complete step at N_r = 1 reaches up to 2^27 monomials, so an untruncated evolution with
    all factors is not possible. Random groups on four modes are used together with the density terms
    of a few pairs of modes. For N_r = 2 the penalty between the two radii and one hopping term
    are included.
    """
    p, source, B, v = setup(name, 1, n_r)
    rng = np.random.default_rng(seed)
    groups = two_body_groups(two_body_terms(p))
    density = [g for g in groups if g[0].diagonal]
    pairs = [g for g in groups if not g[0].diagonal]
    occupied = {frozenset(ab) for ab in source}

    def acts_on(g, states):
        return any(frozenset(x) in states for t in g for x in (t.cre, t.ann))

    direct = [g for g in pairs if acts_on(g, occupied)]
    chosen = [direct[i] for i in rng.choice(len(direct), 4 - n_r, replace=False)]
    hops = []
    if n_r == 2:
        # the penalty between the radii acts on a pair of the source after one hop of the second mode
        d = p.modes_per_radius
        a, b = [ab for ab in source if max(ab) < d][seed]
        across = [g for g in pairs if acts_on(g, {frozenset((a, b + d))})]
        chosen.append(across[rng.integers(len(across))])
        hops = [t for t in one_body_terms(p) if set(t.cre + t.ann) == {b, b + d}]
        assert len(hops) == 1
    chosen.append([density[0][i] for i in rng.choice(len(density[0]), 3, replace=False)])
    dt = 0.05
    step = Step(symmetric_order([make_factor([t]) for t in hops], [make_factor(g) for g in chosen],
                                dt))
    out, rec = propagate(compile_step(step), source, p.n_modes, 1, max_rows=400000)
    H = [(t, tau) for g, tau in symmetric_order([[t] for t in hops], chosen, dt) for t in g]
    x = v.astype(complex)
    for t, tau in H:
        i, j, h = B.elements(t)
        y = x.copy()
        diag = i == j
        y[i[diag]] = np.exp(-1j*tau*h[diag])*x[i[diag]]
        i, j, h = i[~diag], j[~diag], h[~diag]
        y[i] = np.cos(tau*h)*x[i] - 1j*np.sin(tau*h)*x[j]
        y[j] = np.cos(tau*h)*x[j] - 1j*np.sin(tau*h)*x[i]
        x = y
    assert abs(out[1, 0] - v @ x) < 1e-11
    assert abs(out[1, 0] - 1) > 1e-6 and rec.peak_rows > 100


def test_norm_and_record():
    """The removed weight and the norm of the kept part are consistent for one truncation."""
    p, source, _, _ = setup("3S1", 0, 2)
    op = initial_operator(source)
    norm = sum(abs(x)**2 for x in op.values())
    for factor in compile_step(trotter_step(p, 0.02)):
        for g in factor:
            rotate(op, g)
    assert sum(abs(x)**2 for x in op.values()) == pytest.approx(norm, rel=1e-12)
    rec = TruncationRecord()
    truncate(op, 1e-7, 4, rec)
    kept = sum(abs(x)**2 for x in op.values())
    assert kept + rec.weight_delta + rec.weight_length == pytest.approx(norm, rel=1e-12)
    assert min(map(abs, op.values())) >= 1e-7 and max(A.bit_count() for A in op) <= 4
    assert rec.n_delta > 0 and rec.n_length > 0


@pytest.mark.parametrize("cut", ["factor", "rotation"])
def test_truncation_converges(cut):
    p, source, B, v = setup("3S1", 0, 2)
    f, ref = compile_step(trotter_step(p, 0.01)), B.trotter_correlator(v, v, 0.01, 5)[:, 0]
    err = [np.abs(propagate(f, source, p.n_modes, 5, delta=d, cut=cut)[0][:, 0] - ref).max()
           for d in (1e-3, 1e-5, 1e-8)]
    assert err[0] > err[1] > err[2] and err[2] < 1e-5


def test_row_budget():
    p, source, _, _ = setup("3S1", 0, 2)
    with pytest.raises(RowBudgetExceeded) as e:
        propagate(compile_step(trotter_step(p, 0.02)), source, p.n_modes, 1, max_rows=1000)
    assert e.value.rows > 1000 and e.value.budget == 1000
    assert e.value.out.shape == (1, 1) and e.value.record.peak_rows == e.value.rows
