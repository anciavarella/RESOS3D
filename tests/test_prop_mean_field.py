"""The replacement of removed monomials by shorter ones, against matrices, dictionaries, and the exact evolution."""
import numpy as np
import pytest

from rlm3d import prop_rows
from rlm3d.prop_dict import compile_step, initial_operator, make_generator, to_mask, to_tuple
from rlm3d.prop_mean_field import (LOCAL, REPLACE, merge_singles, pairs_and_singles, product, propagate, propagate_dict,
                                   remaining_modes, replacement, strip)
from rlm3d.records import RowBudgetExceeded, TimeBudgetExceeded
from rlm3d.sources import CHANNELS
from rlm3d.trotter import trotter_step
from .helpers import Fock, max_abs
from .test_prop_dict import setup

EVEN = sum(1 << 2*j for j in range(64))


def matrix(F, terms):
    return F.total(x*F.monomial(to_tuple(A)) for A, x in terms)


def random_monomial(rng, n):
    return to_mask(sorted(rng.choice(2*n, rng.integers(1, 2*n + 1), replace=False).tolist()))


def factor_matrix(F, factor):
    """Product of the rotations exp(-i theta Gamma) of a list of generators."""
    V = F.one
    for g in factor:
        theta = np.arctan2(g.sin, g.cos)/2
        V = V @ (np.cos(theta)*F.one - 1j*np.sin(theta)*F.monomial(to_tuple(g.mask)))
    return V


def bra(F, M):
    return max_abs(F.vac.conj().T @ M)


def test_replacements_on_the_vacuum():
    """<0| Z_k = <0| and <0| gamma_{2j+1} = -i <0| gamma_{2j}, with the signs of the monomials."""
    F, rng = Fock(5), np.random.default_rng(0)
    for _ in range(60):
        A = random_monomial(rng, 5)
        rem = pairs_and_singles(A, EVEN)[0]
        M = matrix(F, [(A, 1.0)])
        assert bra(F, M - matrix(F, [strip(A, 1.0, rem)])) < 1e-13
        B = merge_singles(*strip(A, 1.0, rem), -1, EVEN)
        assert bra(F, M - matrix(F, [B])) < 1e-13 and not B[0] & (EVEN << 1)
        g = make_generator(tuple(sorted(rng.choice(10, 4, replace=False).tolist())), 0.3)
        phase, C = product(g, A)
        assert max_abs(matrix(F, [(g.mask, 1.0)]) @ M - matrix(F, [(C, phase)])) < 1e-13


@pytest.mark.parametrize("field", [0.0, 0.2])
def test_first_order_in_the_fluctuations(field):
    """prod Z = prod (z + dZ) with all products of two or more dZ removed."""
    F, z = Fock(4), 1 - 2*field
    A = to_mask((0, 1, 2, 3, 4, 6, 7))      # three modes with two operators and one with one operator
    Zs = [F.monomial((2*k, 2*k + 1)) for k in (0, 1, 3)]
    Zs = [Z*(F.vac.conj().T @ Z @ F.vac).item() for Z in Zs]     # sign such that Z = 1 on the vacuum
    c = F.monomial((4,))
    assert max_abs(Zs[0] @ Zs[1] @ Zs[2] @ c - F.monomial(to_tuple(A))) < 1e-13
    first = (z**3*F.one + z**2*sum(Z - z*F.one for Z in Zs)) @ c
    assert max_abs(first - matrix(F, replacement(A, 1.0, [], "first", z, 99, EVEN))) < 1e-13
    assert max_abs(z**3*c - matrix(F, replacement(A, 1.0, [], "mean", z, 99, EVEN))) < 1e-13
    # with a length cap of two the terms with one Z_k are too long
    assert replacement(A, 1.0, [], "first", z, 2, EVEN) == replacement(A, 1.0, [], "mean", z, 2, EVEN)


def test_rotated_vacuum():
    """The correction for the rest of a factor is exact for one rotation and of second order for several."""
    p, _, _, _ = setup("3S1", 0, 1)
    F, seen = Fock(p.n_modes), 0
    for dt in (0.02, 0.01):
        errors = []
        for factor in compile_step(trotter_step(p, dt)):
            for i in range(1, len(factor)):
                rest = factor[i:]
                Vd = factor_matrix(F, rest).conj().T
                for A in (random_monomial(np.random.default_rng(s), p.n_modes) for s in range(12)):
                    rem = pairs_and_singles(A, EVEN)[0]
                    M = matrix(F, [(A, 1.0)])
                    if not rem:
                        continue
                    n = sum((g.mask & rem).bit_count() % 2 for g in rest)
                    e = {r: bra(F, Vd @ (M - matrix(F, replacement(A, 1.0, rest, r, 1.0, 99, EVEN)))) for r in ("mean", "rotated")}
                    if n == 0:
                        assert max(e.values()) < 1e-13
                    elif n == 1 and not pairs_and_singles(product(next(g for g in rest if (g.mask & rem).bit_count() % 2),
                                                                  A ^ rem)[1], EVEN)[0]:
                        assert e["rotated"] < 1e-13 < 1e-6 < e["mean"]
                        seen += 1
                    else:
                        errors.append(e["rotated"])
        if dt == 0.02:
            coarse = max(errors)
    assert seen > 0 and max(errors) < 0.3*coarse


@pytest.mark.parametrize("l_max,n_r,steps,kw", [
    (0, 2, 20, dict(delta=1e-4)), (0, 3, 10, dict(delta=1e-4)), (0, 2, 10, dict(delta=1e-5, u_max=4)),
    (0, 2, 5, dict()), (1, 1, 4, dict(delta=1e-4)), (1, 5, 1, dict(delta=1e-4))])
def test_deletion_agrees_with_prop_rows(l_max, n_r, steps, kw):
    p, source, _, _ = setup("3S1", l_max, n_r)
    f = compile_step(trotter_step(p, 0.005))
    ref, rec_ref = prop_rows.propagate(f, source, p.n_modes, steps, cut="rotation", **kw)
    out, rec = propagate(f, source, p.n_modes, steps, **kw)
    assert np.abs(out - ref).max() < 1e-12
    # a new monomial that is below the cutoff and above the cap u_max is counted for the cap here
    assert rec.final_rows == rec_ref.final_rows
    assert rec.n_delta + rec.n_unpaired == rec_ref.n_delta + rec_ref.n_unpaired
    assert rec.weight_delta + rec.weight_unpaired == pytest.approx(rec_ref.weight_delta + rec_ref.weight_unpaired, rel=1e-9)
    if "u_max" not in kw:
        assert rec.n_delta == rec_ref.n_delta


@pytest.mark.parametrize("replace", REPLACE)
@pytest.mark.parametrize("local", LOCAL)
@pytest.mark.parametrize("kw", [dict(delta=1e-4), dict(delta=1e-4, u_factor=True), dict(delta=1e-5, k_max=4),
                                dict(k_max=6, u_factor=True, u_max=4), dict(delta=1e-3, field=0.1)])
def test_kernel_agrees_with_dictionaries(replace, local, kw):
    if kw.get("field") and replace not in ("mean", "first"):
        kw = dict(delta=1e-3)
    for l_max, n_r, steps in ((0, 2, 2), (1, 1, 1)):
        if l_max and set(kw) != {"delta", "u_factor"}:       # one rule at the larger size
            continue
        p, source, _, _ = setup("3S1", l_max, n_r)
        f = compile_step(trotter_step(p, 0.02))
        last = {}

        def after(name):
            return lambda k, op, rec: last.update({name: dict(op) if isinstance(op, dict) else op.to_dict()})

        ref = propagate_dict(f, source, p.n_modes, steps, replace=replace, local=local, after_step=after("d"), **kw)
        out, rec = propagate(f, source, p.n_modes, steps, replace=replace, local=local, after_step=after("r"), **kw)
        assert np.abs(out - ref).max() < 1e-12
        a, b = last["d"], last["r"]
        assert set(a) == set(b) and max(abs(a[A] - b[A]) for A in a) < 1e-12
        if local is None:       # with local, few or no monomials with a Z_k are left for the replacement
            assert (rec.n_replaced > 0) == (replace is not None)


@pytest.mark.parametrize("name", CHANNELS)
@pytest.mark.parametrize("kw", [dict(local="paired"), dict(local="all"), dict(u_factor=True)])
def test_exact_replacements(name, kw):
    """The local replacements and the cap at the end of a factor do not change the correlator."""
    last = {}
    for l_max, n_r, steps in ((0, 2, 20), (1, 1, 3)):
        p, source, B, v = setup(name, l_max, n_r)
        if l_max and not kw.get("local"):
            continue
        out, _ = propagate(compile_step(trotter_step(p, 0.02)), source, p.n_modes, steps,
                             after_step=lambda k, op, r: last.update(n=(np.abs(op.coef[:op.n]) > 1e-14).sum()), **kw)
        exact = B.trotter_correlator(v, v, 0.02, steps)[:, 0]
        assert np.abs(out[:, 0] - exact).max() < 1e-11
        if kw.get("local") == "all":        # one monomial for each amplitude of the pair, apart from rounding
            assert 0 < last["n"] <= B.dim


def test_exact_replacements_for_three_nucleons():
    p, _, _, _ = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.02))
    source = {(0, 1, 2): 0.6, (0, 1, 6): 0.8}
    ref, _ = prop_rows.propagate(f, source, p.n_modes, 5, u_step=None)
    assert abs(ref[5, 0] - ref[0, 0]) > 1e-3
    for local in ("paired", "all"):
        out, _ = propagate(f, source, p.n_modes, 5, local=local)
        assert np.abs(out - ref).max() < 1e-11


def test_field_of_one_half_is_the_deletion():
    """With z = 0 only monomials that a rule selects are removed, without a new monomial."""
    p, source, _, _ = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.01))
    ref, _ = propagate(f, source, p.n_modes, 10, delta=1e-4)
    out, rec = propagate(f, source, p.n_modes, 10, delta=1e-4, replace="mean", field=0.5)
    assert np.array_equal(out, ref) and rec.n_replaced == 0


def test_replacement_reduces_the_error():
    p, source, B, v = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.005))
    exact = B.trotter_correlator(v, v, 0.005, 100)[:, 0]
    err = {r: np.abs(propagate(f, source, p.n_modes, 100, delta=1e-4, replace=r)[0][:, 0] - exact).max()
           for r in (None, "mean")}
    assert err["mean"] < 0.05*err[None]


def test_lost_amplitudes():
    """The record is that of prop_rows for the deletion, and it does not change the result."""
    p, source, B, _ = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.005))
    states = [(int(a), int(b)) for a, b in zip(B.a, B.b)]
    kw = dict(delta=1e-3, lost=states)
    _, ref = prop_rows.propagate(f, source, p.n_modes, 5, cut="rotation", **kw)
    _, rec = propagate(f, source, p.n_modes, 5, **kw)
    assert np.allclose(rec.lost, ref.lost, atol=1e-13) and np.abs(ref.lost).max() > 1e-6
    out, rec = propagate(f, source, p.n_modes, 5, replace="mean", **kw)
    plain, _ = propagate(f, source, p.n_modes, 5, replace="mean", delta=1e-3)
    assert np.array_equal(out, plain) and np.abs(rec.lost).max() < np.abs(ref.lost).max()


def test_arguments_and_budgets():
    p, source, _, _ = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.02))
    for kw in (dict(replace="z"), dict(local="z"), dict(field=0.1), dict(replace="merge", field=0.1)):
        with pytest.raises(ValueError):
            propagate(f, source, p.n_modes, 1, **kw)
    with pytest.raises(RowBudgetExceeded) as e:
        propagate(f, source, p.n_modes, 1, max_rows=1000)
    assert e.value.out.shape == (1, 1) and e.value.record.peak_rows > 1000
    with pytest.raises(TimeBudgetExceeded):
        propagate(f, source, p.n_modes, 3, max_seconds=0.0)
    assert remaining_modes([], EVEN) == ([], True) and initial_operator(source)
