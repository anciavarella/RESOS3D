"""The engine with rows in arrays against the dictionary engine and against the exact two-nucleon evolution."""
import numpy as np
import pytest

from rlm3d import prop_rows
from rlm3d.prop_dict import Readout, compile_step, initial_operator, rotate, truncate
from rlm3d.prop_dict import propagate as propagate_dict
from rlm3d.prop_rows import propagate
from rlm3d.records import RowBudgetExceeded, TimeBudgetExceeded, TruncationRecord
from rlm3d.sources import CHANNELS
from rlm3d.trotter import trotter_step
from .test_prop_dict import setup

EVEN = sum(1 << 2*j for j in range(64))


def unpaired(A):
    """Number of modes that carry one of their two Majorana operators."""
    return ((A ^ (A >> 1)) & EVEN).bit_count()


def last_operator(engine, f, source, p, steps, **kw):
    """Correlator, record, and the operator after the last step as a dictionary."""
    last = {}

    def after(k, op, record):
        if k == steps:
            last.update(op if isinstance(op, dict) else op.to_dict())

    out, rec = engine(f, source, p.n_modes, steps, after_step=after, **kw)
    return out, rec, last


def assert_same_operator(a, b):
    assert set(a) == set(b)
    assert max(abs(a[A] - b[A]) for A in a) < 1e-12


@pytest.mark.parametrize("l_max,n_r,delta,k_max,steps,cut", [
    (0, 2, 0.0, None, 10, "rotation"), (0, 2, 1e-4, None, 40, "rotation"), (0, 2, 1e-4, None, 40, "factor"),
    (0, 2, 1e-5, 6, 20, "rotation"), (0, 2, 1e-5, 6, 20, "factor"), (0, 2, 0.0, 4, 5, "factor"),
    (0, 3, 1e-4, None, 30, "rotation"), (1, 1, 1e-4, None, 4, "rotation"), (1, 1, 1e-3, None, 1, "factor"),
    (1, 5, 1e-4, None, 1, "rotation")])
def test_agreement_with_dictionary_engine(l_max, n_r, delta, k_max, steps, cut):
    """Equal correlators, operators, numbers of rows, and removed weights at equal truncation."""
    p, source, _, _ = setup("3S1", l_max, n_r)
    f = compile_step(trotter_step(p, 0.005))
    kw = dict(delta=delta, k_max=k_max, cut=cut)
    ref, rec_d, op_d = last_operator(propagate_dict, f, source, p, steps, **kw)
    out, rec, op = last_operator(propagate, f, source, p, steps, u_step=None, **kw)
    assert np.abs(out - ref).max() < 1e-12
    assert_same_operator(op, op_d)
    for name in ("final_rows", "peak_rows", "n_delta", "n_length"):
        assert getattr(rec, name) == getattr(rec_d, name)
    for name in ("abs_delta", "weight_delta", "abs_length", "weight_length"):
        assert getattr(rec, name) == pytest.approx(getattr(rec_d, name), rel=1e-9, abs=1e-300)
    assert rec.n_unpaired == 0


@pytest.mark.parametrize("name", CHANNELS)
def test_exact_without_truncation(name):
    """Without truncation the correlator is that of the exact Trotter evolution of the pair."""
    p, source, B, v = setup(name, 0, 2)
    out, rec = propagate(compile_step(trotter_step(p, 0.02)), source, p.n_modes, 5, u_step=None)
    assert np.abs(out[:, 0] - B.trotter_correlator(v, v, 0.02, 5)[:, 0]).max() < 1e-11
    assert rec.peak_rows == rec.final_rows == 8192
    assert rec.n_delta == rec.n_length == rec.n_unpaired == 0


def test_several_sinks():
    p, source, _, _ = setup("3S1", 0, 2)
    rng = np.random.default_rng(0)
    other = {modes: rng.normal() for modes in source}
    f = compile_step(trotter_step(p, 0.02))
    ref, _ = propagate_dict(f, source, p.n_modes, 3, sinks=[source, other], delta=1e-6)
    out, _ = propagate(f, source, p.n_modes, 3, sinks=[source, other], delta=1e-6, u_step=None)
    assert out.shape == (4, 2) and np.abs(out - ref).max() < 1e-12
    assert abs(out[3, 1] - out[3, 0]) > 1e-3


@pytest.mark.parametrize("u_max,delta", [(2, 0.0), (4, 0.0), (2, 1e-5), (4, 1e-5)])
def test_cap_on_unpaired_modes(u_max, delta):
    """The cap at the creation of a monomial is equal to its removal after the rotation in the dictionary engine."""
    p, source, B, v = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.01))
    removed = []

    def monitor(k, i, g, op, n_anti, n_new):
        for A in [A for A in op if unpaired(A) > u_max]:
            removed.append(abs(op.pop(A)))

    ref, _, op_d = last_operator(propagate_dict, f, source, p, 8, delta=delta, cut="rotation", monitor=monitor)
    out, rec, op = last_operator(propagate, f, source, p, 8, delta=delta, cut="rotation", u_max=u_max, u_step=None)
    assert np.abs(out - ref).max() < 1e-12
    assert_same_operator(op, op_d)
    assert max(map(unpaired, op)) <= u_max
    # a new monomial below the cutoff is counted for the cutoff and not for the cap
    assert 0 < rec.n_unpaired <= len(removed)
    if delta == 0:
        assert rec.n_unpaired == len(removed)
        assert rec.weight_unpaired == pytest.approx(sum(x*x for x in removed), rel=1e-9)
    free, _ = propagate(f, source, p.n_modes, 8, delta=delta, cut="rotation", u_step=None)
    exact = B.trotter_correlator(v, v, 0.01, 8)[:, 0]
    assert 1e-6 < np.abs(out[:, 0] - exact).max() < 0.1
    large, rec_large = propagate(f, source, p.n_modes, 8, delta=delta, cut="rotation", u_max=p.n_modes, u_step=None)
    assert np.abs(large - free).max() < 1e-14 and rec_large.n_unpaired == 0


@pytest.mark.parametrize("delta_inner,u_max,u_step", [(0.0, None, None), (1e-6, None, None), (1e-6, 4, 2)])
def test_cut_at_the_end_of_a_step(delta_inner, u_max, u_step):
    """The position "step", the inner cutoff, and the cap at the end of a step against rotate and truncate.

    The inner cutoff is below every coefficient of the source. Therefore, its application to all rows after
    every rotation is equal to its application to the rows that the rotation has changed.
    """
    p, source, _, _ = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.01))
    delta, steps = 1e-4, 6
    op, record = initial_operator(source), TruncationRecord()
    assert min(map(abs, op.values())) > delta
    for _ in range(steps):
        for factor in f:
            for g in factor:
                n_anti, _ = rotate(op, g)
                if u_max is not None:
                    for A in [A for A in op if unpaired(A) > u_max]:
                        del op[A]
                if n_anti:
                    truncate(op, delta_inner, None, record)
        truncate(op, delta, None, record)
        if u_step is not None:
            for A in [A for A in op if unpaired(A) > u_step]:
                del op[A]
    out, rec, last = last_operator(propagate, f, source, p, steps, delta=delta, cut="step",
                                   delta_inner=delta_inner, u_max=u_max, u_step=u_step)
    assert_same_operator(last, op)
    assert rec.final_rows == len(op)
    if u_max is None:       # with the cap, the engine counts a new monomial below the inner cutoff for the cutoff
        assert rec.n_delta == record.n_delta and rec.n_unpaired == 0
        assert rec.weight_delta == pytest.approx(record.weight_delta, rel=1e-9)
    else:
        assert rec.n_unpaired > 0


def test_arguments():
    p, source, _, _ = setup("3S1", 0, 1)
    f = compile_step(trotter_step(p, 0.02))
    with pytest.raises(ValueError):
        propagate(f, source, p.n_modes, 1, cut="term")
    with pytest.raises(ValueError):
        propagate(f, source, p.n_modes, 1, cut="rotation", delta=1e-3, delta_inner=1e-4)
    with pytest.raises(ValueError):
        propagate(f, source, p.n_modes, 1, cut="step", delta=1e-4, delta_inner=1e-3)


def test_pauses_and_growth_of_the_arrays(monkeypatch):
    """The result does not depend on the points at which the kernel returns or on the capacity."""
    p, source, _, _ = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.01))
    ref, rec_ref, op_ref = last_operator(propagate, f, source, p, 6, delta=1e-5, cut="rotation")
    monkeypatch.setattr(prop_rows, "VISIT_BUDGET", 500)
    monkeypatch.setattr(prop_rows.Rows, "__init__", lambda self, op, W, capacity=1024: _small(self, op, W))
    out, rec, op = last_operator(propagate, f, source, p, 6, delta=1e-5, cut="rotation")
    assert np.array_equal(out, ref)
    assert_same_operator(op, op_ref)
    assert (rec.final_rows, rec.peak_rows, rec.n_delta) == (rec_ref.final_rows, rec_ref.peak_rows, rec_ref.n_delta)


_INIT = prop_rows.Rows.__init__


def _small(self, op, W):
    """Rows with the smallest capacity that the source permits."""
    _INIT(self, op, W, capacity=1)


def test_budgets():
    p, source, _, _ = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.02))
    with pytest.raises(RowBudgetExceeded) as e:
        propagate(f, source, p.n_modes, 1, max_rows=1000)
    assert e.value.rows > 1000 and e.value.budget == 1000
    assert e.value.out.shape == (1, 1) and e.value.record.peak_rows == e.value.rows
    with pytest.raises(RowBudgetExceeded) as e_dict:
        propagate_dict(f, source, p.n_modes, 1, max_rows=1000)
    assert e.value.rows == e_dict.value.rows
    with pytest.raises(TimeBudgetExceeded) as e:
        propagate(f, source, p.n_modes, 3, max_seconds=0.0)
    assert e.value.out.shape == (1, 1)


def lost_run(l_max, n_r, steps, **kw):
    """Error of the correlator, the recorded amplitudes, and the states U^k O^dag |0> for k = 0, ..., steps."""
    p, source, B, v = setup("3S1", l_max, n_r)
    f = compile_step(trotter_step(p, 0.005))
    states = [(int(a), int(b)) for a, b in zip(B.a, B.b)]
    out, rec = propagate(f, source, p.n_modes, steps, lost=states, **kw)
    plain, rec_p = propagate(f, source, p.n_modes, steps, **kw)
    assert np.array_equal(out, plain) and rec.weight_delta == rec_p.weight_delta and rec_p.lost is None
    ket = B.trotter_correlator(v, np.eye(B.dim), 0.005, steps)
    return ket @ v - out[:, 0], rec.lost, ket


@pytest.mark.parametrize("l_max,n_r,steps,kw", [
    (0, 2, 40, dict(delta=1e-3, cut="step")), (0, 2, 40, dict(delta=1e-3, cut="factor")),
    (0, 2, 40, dict(k_max=4, cut="factor")), (0, 3, 2, dict(delta=1e-3, cut="step", u_step=2))])
def test_lost_amplitudes_give_the_error(l_max, n_r, steps, kw):
    """The recorded amplitudes with their later evolution are the error for the cutoff at the end of a step.

    At the position "factor" the evolution during the rest of the step is not included in evolved, so that the
    agreement is approximate. The bound does not depend on this evolution and holds for both positions.
    """
    err, lost, ket = lost_run(l_max, n_r, steps, **dict(u_step=None) | kw)
    assert lost.shape == (steps, ket.shape[1]) and np.abs(err).max() > 1e-6
    evolved = np.array([sum(lost[s - 1] @ ket[n - s] for s in range(1, n + 1)) for n in range(steps + 1)])
    bound = np.concatenate([[0], np.cumsum(np.linalg.norm(lost, axis=1))])
    if kw["cut"] == "step":
        assert np.abs(evolved - err).max() < 1e-12
    else:
        assert np.abs(evolved - err).max() < 0.2*np.abs(err).max()
    assert np.all(np.abs(err) <= bound + 1e-12)


def test_cap_at_the_end_of_a_step_is_exact():
    """The monomials with u > A at the end of a step do not contribute to the correlator at any later time."""
    err, lost, _ = lost_run(0, 2, 40, u_step=2)
    assert np.abs(err).max() < 1e-11 and np.abs(lost).max() == 0


@pytest.mark.parametrize("name", CHANNELS)
def test_default_cap(name):
    """The default is the cap at the number of nucleons, and it is exact without another truncation."""
    p, source, B, v = setup(name, 0, 2)
    f = compile_step(trotter_step(p, 0.02))
    out, rec, op = last_operator(propagate, f, source, p, 10)
    assert np.abs(out[:, 0] - B.trotter_correlator(v, v, 0.02, 10)[:, 0]).max() < 1e-11
    assert rec.n_unpaired > 0 and max(map(unpaired, op)) == 2 and rec.final_rows < 8192
    explicit, _ = propagate(f, source, p.n_modes, 10, u_step=2)
    assert np.array_equal(out, explicit)


def test_default_cap_for_three_nucleons():
    """The cap follows the number of nucleons of the source."""
    p, _, _, _ = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.02))
    source = {(0, 1, 2): 0.6, (0, 1, 6): 0.8}
    free, _ = propagate(f, source, p.n_modes, 5, u_step=None)
    out, _, op = last_operator(propagate, f, source, p, 5)
    assert np.abs(out - free).max() < 1e-11 and abs(out[5, 0] - out[0, 0]) > 1e-3
    assert max(map(unpaired, op)) == 3


def test_lost_amplitudes_after_every_rotation():
    """The amplitudes of the rotation cutoff against the dictionary engine with the same rule."""
    p, source, B, _ = setup("3S1", 0, 2)
    f = compile_step(trotter_step(p, 0.005))
    states = [(int(a), int(b)) for a, b in zip(B.a, B.b)]
    for kw in (dict(delta=1e-3), dict(delta=1e-3, k_max=4), dict(delta=1e-4, u_max=2)):
        _, rec = propagate(f, source, p.n_modes, 5, cut="rotation", lost=states, u_step=None, **kw)
        op, ref = initial_operator(source), []
        reads = [Readout({s: 1.0}, p.n_modes) for s in states]
        for k in range(5):
            total = np.zeros(len(states), complex)
            for g in (g for factor in f for g in factor):
                old = set(op)
                rotate(op, g)
                gone = {A: x for A, x in op.items() if abs(x) < kw["delta"] or A.bit_count() > kw.get("k_max", 99)
                        or (A not in old and unpaired(A) > kw.get("u_max", 99))}
                for A in gone:
                    del op[A]
                total += [r(gone) for r in reads]
            ref.append(total)
        assert np.abs(ref).max() > 1e-6
        assert np.allclose(rec.lost, ref, atol=1e-13)
