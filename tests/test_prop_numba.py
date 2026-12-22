"""The fast engine against dense matrices, the pair evolution, and the dictionary engine."""
import itertools
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply

from rlm3d import prop_opbasis
from rlm3d.basis import Params
from rlm3d.exact2b import PairBasis
from rlm3d.hamiltonian import hamiltonian_terms
from rlm3d.prop_dict import normalized_source
from rlm3d.prop_numba import NucleonBasis, propagate, quantum_number_codes, subsets
from rlm3d.records import RowBudgetExceeded, TimeBudgetExceeded
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.trotter import trotter_terms
from rlm3d.tuning import wigner_couplings
from .helpers import Fock, max_abs


def setup(name, l_max, n_r):
    p = wigner_couplings(Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=0, c_t=0))
    ch = CHANNELS[name]
    source, _ = normalized_source(pair_source(p, ch, weight=ch.coupling(p)))
    B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
    return p, source, B, B.vector(source)


def test_subsets():
    codes = np.arange(7)**2
    s, c = subsets(7, 3, codes)
    assert [tuple(x) for x in s] == list(itertools.combinations(range(7), 3))
    assert np.array_equal(c, codes[s].sum(axis=1))
    t, _ = subsets(7, 3, codes, target=25 + 4 + 1)
    assert [tuple(x) for x in t] == [x for x in itertools.combinations(range(7), 3)
                                     if sum(codes[list(x)]) == 30]


@pytest.mark.parametrize("A,seed", [(1, 0), (2, 1), (3, 2), (3, 3), (4, 4), (5, 5)])
@pytest.mark.parametrize("form", ["grouped", "fermion"])
def test_against_fock_space(A, seed, form):
    """Hamiltonian, Trotter step, and correlators for A nucleons on 8 modes, with random sources."""
    p = Params(a=1.0, n_r=2, l_max=0, omega=8.0, c_s=(-300.0, -420.0), c_t=(40.0, 75.0),
               n_nucleons=max(A, 1))
    rng, F = np.random.default_rng(seed), Fock(p.n_modes)
    B = NucleonBasis(p, sorted(rng.choice(p.n_modes, A, replace=False).tolist()))
    codes = quantum_number_codes(p)
    assert all(codes[s].sum() == B.target for s in B.states)
    kets = []
    for s in B.states:
        x = F.vac
        for m in s[::-1]:
            x = F.cd[m] @ x
        kets.append(x)
    K = np.array(kets).T
    H = F.total(F.term(t) for t in hamiltonian_terms(p))
    assert max_abs(K.conj().T @ (H @ K) - B.hamiltonian().toarray()) < 1e-10
    v, w = rng.normal(size=(2, B.dim))
    dt, y, ref = 0.02, K @ v, [w @ v]
    factors = trotter_terms(p, dt, form)
    for _ in range(3):
        for terms, tau in factors:
            for t in terms:
                y = expm_multiply(-1j*tau*F.term(t).tocsc(), y, traceA=0)
        ref.append(w @ (K.conj().T @ y))
    out, rec = propagate(B.step(dt, form), v, 3, sinks=w)
    assert np.abs(out[:, 0] - ref).max() < 1e-11*max(1, np.abs(ref).max())
    assert rec.n_delta == 0


@pytest.mark.parametrize("name", CHANNELS)
@pytest.mark.parametrize("l_max,n_r,steps", [(0, 5, 50), (1, 5, 50), (2, 2, 20)])
def test_against_the_pair_evolution(name, l_max, n_r, steps):
    p, source, B, v = setup(name, l_max, n_r)
    N = NucleonBasis(p, next(iter(source)))
    assert N.dim == B.dim
    out, _ = propagate(N.step(0.005), N.vector(source), steps)
    assert np.abs(out[:, 0] - B.trotter_correlator(v, v, 0.005, steps)[:, 0]).max() < 1e-11


@pytest.mark.parametrize("name", CHANNELS)
@pytest.mark.parametrize("l_max,n_r,delta", [(0, 3, 1e-2), (1, 3, 1e-3), (1, 2, 1e-2)])
def test_cutoff_against_the_dictionary_engine(name, l_max, n_r, delta):
    p, source, B, v = setup(name, l_max, n_r)
    N = NucleonBasis(p, next(iter(source)))
    a, ra = propagate(N.step(0.01), N.vector(source), 10, delta=delta)
    f = prop_opbasis.compile_step(trotter_terms(p, 0.01), p.n_modes)
    b, rb = prop_opbasis.propagate(f, source, p.n_modes, 10, delta=delta, w_max=2, cut="term")
    assert np.abs(a - b).max() < 1e-12
    assert ra.final_rows == rb.final_rows
    # The record of the dictionary engine contains products on more than two modes, so the removed
    # weight is compared with a direct evolution of the pair amplitudes.
    y, removed = v.astype(complex), []
    for _ in range(10):
        for terms, tau in trotter_terms(p, 0.01):
            for t in terms:
                i, j, h = B.elements(t)
                if t.diagonal:
                    y[i] *= np.exp(-1j*tau*h)
                else:
                    y[i], y[j] = (np.cos(tau*h)*y[i] - 1j*np.sin(tau*h)*y[j],
                                  np.cos(tau*h)*y[j] - 1j*np.sin(tau*h)*y[i])
                small = (np.abs(y) < delta) & (y != 0)
                removed += list(np.abs(y[small]))
                y[small] = 0
    assert ra.n_delta == len(removed) > 0
    assert ra.abs_delta == pytest.approx(sum(removed), rel=1e-9)
    assert ra.weight_delta == pytest.approx(sum(np.square(removed)), rel=1e-9)
    assert np.abs(a[:, 0] - B.trotter_correlator(v, v, 0.01, 10)[:, 0]).max() > 1e-6


def test_three_nucleons_at_l_max_1():
    """Second-order convergence of the Trotter step to the exact evolution, and the norm."""
    p, _, _, _ = setup("3S1", 1, 2)
    p = replace(p, n_nucleons=3)
    N = NucleonBasis(p, (0, 1, 2))
    v = N.vector({(0, 1, 2): 0.6, (16, 17, 18): 0.8})
    exact = v @ expm_multiply(-1j*0.04*N.hamiltonian().tocsc(), v.astype(complex))
    err, norm = [], []
    for n in (4, 8, 16):
        out, _ = propagate(N.step(0.04/n), v, n, after_step=lambda k, y, r: norm.append(
            np.linalg.norm(y)))
        err.append(abs(out[-1, 0] - exact))
    assert np.allclose(norm, 1, atol=1e-12)
    assert all(math.log2(err[k]/err[k + 1]) == pytest.approx(2, abs=0.15) for k in range(2))


def test_budgets():
    p, source, _, _ = setup("3S1", 0, 3)
    N = NucleonBasis(p, next(iter(source)))
    with pytest.raises(TimeBudgetExceeded) as e:
        propagate(N.step(0.01), N.vector(source), 10, max_seconds=0)
    assert e.value.out.shape == (2, 1)
    with pytest.raises(RowBudgetExceeded):
        N.pairs([t for g, _ in trotter_terms(p, 0.01) for t in g], max_pairs=3)
