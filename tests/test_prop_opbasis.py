"""The engine in the basis {1, c, c^dag, c^dag c} against matrices and the other engines."""
import numpy as np
import pytest

from rlm3d import prop_dict
from rlm3d.basis import Params
from rlm3d.exact2b import PairBasis
from rlm3d.hamiltonian import FermionTerm
from rlm3d.prop_opbasis import (apply_term, compile_step, compile_term, initial_operator, propagate,
                                readout, width)
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.trotter import trotter_step, trotter_terms
from rlm3d.tuning import wigner_couplings
from .helpers import Fock, max_abs

TERMS = [((1,), (1,)), ((0,), (3,)), ((2,), (4,)), ((1, 3), (1, 3)), ((0, 1), (2, 4)),
         ((0, 4), (1, 3)), ((1, 2), (1, 4)), ((0, 3), (2, 3)), ((0, 2), (2, 3))]


def matrix(F, op):
    """Matrix of an operator from the definition of the stored products."""
    out = F.total([])
    for k, x in op.items():
        m = x*F.one
        for j in range(F.n):
            if k >> j + F.n & 1:
                m = m @ F.cd[j]
            if k >> j & 1:
                m = m @ F.c[j]
        out = out + m
    return out


def setup(name, l_max, n_r):
    p = wigner_couplings(Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=0, c_t=0))
    ch = CHANNELS[name]
    source, _ = prop_dict.normalized_source(pair_source(p, ch, weight=ch.coupling(p)))
    B = PairBasis(p, (0, 2*ch.S_z, 2*ch.T_z))
    return p, source, B, B.vector(source)


@pytest.mark.parametrize("cre,ann", TERMS)
def test_every_product_against_matrices(cre, ann):
    """All 4^5 products on 5 modes, summed with random coefficients, for every kind of term."""
    F, rng = Fock(5), np.random.default_rng(1)
    op = {k: complex(*rng.normal(size=2)) for k in range(4**5)}
    M = matrix(F, op)
    tau, t = 0.7, FermionTerm(1.3, cre, ann)
    w, v = np.linalg.eigh(F.term(t).toarray())
    U = v @ np.diag(np.exp(-1j*tau*w)) @ v.conj().T
    assert apply_term(op, compile_term(t, tau, 5), 5) > 0
    assert max_abs(matrix(F, op).toarray() - U.conj().T @ M @ U) < 1e-11


def test_initial_operator_and_readout():
    F, rng = Fock(4), np.random.default_rng(2)
    source, sink = ({(a, b): rng.normal() for a in range(4) for b in range(a + 1, 4)} for _ in "ab")
    dag = [sum(s*(F.cd[a] @ F.cd[b]) for (a, b), s in x.items()) for x in (source, sink)]
    op = initial_operator(source)
    assert max_abs(matrix(F, op) - dag[0].conj().T) < 1e-14
    assert readout(op, sink) == pytest.approx(F.vac @ (dag[0].conj().T @ (dag[1] @ F.vac)))


@pytest.mark.parametrize("name", CHANNELS)
@pytest.mark.parametrize("w_max", [None, 2, 3])
def test_correlator_without_cutoff(name, w_max):
    """The correlator is exact for every maximum number of modes that is at least two."""
    p, source, B, v = setup(name, 0, 2)
    out, rec = propagate(compile_step(trotter_terms(p, 0.02), p.n_modes), source, p.n_modes, 4,
                         w_max=w_max)
    assert np.abs(out[:, 0] - B.trotter_correlator(v, v, 0.02, 4)[:, 0]).max() < 1e-11
    assert (rec.n_length > 0) == (w_max is not None)


@pytest.mark.parametrize("name", CHANNELS)
@pytest.mark.parametrize("l_max,n_r,steps", [(1, 1, 20), (1, 2, 5), (1, 3, 2)])
def test_complete_step_at_l_max_1(name, l_max, n_r, steps):
    p, source, B, v = setup(name, l_max, n_r)
    out, rec = propagate(compile_step(trotter_terms(p, 0.01), p.n_modes), source, p.n_modes, steps,
                         w_max=2, cut="term")
    assert np.abs(out[:, 0] - B.trotter_correlator(v, v, 0.01, steps)[:, 0]).max() < 1e-11
    assert rec.final_rows <= B.dim


def test_same_operator_as_the_majorana_engine():
    """Without truncation both engines give the same operator after the change of basis."""
    p, source, _, _ = setup("3S1", 0, 2)
    F, ops = Fock(p.n_modes), {}

    def keep(name):
        return lambda k, op, rec: ops.update({name: dict(op)})

    prop_dict.propagate(prop_dict.compile_step(trotter_step(p, 0.02)), source, p.n_modes, 1,
                        after_step=keep("majorana"))
    propagate(compile_step(trotter_terms(p, 0.02), p.n_modes), source, p.n_modes, 1,
              after_step=keep("products"))
    M = F.total(x*F.monomial(prop_dict.to_tuple(A)) for A, x in ops["majorana"].items())
    assert max_abs(M - matrix(F, ops["products"])) < 1e-11
    n = p.n_modes
    assert all((k & (1 << n) - 1).bit_count() - (k >> n).bit_count() == 2 for k in ops["products"])
    assert max(width(k, n) for k in ops["products"]) > 4


@pytest.mark.parametrize("cut", ["term", "factor"])
def test_cutoff_error_does_not_depend_on_w_max(cut):
    """The products on more than two modes do not contribute to the pair amplitudes."""
    p, source, B, v = setup("3S1", 0, 3)
    f = compile_step(trotter_terms(p, 0.02), p.n_modes)
    a, b = (propagate(f, source, p.n_modes, 4, delta=1e-2, w_max=w, cut=cut) for w in (2, None))
    assert np.abs(a[0] - b[0]).max() < 1e-13
    assert np.abs(a[0][:, 0] - B.trotter_correlator(v, v, 0.02, 4)[:, 0]).max() > 1e-6
    assert b[1].peak_rows > a[1].peak_rows
