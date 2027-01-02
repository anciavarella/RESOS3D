"""Tests of time-dependent Hartree-Fock (TDHF_TDCC_PLAN.md, exact tests 3 and 5)."""
import numpy as np

from rlm3d.cluster_amplitudes import determinant
from rlm3d.collision_box import Box, TwoDeuterons
from rlm3d.tdhf import TDHF, boosted


def orbitals(box, components, seed=0):
    rng, out = np.random.default_rng(seed), np.zeros((len(components), box.N), complex)
    for s in set(components):
        n = np.flatnonzero(np.array(components) == s)
        out[n] = np.linalg.qr(rng.normal(size=(box.N, len(n))) + 1j*rng.normal(size=(box.N, len(n))))[0].T
    return out


def state(S, phi):
    return np.outer(S.pairs(determinant(phi[:2])), S.pairs(determinant(phi[2:])))


def test_observables_agree_with_the_state():
    box = Box((2, 2, 4), 1.3, ((0.0, -14.0), (-14.0, 0.0)), 0.0, 4.0)
    S, hf = TwoDeuterons(box), TDHF(box, (0, 0, 1, 1))
    phi = orbitals(box, (0, 0, 1, 1))
    a, b = hf.observables(phi), S.observables(state(S, phi))
    for k in a:
        assert np.abs(a[k] - b[k]).max() < 1e-10, k
    assert abs(hf.energy(phi) - a["energy"]) < 1e-10


def test_free_nucleons_and_conservation():
    free = Box((2, 2, 4), 1.3, ((0.0, 0.0), (0.0, 0.0)), 0.0, 4.0)
    S, hf, phi = TwoDeuterons(free), TDHF(free, (0, 0, 1, 1)), orbitals(free, (0, 0, 1, 1))
    assert np.linalg.norm(state(S, hf.evolve(phi, 0.05, 6)) - S.evolve(state(S, phi), 0.05, 6)) < 1e-10
    g = tuple(tuple(0.0 if i == j else -12.0 for j in range(4)) for i in range(4))
    box, comp = Box((2, 2, 4), 1.3, g, 5.0, 4.0), (0, 0, 1, 1, 2, 2, 3, 3)
    hf, phi = TDHF(box, comp), orbitals(box, comp)
    errors = [abs(hf.energy(hf.evolve(phi, 0.2/n, n)) - hf.energy(phi)) for n in (40, 80)]
    assert errors[1] < 1e-2 and errors[1] < errors[0]/3


def test_minimum_is_stationary():
    g = tuple(tuple(0.0 if i == j else -12.0 for j in range(4)) for i in range(4))
    box = Box((4, 4, 4), 1.3, g, 7.0, 4.0)
    hf = TDHF(box, (0, 1, 2, 3))
    phi, E = hf.minimum(np.exp(-0.5*((box.x - 2)**2).sum(axis=1)))
    assert E < 0 and abs(hf.energy(phi) - E) < 1e-10
    later = hf.evolve(phi + 0j, 0.002, 100)
    assert abs(abs(np.vdot(phi[0], later[0])) - 1) < 1e-5
    fast = boosted(box, phi, 2, 0.2)
    assert hf.energy(fast) > E and np.abs(np.abs(fast) - np.abs(phi)).max() < 1e-12
