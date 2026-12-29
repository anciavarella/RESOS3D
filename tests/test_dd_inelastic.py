"""Inelastic scattering of two deuterons on the cubic lattice (DD_SCATTERING_PLAN.md).

The tests with the mark todo are the specification of functions that are not written. The mark is strict, so that it has to be removed when the function is written.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rlm3d.cubic import CubicParams, lattice_params
from rlm3d.dd_amplitudes import Packet, amplitude, channel_probability, image_time, inclusive_breakup, on_shell, packet_s_matrix, packet_weights, s_matrix
from rlm3d.dd_channels import CHANNELS, SPIN_COUPLING, channel_state, density_of_states, local_pairs, local_state, scattering_params, shells, triton_state, tune_three_body
from rlm3d.dd_cubic import DeuteronPair, PairAmplitude
from rlm3d.dd_exact import FourNucleons
from rlm3d.dd_truncated import HALF, TRUNCATIONS, correlators, parse

todo = pytest.mark.xfail(raises=NotImplementedError, strict=True)
ROOT = Path(__file__).resolve().parents[1]


def test_names_of_the_truncations():
    assert len(set(TRUNCATIONS)) == len(TRUNCATIONS) == 29 and set(HALF) <= set(TRUNCATIONS)
    assert all(parse(x).name == x for x in TRUNCATIONS)
    x = parse("separate:5:transition+half")
    assert (x.engine, x.size, x.field, x.half) == ("separate", 5, "transition", True)
    assert parse("majorana:6").field is None and parse("majorana-mean:4").field == "mean"
    for name in ("majorana:5", "majorana-:4", "majorana-x:4", "separate:4:vacuum", "separate:3:none", "pair:3:vacuum", "pair:3", "pair:3:none+", "pair:3:none+x", "x:4", ""):
        with pytest.raises(ValueError):
            parse(name)


def test_arguments():
    p = lattice_params(4.0, 2)
    assert all(np.isclose(sum(x*x for x in c.values()), 1) for c in SPIN_COUPLING.values()) and set(CHANNELS.values()) == set(SPIN_COUPLING)
    for call in (lambda: FourNucleons(p, 1), lambda: FourNucleons(lattice_params(4.0, 2, d_3=1.0), 2), lambda: shells(p, "dpn"), lambda: shells(p, "x"), lambda: scattering_params(4.0, 2, 1),
                 lambda: Packet(4.0, 1.0, 0.0), lambda: correlators(p, 2, "pair:3:none", "x", [], [], 0.1, 1)):
        with pytest.raises(ValueError):
            call()


def test_script():
    run = lambda *x: subprocess.run([sys.executable, str(ROOT/"scripts/measure_dd_inelastic.py"), *x], capture_output=True, text=True)
    assert run("--help").returncode == 0
    r = run("exact", "4", "3", "2")
    assert r.returncode == 1 and "DD_SCATTERING_PLAN.md" in r.stderr


# Channels

@todo
def test_triton():
    """The energy against reports/dd_inelastic/triton_check.txt, where the Hamiltonian was compared with that of cubic.py."""
    p = lattice_params(3.0, 3, d_3=17.0*3.0**6)
    E, a, b = triton_state(p)
    assert E == pytest.approx(-8.34094963, abs=1e-6)
    assert np.sum(a**2 + b**2) == pytest.approx(1) and np.allclose(b, -b.T)
    q = scattering_params(3.0, 4, 0)
    assert q.d_3/q.a**6 == pytest.approx(17.378, abs=0.01)
    assert tune_three_body(q) == pytest.approx(q.d_3, rel=1e-6)


@todo
@pytest.mark.parametrize("channel", ["dd", "dd0", "tp"])
def test_channel_states(channel):
    """The state is real and does not vanish, and the momenta of all shells are those of the box."""
    p = scattering_params(4.0, 3, CHANNELS[channel])
    s = shells(p, channel)
    assert sum(x.n for x in s) == p.n_sites
    assert np.all(np.diff([x.energy for x in s]) > 0)
    v = channel_state(p, channel, s[0])
    assert np.isrealobj(v) and np.vdot(v, v) > 0
    if channel == "dd":       # half of the norm of DeuteronPair, 1 without the exchange
        assert np.vdot(v, v) == pytest.approx(0.70821, abs=1e-3)


@todo
def test_density_of_states():
    """For small momenta rho = mu q/(2 pi^2 hbar^2) with the kinetic masses of the clusters."""
    p = scattering_params(4.0, 4, 2)
    rho, q = density_of_states(p, "dd", 0.05)
    assert rho.real == pytest.approx(q.real**3/(4*np.pi**2*0.05), rel=0.05)


@todo
def test_local_pairs():
    """Two deuterons with S = 0 at one site are the four nucleons at this site, and those with S = 2 vanish."""
    p = lattice_params(4.0, 2)
    assert len(local_pairs(p, 2, (0, 0, 1))) == 1
    assert len(local_pairs(p, 0, (0, 0, 1))) == 6
    assert local_pairs(p, 2, (0, 0, 0)) == []


# Exact reference

@todo
def test_exact_two_deuterons_with_spin_two():
    """The Hamiltonian and the amplitude at zero momentum against dd_cubic.py."""
    p = lattice_params(4.0, 3)
    X, D = FourNucleons(p, 2), DeuteronPair(p)
    assert np.allclose(np.squeeze(X.apply(D.source[None])), D.apply(D.source), atol=1e-10)
    A = PairAmplitude(p, D.E_d, *D.lanczos(100))
    v = channel_state(p, "dd", shells(p, "dd")[0])
    z = np.array([2j, 1 + 4j])
    G = X.resolvent([v], [v], z + 2*D.E_d)[:, 0, 0]
    assert np.allclose(p.n_sites*p.a**3*(z**2*G - z*np.vdot(v, v)), A.T(z), rtol=1e-6)


@todo
def test_exact_with_spin_zero():
    """The Hamiltonian is symmetric. The comparison with NucleonBasis for L = 2 (section "Exact reference" of the plan) is added here."""
    p = CubicParams(4.0, 2, -700.0, 60.0, 3.0e4)
    X, rng = FourNucleons(p, 0), np.random.default_rng(1)
    a, b = rng.normal(size=(2, 3, 8, 8, 8))
    X.apply(a)
    assert np.vdot(a, X.apply(b)) == pytest.approx(np.vdot(X.apply(a), b))


@todo
def test_correlators_are_symmetric():
    p = scattering_params(4.0, 2, 0)
    X = FourNucleons(p, 0)
    v = [channel_state(p, c, shells(p, c)[0]) for c in ("dd0", "tp")]
    C = X.correlators(v, v, 0.05*np.arange(5))
    assert np.allclose(C, C.transpose(0, 2, 1), atol=1e-10)


# Truncations

@todo
@pytest.mark.parametrize("S", [2, 0])
@pytest.mark.parametrize("source", ["local", "deuteron"])
@pytest.mark.parametrize("name", ["majorana:4", "majorana-mean:4", "separate:5:separate", "pair:3:second", "pair:3:none+half"])
def test_truncations_at_early_times(name, source, S):
    """The correlators at t = 0 are exact, and the error at an early time is small."""
    p = scattering_params(4.0, 2, S)
    channel = "dd" if S == 2 else "dd0"
    s = shells(p, channel)[:1]
    final = [channel_state(p, channel, s[0])]
    C, record = correlators(p, S, name, source, final, s if source == "deuteron" else [(0, 0, 1)], 0.0025, 4)
    initial = [channel_state(p, channel, s[0]) if source == "deuteron" else local_state(p, S, (0, 0, 1))]
    ref = FourNucleons(p, S).correlators(final, initial, 0.0025*np.arange(5), dt=0.0025)
    assert np.allclose(C[0], ref[0], atol=1e-10)
    # the deletion of Majorana monomials has an error of the first order in t
    assert np.abs(C[-1] - ref[-1]).max() < (0.5 if name == "majorana:4" else 0.05)*np.abs(ref[0]).max()


# Amplitudes

@todo
def test_amplitude_without_an_interaction():
    t, E = np.linspace(0, 40, 40001), np.array([0.0, 2.0])
    C = np.exp(-1j*t[:, None]*E)[:, :, None]*np.eye(2)
    assert np.abs(amplitude(t, C, E, E, np.array([1 + 1j]))).max() < 1e-3


@todo
def test_unitarity_of_two_channels():
    """An amplitude from a real symmetric K matrix gives a unitary S matrix below the breakup."""
    p = scattering_params(4.0, 4, 0)
    c, E = ("dd0", "tp"), 1.0
    rho = np.array([density_of_states(p, x, E)[0].real for x in c])
    K = np.array([[-300.0, 200.0], [200.0, 100.0]])
    S = s_matrix(p, np.linalg.inv(np.linalg.inv(K) + 1j*np.pi*np.diag(rho)), c, E)
    assert np.allclose(S.conj().T @ S, np.eye(2), atol=1e-10)


@todo
def test_interpolation():
    p = scattering_params(4.0, 4, 2)
    s = shells(p, "dd")[:3]
    T = np.array([[np.sqrt(x.n*y.n) for y in s] for x in s])/(p.L*p.a)**3
    assert on_shell(p, T, s, s, ("dd", "dd"), 1 + 1j, 2) == pytest.approx(1.0)


@todo
def test_breakup_is_a_probability():
    p = scattering_params(4.0, 3, 2)
    assert inclusive_breakup(p, np.zeros(4), np.arange(4.0), shells(p, "dd")[0], 5.0, 2.0) == 0


@todo
def test_packets():
    """Two clusters without an interaction have S = 1, and the packet stays in its channel. The box and the time are those for which reports/dd_inelastic/free_packet_check.txt gives 1.01 + 0.05 i."""
    p = scattering_params(4.0, 12, 2)
    s, t = shells(p, "dd"), np.linspace(0, 11.8, 3001)
    a, b = Packet(14.0, 4.0, 0.3), Packet(14.0, 4.0, 0.3, incoming=False)
    (g_i, eta_i), (g_f, eta_f) = packet_weights(p, "dd", a, s), packet_weights(p, "dd", b, s)
    C = np.array([np.diag(np.exp(-1j*np.array([x.energy for x in s])*u)) for u in t])
    assert np.allclose(channel_probability(C, g_i), 1)
    assert abs(packet_s_matrix(t, C, g_f, g_i, eta_f, eta_i, 0.77)) == pytest.approx(1, abs=0.15)
    assert 3.0 < image_time(p, "dd", a) < 11.8
