"""Inelastic scattering of two deuterons on the cubic lattice (DD_SCATTERING_PLAN.md)."""
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply

from rlm3d.cubic import N_DOWN, N_UP, P_DOWN, P_UP, CubicParams, hamiltonian_terms, lattice_params, point_nucleons, product_source
from rlm3d.dd_amplitudes import Packet, amplitude, channel_probability, image_time, inclusive_breakup, on_shell, packet_s_matrix, packet_weights, s_matrix, spectral_amplitude
from rlm3d.dd_channels import CHANNELS, SPIN_COUPLING, breakup_energies, channel_state, density_of_states, local_pairs, local_state, scattering_params, shells, triton_state, tune_three_body
from rlm3d.dd_cubic import DeuteronPair, PairAmplitude, deuteron_energy
from rlm3d.dd_exact import FourNucleons, Overlaps
from rlm3d.dd_product import product_bra
from rlm3d.dd_truncated import HALF, TRUNCATIONS, LocalPairs, correlators, parse
from rlm3d.pair_sparse import SparsePair, pair_product, spin_zero
from rlm3d.prop_cubic import CubicPropagation
from rlm3d.separate_field import SparseSectors, evolve
from rlm3d.separate_sparse import SparseOperators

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
    r = run("truncate", "4", "2", "2", "--source", "local", "--truncations", "x:4")
    assert r.returncode == 1 and "unknown truncation" in r.stderr


# Channels

def test_triton():
    """The energy against reports/dd_inelastic/triton_check.txt, where the Hamiltonian was compared with that of cubic.py."""
    p = lattice_params(3.0, 3, d_3=17.0*3.0**6)
    E, a, b = triton_state(p)
    assert E == pytest.approx(-8.34094963, abs=1e-6)
    assert np.sum(a**2 + b**2) == pytest.approx(1) and np.allclose(b, -b.T)
    q = scattering_params(3.0, 4, 0)
    assert q.d_3/q.a**6 == pytest.approx(17.378, abs=0.01)
    assert tune_three_body(q) == pytest.approx(q.d_3, rel=1e-6)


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


def test_density_of_states():
    """For small momenta rho = mu q/(2 pi^2 hbar^2) with the kinetic masses of the clusters."""
    p = scattering_params(4.0, 4, 2)
    rho, q = density_of_states(p, "dd", 0.05)
    assert rho.real == pytest.approx(q.real**3/(4*np.pi**2*0.05), rel=0.05)


def test_local_pairs():
    """Two deuterons with S = 0 at one site are the four nucleons at this site, and those with S = 2 vanish."""
    p = lattice_params(4.0, 2)
    assert len(local_pairs(p, 2, (0, 0, 1))) == 1
    assert len(local_pairs(p, 0, (0, 0, 1))) == 6
    assert local_pairs(p, 2, (0, 0, 0)) == []


# Exact reference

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


def test_exact_with_spin_zero():
    """The Hamiltonian is symmetric."""
    p = CubicParams(4.0, 2, -700.0, 60.0, 3.0e4)
    X, rng = FourNucleons(p, 0), np.random.default_rng(1)
    a, b = rng.normal(size=(2, 3, 8, 8, 8))
    X.apply(a)
    assert np.vdot(a, X.apply(b)) == pytest.approx(np.vdot(X.apply(a), b))


@pytest.mark.parametrize("S", [2, 0])
def test_exact_against_the_basis_of_all_positions(S):
    """The states, the Hamiltonian with C_T and D, the spectrum of the correlators, and the Trotter circuit against NucleonBasis for L = 2."""
    p = CubicParams(4.0, 2, -700.0, 60.0, 3.0e4 if S == 0 else 0.0)
    X, H = FourNucleons(p, S), None
    H = X.hamiltonian()
    channels = ("dd0", "tp") if S == 0 else ("dd",)
    v = [channel_state(p, c, s) for c in channels for s in shells(p, c)[:2]] + [local_state(p, S, (0, 0, 1))]
    F = np.array([X.fock(x) for x in v])
    assert np.allclose(F @ F.T, [[np.vdot(x, y) for y in v] for x in v], atol=1e-12)
    assert np.allclose(F @ (H @ F.T), [[np.vdot(x, X.apply(y)) for y in v] for x in v], atol=1e-10)
    assert np.allclose(H @ F[-1], X.fock(X.apply(v[-1])), atol=1e-10)
    t = 0.02*np.arange(6)
    C = X.correlators(v, v, t)
    assert np.allclose(C[-1], F @ expm_multiply(-1j*t[-1]*H, F.T.astype(complex)), atol=1e-8)
    step = [np.abs(X.correlators(v, v, t, dt=dt)[-1] - C[-1]).max() for dt in (0.01, 0.005)]
    assert step[0] < 0.02 and step[0]/step[1] == pytest.approx(4, abs=0.5)      # second order


def test_local_operator_and_state():
    """The state of local_pairs is that of the products of the operators c^dag, up to the common sign."""
    p = lattice_params(4.0, 2)
    for S in (2, 0):
        X, products = FourNucleons(p, S), {}
        for c, nucleons in local_pairs(p, S, (0, 1, 1)):
            for x in p.coordinates():
                m = [p.mode([u + v for u, v in zip(y, x)], s) for y, s in nucleons]
                key = tuple(sorted(m))
                products[key] = products.get(key, 0) + c*(-1)**sum(a > b for a, b in itertools.combinations(m, 2))/p.n_sites**0.5
        assert np.allclose(X.fock(local_state(p, S, (0, 1, 1))), X.fock_basis().vector(products))


def test_total_isospin_and_spin_of_the_channels():
    """The operators that lower the isospin and the spin annihilate the states with S = 0, and the triton and the proton are coupled to two deuterons."""
    p = scattering_params(4.0, 2, 0)
    X = FourNucleons(p, 0)
    B = X.fock_basis()
    states = {c: X.fock(channel_state(p, c, shells(p, c)[1])) for c in ("dd0", "tp")}
    for v in states.values():
        for old in ({P_UP: N_UP, P_DOWN: N_DOWN}, {P_UP: P_DOWN, N_UP: N_DOWN}):
            out = {}
            for modes, x in zip(B.states, v):
                for i, m in enumerate(modes):
                    if m % 4 in old:
                        n = list(modes)
                        n[i] = 4*(m//4) + old[m % 4]
                        if len(set(n)) == 4:
                            key = tuple(sorted(n))
                            out[key] = out.get(key, 0) + x*(-1)**sum(a > b for a, b in itertools.combinations(n, 2))
            assert np.linalg.norm(v) > 0.5 and max(abs(x) for x in out.values()) < 1e-12
    assert abs(states["dd0"] @ X.hamiltonian() @ states["tp"]) > 0.1


def test_overlaps_from_the_transform():
    """The overlaps with all states of dd and dpn against the explicit states, and the completeness of the energies."""
    p = scattering_params(4.0, 3, 2)
    X, O, s = FourNucleons(p, 2), Overlaps(p), shells(p, "dd")
    v, transform = channel_state(p, "dd", s[1]) + 0.3*channel_state(p, "dd", s[0]), []
    X.apply(v, transform)
    keys, energies = breakup_energies(p)
    states = [channel_state(p, "dd", x) for x in s] + [channel_state(p, "dpn", k) for k in keys]
    assert np.allclose(O(v, transform), [np.vdot(x, v) for x in states], atol=1e-12)
    assert len(keys) == len(energies) and energies.min() > 0


@pytest.mark.parametrize("a, L", [(4.0, 3), (4.0, 4)])
def test_stored_amplitude_with_spin_two(a, L):
    """The amplitude at zero momentum against the stored coefficients of measure_dd_cubic.py."""
    d = np.load(ROOT/f"data/explore_dd_cubic_a{a:g}_L{L}_B2.2246.npz")
    p = scattering_params(a, L, 2)
    v, z = channel_state(p, "dd", shells(p, "dd")[0]), np.array([1 + 4j, 5 + 2j])
    A = PairAmplitude(p, float(d["E_d"]), float(d["norm"]), d["alpha"], d["beta"])
    r = FourNucleons(p, 2, workers=2).recursion(v, [v], t_max=2.0)
    for t in (0.5, 2.0):
        T = spectral_amplitude(r, np.zeros(1), 0.0, z, np.ones(1), 2*A.E_d, t)
        assert np.allclose(p.n_sites*a**3*T[:, 0], A.T(z, t), rtol=1e-5)


def test_correlators_are_symmetric():
    p = scattering_params(4.0, 2, 0)
    X = FourNucleons(p, 0)
    v = [channel_state(p, c, shells(p, c)[0]) for c in ("dd0", "tp")]
    C = X.correlators(v, v, 0.05*np.arange(5))
    assert np.allclose(C, C.transpose(0, 2, 1), atol=1e-10)


# Truncations

@pytest.mark.parametrize("source", ["local", "deuteron"])
@pytest.mark.parametrize("S, name", [(S, n) for S in (2, 0) for n in ("majorana:4", "majorana-mean:4", "separate:5:separate", "pair:3:second", "pair:3:none+half")])
def test_truncations_at_early_times(name, source, S):
    """The correlators at t = 0 are exact, and the error at an early time is small.

    The cutoff was added to the specification to reduce the time. For the separate operators all 2.5e5 products of rank 3 are stored without it for each of the sets of positions."""
    p = scattering_params(4.0, 2, S)
    channel = "dd" if S == 2 else "dd0"
    s = shells(p, channel)[:1]
    final = [channel_state(p, channel, s[0])]
    C, record = correlators(p, S, name, source, final, s if source == "deuteron" else [(0, 0, 1)], 0.0025, 4, delta=1e-7)
    initial = [channel_state(p, channel, s[0]) if source == "deuteron" else local_state(p, S, (0, 0, 1))]
    ref = FourNucleons(p, S).correlators(final, initial, 0.0025*np.arange(5), dt=0.0025)
    assert np.allclose(C[0], ref[0], atol=1e-10)
    # the deletion of Majorana monomials has an error of the first order in t
    assert np.abs(C[-1] - ref[-1]).max() < (0.5 if name == "majorana:4" else 0.05)*np.abs(ref[0]).max()


def test_half_of_the_time_for_spin_zero():
    """The sets of positions are reduced with the flips of the spins and isospins on both sides, so that the product requires the average over them. The states with S = 0 and T = 0 do not change under the flips."""
    from rlm3d.dd_truncated import _flipped
    p = scattering_params(4.0, 2, 0)
    s = shells(p, "dd0")[:2]
    final = [channel_state(p, "dd0", x) for x in s] + [channel_state(p, "tp", x) for x in shells(p, "tp")[:2]]
    for f in final:
        assert all(np.allclose(_flipped(p, f, a, b), f, atol=1e-12) for a in (False, True) for b in (False, True))
    y = np.random.default_rng(2).normal(size=final[0].shape)
    for a, b in ((True, False), (False, True), (True, True)):
        assert np.allclose(_flipped(p, _flipped(p, y, a, b), a, b), y) and np.vdot(_flipped(p, y, a, b), final[2]) == pytest.approx(np.vdot(y, final[2]))
    C, _ = correlators(p, 0, "separate:3:separate+half", "deuteron", final, s, 0.005, 2, delta=1e-6)
    ref = FourNucleons(p, 0).correlators(final, final[:2], 0.005*np.arange(3), dt=0.005)
    assert np.allclose(C[0], ref[0], atol=1e-10) and np.abs(C[-1] - ref[-1]).max() < 1e-3*np.abs(ref[0]).max()


@pytest.mark.parametrize("name", ["separate:3:separate", "separate:3:vacuum", "separate:5:source", "separate:3:separate+half", "majorana-merge:4", "pair:3:both", "pair:3:both+half"])
def test_error_of_the_truncations(name):
    """The error at 0.03 MeV^-1 for local pairs relative to the circuit. For the pair operators, which are evolved in continuous time, it contains the Trotter error."""
    p, R = scattering_params(4.0, 2, 2), [(0, 0, 1), (0, 1, 1)]
    final = [channel_state(p, "dd", s) for s in shells(p, "dd")[:2]]
    ref = FourNucleons(p, 2).correlators(final, [local_state(p, 2, x) for x in R], 0.01*np.arange(4), dt=0.01)
    C, record = correlators(p, 2, name, "local", final, R, 0.01, 3, delta=1e-5)
    limit = 0.05 if name == "separate:3:vacuum" else 0.01
    assert record["steps"] == 3 and np.abs(C - ref).max() < limit*np.abs(ref).max()


@pytest.mark.parametrize("S", [2, 0])
def test_exact_replacement_as_a_control(S):
    """The replacement "mean" of prop_cubic.py at the end of a group with at most 4 operators is the state of four nucleons, so that the source and the readout are tested without a truncation."""
    p = scattering_params(4.0, 2, S)
    X, states = FourNucleons(p, S), []
    states = [local_state(p, S, (0, 0, 1)), channel_state(p, "dd" if S == 2 else "tp", shells(p, "dd" if S == 2 else "tp")[0])]
    products = [{tuple(m.tolist()): float(x) for m, x in zip(X.fock_basis().states, X.fock(v)) if abs(x) > 1e-12} for v in states]
    C, _ = CubicPropagation(p, 0.01, "all").propagate(products[0], 5, k_max=4, replace="mean", sink=products[1])
    ref = X.correlators([states[1]], [states[0]], 0.01*np.arange(6), dt=0.01)[:, 0, 0]
    assert np.allclose(C, ref, atol=1e-10)


@pytest.mark.parametrize("length, order", [(4, 1), (6, 2)])
def test_order_of_the_error_of_deleted_monomials(length, order):
    """The deletion of the monomials with more than 4 (6) operators has an error of the first (second) order in the time."""
    p = scattering_params(4.0, 2, 2)
    final, R = [channel_state(p, "dd", shells(p, "dd")[0])], [(0, 0, 1)]
    ref = FourNucleons(p, 2).correlators(final, [local_state(p, 2, R[0])], 0.005*np.arange(3), dt=0.005)
    error = np.abs(correlators(p, 2, f"majorana:{length}", "local", final, R, 0.005, 2, delta=1e-6)[0] - ref).ravel()
    assert error[2]/error[1] == pytest.approx(2**order, rel=0.15)


def test_readout_from_relative_positions():
    """The readout from the relative positions of the nucleons (RelativeReadout) agrees with that of a list of sinks for the replacement of the monomials, for both channels."""
    from rlm3d.cubic import trotter_step
    from rlm3d.prop_dict import compile_step
    from rlm3d.prop_mean_field import propagate
    from rlm3d.dd_truncated import RelativeReadout
    for S, channel in ((2, "dd"), (0, "tp")):
        p = scattering_params(4.0, 2, S)
        X = FourNucleons(p, S)
        states, factors = X.fock_basis().states, compile_step(trotter_step(p, 0.01))
        final = [channel_state(p, channel, s) for s in shells(p, channel)]
        sinks = [{tuple(m.tolist()): float(x) for m, x in zip(states, X.fock(f)) if abs(x) > 1e-13} for f in final]
        source = {tuple(states[n].tolist()): 1.0/(n + 1) for n in (5, 77, 300)}
        a, b = (propagate(factors, source, p.n_modes, 3, delta=1e-5, k_max=4, replace="merge", sinks=x)[0] for x in (sinks, RelativeReadout(p, S, final)))
        assert np.abs(a).max() > 1e-4 and np.allclose(a, b, atol=1e-13)


def test_early_removal_of_long_monomials():
    """The products that are longer than the cap are not computed, and the monomials are the same."""
    p = lattice_params(4.0, 2)
    P, s = CubicPropagation(p, 0.02, None), product_source(p, point_nucleons(2))
    a, ref = P.propagate(s, 2, k_max=4, delta=1e-6)
    b, record = P.propagate(s, 2, k_max=4, delta=1e-6, early=True)
    assert np.allclose(a, b, atol=1e-14) and record.final_rows == ref.final_rows


@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("S", [2, 0])
def test_product_of_separate_operators(S, rank):
    """The amplitudes of the bra against vacuum_element of separate_sparse.py for every product of a local state."""
    p = CubicParams(4.0, 2, -700.0, 60.0 if S == 0 else -80.0)
    X, f = FourNucleons(p, S), local_state(p, S, (0, 1, 1))
    F, states = X.fock(f), X.fock_basis().states
    for _, nucleons in local_pairs(p, S, (0, 0, 1))[::3]:
        E = SparseOperators(p, [p.mode(x, s) for x, s in nucleons][::-1], 0.01, rank=rank, field="separate", delta=1e-4)
        for _ in range(3):
            E.step()
        y = product_bra(E.ops, E.bits, S, 2, E.ranks)*np.exp(-24j*p.hopping*0.03)
        ref = sum(F[i]*E.vacuum_element(states[i].tolist()) for i in np.nonzero(np.abs(F) > 1e-14)[0])*p.n_sites**0.5
        assert np.sum(y*f) == pytest.approx(ref, abs=1e-12)


@pytest.mark.parametrize("name", ["pair:2:second", "pair:3:none", "pair:3:second"])
def test_sparse_pairs_with_spin_two(name):
    """The sparse form of the pair operators against the dense one of pair_cubic.py. The difference is the error of the Trotter step."""
    p, T, t = scattering_params(4.0, 2, 2), 0.04, parse(name)
    D, f = LocalPairs(p), channel_state(p, "dd", shells(p, "dd")[1])
    ref, error = correlators(p, 2, name, "local", [f], [(0, 0, 1)], 0.0025, 16)[0][-1, 0, 0], []
    for n in (4, 8):
        B = SparsePair(p, D.bra((0, 0, 1)), (P_UP, N_UP), T/n, t.size, 1e-9)
        for k in range(n):
            x, rho = D.bra((0, 0, 0), (k + 0.5)*T/n), np.zeros((p.n_modes,)*2, complex)
            for c in (P_UP, N_UP):
                rho[c::4, c::4] = x @ x.conj().T/np.sum(np.abs(x)**2)
            B.step(rho if t.field == "second" else None)
        error.append(abs(np.sum(pair_product(D.bra((0, 0, 0), T), (P_UP, N_UP), B, 2, 2)*f) - ref))
    assert error[1] < 1e-5 and error[0]/error[1] == pytest.approx(4, abs=0.5)


@pytest.mark.parametrize("rank, field", [(2, "vacuum"), (2, "separate"), (3, "vacuum"), (3, "separate")])
def test_sparse_pairs_with_spin_zero(rank, field):
    """The pairs p down n down and p up n up at two sites with D against clusters of two operators in separate_field.py. The density is not averaged over the spin here.

    The error of the step is removed by an extrapolation in dt^2, since it is larger than the differences between the ranks and the fields at this time."""
    p, T = lattice_params(4.0, 2, d_3=7.0*4.0**6), 0.04
    D, f = LocalPairs(p), local_state(p, 0, (0, 1, 1))
    down, up = [p.mode((0, 0, 0), s) for s in (N_DOWN, P_DOWN)], [p.mode((0, 0, 1), s) for s in (N_UP, P_UP)]
    S = SparseSectors(hamiltonian_terms(p), p.n_modes, 4)
    psi = evolve(S, down + up, (2, 2), rank, field, T/8, 8)[-1]
    X = FourNucleons(p, 0)
    F, states, values = X.fock(f), X.fock_basis().states, []
    ref = sum(F[i]*psi[S.index[4][tuple(states[i].tolist())]] for i in np.nonzero(F)[0])*p.n_sites**0.5
    for n in (4, 8):
        B = SparsePair(p, D.bra((0, 0, 1)), (P_UP, N_UP), T/n, rank, 1e-9)
        for k in range(n):
            x, rho = D.bra((0, 0, 0), (k + 0.5)*T/n), np.zeros((p.n_modes,)*2, complex)
            for c in (P_DOWN, N_DOWN):
                rho[c::4, c::4] = x @ x.conj().T/np.sum(np.abs(x)**2)
            B.step(None if field == "vacuum" else rho)
        values.append(np.sum(pair_product(D.bra((0, 0, 0), T), (P_DOWN, N_DOWN), B, 0, 2)*f))
    error = np.abs(np.array(values) - ref)
    assert error[0]/error[1] == pytest.approx(4, abs=0.5) and abs((4*values[1] - values[0])/3 - ref) < 3e-7


def test_projection_on_the_spin_zero():
    """The projection does not change the states with S = 0, it is idempotent, and the product D_(-1) D_1 gives the state of two pairs with S = 0."""
    p = lattice_params(4.0, 2)
    v = channel_state(p, "tp", shells(p, "tp")[1])
    assert np.allclose(spin_zero(v, 2), v)
    D = LocalPairs(p)
    B = SparsePair(p, D.bra((0, 1, 1)), (P_UP, N_UP), 0.01, 3)
    y = pair_product(D.bra((0, 0, 0)), (P_DOWN, N_DOWN), B, 0, 2)
    z = spin_zero(np.sqrt(3)*y, 2)
    assert np.allclose(spin_zero(z, 2), z) and np.linalg.norm(z - np.sqrt(3)*y) > 0.1
    assert np.allclose(z, local_state(p, 0, (0, 1, 1)))


# Amplitudes

def test_amplitude_from_the_times_and_from_the_spectrum():
    """The integral over the times against the exact integral of the spectral form, for a finite time."""
    p = scattering_params(4.0, 2, 2)
    X, s = FourNucleons(p, 2), shells(p, "dd")[:2]
    v, E, th = [channel_state(p, "dd", x) for x in s], np.array([x.energy for x in s]), 2*deuteron_energy(p)
    t, z = np.arange(101)*0.01, np.array([1 + 2j, 5 + 10j])
    T = amplitude(t, X.correlators(v, v, t)*np.exp(1j*th*t)[:, None, None], E, E, z)
    exact = np.stack([spectral_amplitude(X.recursion(v[i], v, t_max=1.0), E, E[i], z, np.eye(2)[i], th, 1.0) for i in range(2)], axis=2)
    assert np.allclose(T, exact, atol=1e-3*np.abs(exact).max())


def test_amplitude_without_an_interaction():
    t, E = np.linspace(0, 40, 40001), np.array([0.0, 2.0])
    C = np.exp(-1j*t[:, None]*E)[:, :, None]*np.eye(2)
    assert np.abs(amplitude(t, C, E, E, np.array([1 + 1j]))).max() < 1e-3


def test_unitarity_of_two_channels():
    """An amplitude from a real symmetric K matrix gives a unitary S matrix below the breakup."""
    p = scattering_params(4.0, 4, 0)
    c, E = ("dd0", "tp"), 1.0
    rho = np.array([density_of_states(p, x, E)[0].real for x in c])
    K = np.array([[-300.0, 200.0], [200.0, 100.0]])
    S = s_matrix(p, np.linalg.inv(np.linalg.inv(K) + 1j*np.pi*np.diag(rho)), c, E)
    assert np.allclose(S.conj().T @ S, np.eye(2), atol=1e-10)


def test_interpolation():
    p = scattering_params(4.0, 4, 2)
    s = shells(p, "dd")[:3]
    T = np.array([[np.sqrt(x.n*y.n) for y in s] for x in s])/(p.L*p.a)**3
    assert on_shell(p, T, s, s, ("dd", "dd"), 1 + 1j, 2) == pytest.approx(1.0)


def test_breakup_is_a_probability():
    """The energy was 5 MeV in the specification. It was changed to 3 MeV, since the dispersion of two deuterons averaged over the angles ends at 3.9 MeV for a = 4 fm and there is no density of states above it."""
    p = scattering_params(4.0, 3, 2)
    assert inclusive_breakup(p, np.zeros(4), np.arange(4.0), shells(p, "dd")[0], 3.0, 2.0) == 0
    assert inclusive_breakup(p, np.ones(1)/(p.L*p.a)**1.5, np.array([3.0]), shells(p, "dd")[0], 3.0, 2.0) == pytest.approx(2*np.pi*density_of_states(p, "dd", 3.0)[0].real)
    assert np.isnan(density_of_states(p, "dd", 5.0)[0])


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


def test_packets_short_correlator():
    """The packets use no time after the requested one if the correlator has fewer than 8 steps (the minimum of 8 steps was removed, since it extended the window or exceeded the array)."""
    from rlm3d.dd_channels import scattering_params
    from rlm3d.dd_window import Sampled, packet_rows, state_list
    p = scattering_params(4.0, 3, 2)
    states, times = state_list(p, "dd"), np.arange(8)*0.02
    C = np.exp(-1j*np.outer(times, [x[3] for x in states]))[:, :, None]*np.eye(len(states))
    rows = [r for r in packet_rows(p, 2, Sampled(times, C, states, states), [0.1, times[-1]], (1.0,), dt=0.02, t_end=times[-1]) if not r["status"]]
    assert [r["window"] for r in rows] == pytest.approx([0.1, 0.14])


def test_missing_final_channel():
    """Correlators without final states of tp (the pair operators with the ending +half) give the same elastic elements as the complete ones and no element for tp."""
    from rlm3d.dd_channels import scattering_params
    from rlm3d.dd_window import Sampled, packet_rows, resos_rows, state_list
    p = scattering_params(4.0, 3, 0)
    initial, tp, times = state_list(p, "dd0"), state_list(p, "tp"), np.arange(21)*0.02
    C = np.exp(-1j*np.outer(times, [x[3] for x in initial + tp]))[:, :, None]*np.random.default_rng(1).normal(size=(len(initial + tp), len(initial)))
    full, part = Sampled(times, C, initial + tp, initial), Sampled(times, C[:, :len(initial)], initial, initial)
    for x, y in zip(*(resos_rows(p, 0, s, (0.2,), (1.0,), (4.0,), (0, 2), ("dd0",)) for s in (full, part))):
        assert y["S11"] == pytest.approx(x["S11"]) and "S21" in x and not {"S21", "P_transfer", "defect"} & set(y)
    a, b = ({r["final"]: r["S"] for r in packet_rows(p, 0, s, (0.4,), (1.0,), 0.02, 0.4, ("dd0",))} for s in (full, part))
    assert set(a) == {"dd0", "tp"} and set(b) == {"dd0"} and b["dd0"] == pytest.approx(a["dd0"])


def test_accurate_until_requires_all_shorter_times():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
    from measure_dd_inelastic import accurate_until
    rows = [dict(eps=e, t_used=t, error=x) for e, t, x in (("4", "0.1", 0.1), ("4", "0.2", 0.3), ("4", "0.4", 0.1), ("10", "0.4", 0.1))]
    assert [accurate_until(r, rows, lambda r: r["error"]) for r in rows] == [True, False, False, True]


def test_largest_time_requires_all_energies_and_a_different_form_zero():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
    from measure_dd_inelastic import largest_time
    good, bad, weak = [(0.1, 0.5), (0.15, 0.6)], [(0.1, 0.5), (0.3, 0.6)], [(0.1, 0.1), (0.1, 0.1)]
    assert largest_time({0.1: good, 0.2: good, 0.4: bad, 1.0: good})[:2] == (0.2, 0.15)
    assert largest_time({0.1: bad, 0.2: good}) is None
    assert largest_time({0.1: weak}) is None and largest_time({0.1: weak, 0.2: good})[0] == 0.2
