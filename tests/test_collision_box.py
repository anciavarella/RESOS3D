"""Tests of the exact evolution of two deuterons and of helium-4 (TDHF_TDCC_PLAN.md, exact test 6) and of the cluster amplitudes."""
import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply

from rlm3d.cluster_amplitudes import amplitudes, largest_determinant, left_state, natural_orbitals, removed_norms, right_state
from rlm3d.collision_box import (Box, TwoDeuterons, alpha_observables, alpha_packet, alpha_phase, alpha_state, centers, deuteron_box, deuteron_bound, deuteron_observables, deuteron_packet, evolve_alpha,
                                 evolve_deuteron, pair_functions)
from rlm3d.cubic import hamiltonian_terms, quantum_number_codes
from rlm3d.dd_channels import channel_state, scattering_params, shells
from rlm3d.dd_exact import FourNucleons
from rlm3d.prop_numba import NucleonBasis


def small(shape=(2, 2, 4), g=-14.7, a=4.0):
    return Box(shape, 1.3, ((0.0, g), (g, 0.0)), 0.0, a)


def two_packets(box, q=0.2, W=2.5):
    return [deuteron_packet(box, z, s*q, W)[0] for z, s in zip(centers(box), (1, -1))]


def test_evolution_agrees_with_nucleon_basis():
    """The evolution for L = 2 agrees with the matrix of the Hamiltonian of cubic.py."""
    p = scattering_params(4.0, 2, 2)
    box = deuteron_box(4.0, 2)
    S = TwoDeuterons(box)
    rng = np.random.default_rng(0)
    psi = rng.normal(size=(S.n, S.n)) + 1j*rng.normal(size=(S.n, S.n))
    psi /= np.linalg.norm(psi)
    basis = NucleonBasis(p, sorted((0, 1, 4, 5)), codes=quantum_number_codes(p))
    site, spin = basis.states//4, basis.states % 4
    assert set(np.unique(spin)) == {0, 1} and basis.dim == S.n**2
    v, where = np.zeros(basis.dim, complex), []
    for k in range(basis.dim):
        protons, neutrons = np.flatnonzero(spin[k] == 0), np.flatnonzero(spin[k] == 1)
        order = np.concatenate([protons, neutrons])
        sign = (-1)**sum(order[i] > order[j] for i in range(4) for j in range(i + 1, 4))
        where.append((S.index[tuple(site[k, protons])], S.index[tuple(site[k, neutrons])], sign))
        v[k] = sign*psi[where[-1][:2]]
    exact = expm_multiply(-0.2j*basis.hamiltonian(hamiltonian_terms(p)), v)
    errors = []
    for n in (20, 40):
        out = S.evolve(psi.copy(), 0.2/n, n)
        errors.append(np.linalg.norm(exact - [s*out[i, j] for i, j, s in where]))
    assert errors[1] < 2e-2 and 3.5 < errors[0]/errors[1] < 4.5


def test_evolution_agrees_with_dd_exact():
    """A state of two deuterons with the total momentum zero has the same autocorrelation as in dd_exact.py."""
    p = scattering_params(4.0, 2, 2)
    box, H = deuteron_box(4.0, 2), FourNucleons(p, 2)
    x = channel_state(p, "dd", shells(p, "dd")[0])
    x = x/np.linalg.norm(x)
    S = TwoDeuterons(box)
    D = H.D
    psi = S.zeros()
    for a in range(S.n):
        for b in range(S.n):
            i, j, k, l = S.i[a], S.j[a], S.i[b], S.j[b]
            psi[a, b] = x[0][D[j, i], D[k, i], D[l, i]]
    psi /= np.linalg.norm(psi)
    exact = H.correlators([x], [x], [0.3])[0, 0, 0]
    got = [np.vdot(psi, S.evolve(psi.copy(), 0.3/n, n)) for n in (30, 60)]
    assert abs((4*got[1] - got[0])/3 - exact) < 1e-5


def test_observables_and_continuity():
    """The observables of a product of two deuterons without an interaction between them, the conservation laws, and the sign of the current."""
    box = small()
    S = TwoDeuterons(box)
    A, B = two_packets(box)
    psi, _ = S.product(A, B)
    phi = pair_functions(box)
    assert abs(deuteron_bound(A, phi) - 1) < 1e-10
    o = S.observables(psi, phi=phi)
    assert abs(o["density"].sum() - 4) < 1e-12 and abs(o["momentum"].sum() - 4) < 1e-12 and abs(o["half"].sum() - 1) < 1e-12
    dt = 1e-3
    after, before = (S.observables(S.evolve(psi.copy(), t, 1))["density"] for t in (dt, -dt))
    assert np.abs((after - before)/(2*dt) + o["current"] - np.roll(o["current"], 1)).max() < 1e-4
    late = S.observables(S.evolve(psi.copy(), 0.005, 40))
    assert abs(late["energy"] - o["energy"]) < 2e-3 and abs(late["norm"] - 1) < 1e-12
    full = np.zeros((box.N,)*4, complex)
    for a in range(S.n):
        for b in range(S.n):
            i, j, k, l, v = S.i[a], S.j[a], S.i[b], S.j[b], psi[a, b]
            full[i, j, k, l], full[j, i, k, l], full[i, j, l, k], full[j, i, l, k] = v, -v, -v, v
    amplitude = np.einsum("pac,abcd->pbd", phi.conj(), full, optimize=True)
    assert abs(np.sum(np.abs(amplitude)**2) - o["n_bound"]) < 1e-10
    assert abs(np.sum(np.abs(np.einsum("qbd,pbd->pq", phi.conj(), amplitude))**2)/2 - o["two_bound"]) < 1e-10


def test_single_precision_and_one_deuteron():
    box = small()
    S = TwoDeuterons(box)
    A, B = two_packets(box)
    x = S.observables(S.evolve(S.product(A, B)[0], 0.02, 20))
    y = S.observables(S.evolve(S.product(A, B, np.complex64)[0], 0.02, 20))
    assert abs(x["variance"] - y["variance"]) < 1e-5 and np.abs(x["density"] - y["density"]).max() < 1e-5
    o = deuteron_observables(box, evolve_deuteron(box, A, 0.01, 50))
    assert abs(o["energy"] - deuteron_observables(box, A)["energy"]) < 2e-3 and abs(o["half"].sum() - 1) < 1e-12


def test_amplitudes_of_a_state():
    """The state from T_1 and T_2 has the same amplitudes, the left state is normalized, Lambda_1 vanishes for natural orbitals, and the norms of all excitations add up to the norm of the state."""
    box = small((2, 1, 4))
    S = TwoDeuterons(box)
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(S.n, S.n)) + 1j*rng.normal(size=(S.n, S.n))
    psi = S.product(*two_packets(box))[0] + 0.05*noise/np.linalg.norm(noise)
    psi /= np.linalg.norm(psi)
    phi, w = largest_determinant(S, psi)
    amps = amplitudes(S, psi, phi.conj())
    assert abs(abs(amps["c0"])**2 - w.max()) < 1e-10 and np.abs(amps["R"] - phi).max() < 1e-4
    ket = right_state(S, amps["R"], amps["T"])
    again = amplitudes(S, ket/np.linalg.norm(ket), phi.conj(), left=False)
    assert np.abs(again["T"] - amps["T"]).max() < 1e-12
    bra = left_state(S, amps["L"], amps["l1"], amps["l2"], amps["T"])
    assert abs(np.vdot(bra, ket) - 1) < 1e-12
    # the exact state follows if T_3 and T_4 are added
    n, rest = removed_norms(S, psi, amps)
    assert np.linalg.norm(ket + rest - psi/amps["c0"]) < 1e-12
    for vector in (rest,):                              # T_3 and T_4 have no overlap with the determinant and with one or two excitations
        zero = amplitudes(S, psi/amps["c0"] - vector, phi.conj(), left=False)
        assert np.abs(zero["T"] - amps["T"]).max() < 1e-12
    natural = natural_orbitals(S.density(psi))[0]
    assert np.abs(amplitudes(S, psi, natural.conj())["l1"]).max() < 1e-12


@pytest.mark.parametrize("d", [0.0, 5.0])
def test_alpha(d):
    """The state of helium-4 is an eigenstate of the evolution, and the packet moves with the density and the current."""
    g = -12.0
    box = Box((2, 2, 3), 1.3, tuple(tuple(0.0 if i == j else g for j in range(4)) for i in range(4)), d, 4.0)
    E, f = alpha_state(box)
    N = box.N
    D = box.site(box.x[:, None] - box.x[None])
    psi = np.array([f[np.ix_(D[:, x], D[:, x], D[:, x])] for x in range(N)])/np.sqrt(N)
    errors = [np.linalg.norm(evolve_alpha(box, psi.copy(), 0.1/n, n) - np.exp(-0.1j*E)*psi) for n in (10, 20)]
    assert errors[1] < 5e-2 and 3.5 < errors[0]/errors[1] < 4.5
    packet, part = alpha_packet(box, 0.5, 0.2, 3.0)
    assert 0 < part <= 1 + 1e-9
    V = alpha_phase(box, 0.1)[1]
    o = alpha_observables(box, packet, V)
    assert abs(o["density"].sum() - 4) < 1e-10 and abs(o["half"].sum() - 1) < 1e-10
    dt = 1e-3
    after, before = (alpha_observables(box, evolve_alpha(box, packet.copy(), t, 1), V)["density"] for t in (dt, -dt))
    assert np.abs((after - before)/(2*dt) + o["current"] - np.roll(o["current"], 1)).max() < 1e-3
    assert abs(alpha_observables(box, evolve_alpha(box, packet.copy(), 0.005, 20), V)["energy"] - o["energy"]) < 2e-2
