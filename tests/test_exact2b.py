"""The two-nucleon reference against the full Fock space, and its symmetries."""
import numpy as np
import pytest
from scipy.sparse.linalg import expm_multiply

from rlm3d.basis import HBARC, M_N, Params
from rlm3d.estimator import cm_factor
from rlm3d.exact2b import PairBasis, RelativeBasis, evolve
from rlm3d.hamiltonian import hamiltonian_terms
from rlm3d.sources import CHANNELS, COMPONENTS, cm_wavefunction, pair_source
from rlm3d.trotter import FORMS, trotter_step
from .helpers import Fock


def params(l_max, n_r, omega=8.0, a=1.0):
    return Params(a=a, n_r=n_r, l_max=l_max, omega=omega, c_s=-300.0, c_t=40.0)


def radial_params(n_r):
    """Couplings that depend on the radius."""
    return Params(a=1.0, n_r=n_r, l_max=0, omega=8.0, c_s=tuple(-300.0 - 90*n for n in range(n_r)),
                  c_t=tuple(40.0 + 15*n for n in range(n_r)))


def sector(ch):
    return (0, 2*ch.S_z, 2*ch.T_z)


def parity(x):
    for s in (16, 8, 4, 2, 1):
        x = x ^ (x >> s)
    return x & 1


def apply_monomial(A, x, n):
    """Gamma_A x on the Fock space of n modes in the Jordan-Wigner representation of helpers.Fock."""
    idx = np.arange(2**n)
    for g in reversed(A):
        j = g//2
        bit = 1 << (n - 1 - j)
        y = np.empty_like(x)
        sign = 1 - 2*parity(idx >> (n - j))         # sigma_z on the modes before j
        occupied = (idx & bit) != 0
        # gamma_{2j} = sigma_x and gamma_{2j+1} = sigma_y, with |0> the first state of a mode
        y[idx ^ bit] = sign*x*(1 if g % 2 == 0 else np.where(occupied, -1j, 1j))
        x = y
    return 1j**(len(A)*(len(A) - 1)//2 % 4)*x


def fock_state(source, n):
    """sum s_ab c^dag_a c^dag_b |0> from the Majorana operators."""
    vac = np.zeros(2**n, complex)
    vac[0] = 1

    def cdag(j, x):
        return (apply_monomial((2*j,), x, n) - 1j*apply_monomial((2*j + 1,), x, n))/2

    return sum(s*cdag(a, cdag(b, vac)) for (a, b), s in source.items())


def test_monomial_action():
    F = Fock(4)
    x = np.random.default_rng(0).normal(size=16) + 0j
    for A in ((0,), (3,), (1, 6), (0, 3, 5), (2, 3, 4, 7)):
        assert np.allclose(apply_monomial(A, x, 4), F.monomial(A) @ x)


@pytest.mark.parametrize("n_r", [2, 3])
@pytest.mark.parametrize("name", CHANNELS)
def test_continuous_evolution_in_fock_space(name, n_r):
    p, ch = params(0, n_r), CHANNELS[name]
    F = Fock(p.n_modes)
    H = F.total(F.term(t) for t in hamiltonian_terms(p))
    psi = fock_state(pair_source(p, ch), p.n_modes)
    B = PairBasis(p)
    v = B.vector(pair_source(p, ch))
    pair = evolve(B.hamiltonian(), v, v, 0.06, 6)[:, 0]
    X = expm_multiply(-1j*H, psi, start=0, stop=0.06, num=7, endpoint=True)
    assert np.abs(X @ psi.conj() - pair).max() < 1e-11
    assert abs(pair[-1] - pair[0]) > 1e-3


@pytest.mark.parametrize("p,form", [(params(0, 3), "grouped"), (params(0, 3), "fermion"),
                                    (params(1, 1), "grouped"), (radial_params(3), "grouped")])
@pytest.mark.parametrize("name", CHANNELS)
def test_trotter_step_in_fock_space(name, p, form):
    """The Majorana rotations of trotter_step and the pair rotations give the same correlator."""
    ch = CHANNELS[name]
    n, steps, dt = p.n_modes, 2, 0.02
    psi = fock_state(pair_source(p, ch), n)
    step = trotter_step(p, dt, form)
    x, out = psi, [np.vdot(psi, psi)]
    for _ in range(steps):
        for Q, theta in step.rotations():
            x = np.cos(theta)*x - 1j*np.sin(theta)*apply_monomial(Q, x, n)
        x = np.exp(-1j*step.phase())*x
        out.append(np.vdot(psi, x))
    B = PairBasis(p)
    v = B.vector(pair_source(p, ch))
    assert np.abs(B.trotter_correlator(v, v, dt, steps, form)[:, 0] - out).max() < 1e-11


@pytest.mark.parametrize("form", FORMS)
def test_trotter_error_is_quadratic(form):
    p, ch = params(1, 3), CHANNELS["1S0"]
    B = PairBasis(p, sector(ch))
    v = B.vector(pair_source(p, ch))
    exact = evolve(B.hamiltonian(), v, v, 0.05, 1)[-1, 0]
    err = [abs(B.trotter_correlator(v, v, 0.05/n, n, form)[-1, 0] - exact) for n in (40, 80, 160)]
    assert err[0]/err[1] == pytest.approx(4, rel=0.05)
    assert err[1]/err[2] == pytest.approx(4, rel=0.02)


@pytest.mark.parametrize("name", CHANNELS)
def test_components_and_reduced_bases_agree(name):
    """All components of a channel, the sector, and the L = 0 basis give the same correlators."""
    p = params(2, 3)
    R = RelativeBasis(p)
    w = [R.vector(), R.vector("1s")]
    ref = evolve(R.hamiltonian(CHANNELS[name].coupling(p)), w[0], w, 0.05, 4)
    for ch in COMPONENTS[name]:
        B = PairBasis(p, sector(ch))
        v = [B.vector(pair_source(p, ch, s)) for s in ("0s", "1s")]
        assert np.abs(evolve(B.hamiltonian(), v[0], v, 0.05, 4) - ref).max() < 1e-12


def test_sector_is_closed():
    p, ch = params(1, 2), CHANNELS["1S0"]
    v = []
    for s in (None, sector(ch)):
        B = PairBasis(p, s)
        x = B.vector(pair_source(p, ch))
        v.append(B.trotter_correlator(x, x, 0.02, 3)[:, 0])
    assert np.abs(v[0] - v[1]).max() < 1e-13


def test_resolvent_and_coupling():
    p = params(2, 4)
    R = RelativeBasis(p)
    v, phi, z, c = R.vector(), R.source_profile(), 15 + 2j, -420.0
    g = R.dress(R.free_resolvent(z), c)
    exact = v @ np.linalg.solve(z*np.eye(R.dim) - R.hamiltonian(c).toarray(), v)
    assert phi @ g @ phi == pytest.approx(exact, rel=1e-11)


def test_center_of_mass_states_are_orthonormal():
    R = 0.01*np.arange(1, 3000)
    f = [cm_wavefunction(R, 2.0, s) for s in ("0s", "1s")]
    gram = [[4*np.pi*0.01*np.sum(R**2*x*y) for x in f] for y in f]
    assert np.allclose(gram, np.eye(2), atol=1e-10)


def test_free_center_of_mass_factor():
    """At omega = 0 and C = 0 the correlator is the factor times the free relative propagator.

    The comparison is made in imaginary time tau, where the contribution of the momenta at the
    lattice cutoff decays. The relative deviation is at most 5 percent at a = 1 fm, decreases with a,
    and excludes the factor with M b^2 in place of 2 M b^2.
    """
    b, dev = 3.0, []
    for a in (1.0, 0.7):
        R = RelativeBasis(params(12, round(20/a), omega=0.0, a=a))
        v = R.vector(b=b)
        for tau in (0.2, 0.4):
            c = v @ expm_multiply(-tau*R.H0, v)
            free = (M_N/(4*np.pi*tau*HBARC**2))**1.5
            dev.append(c/free/cm_factor(-1j*tau, b).real - 1)
            assert c/free > 1.2*cm_factor(-2j*tau, b).real
    print("relative deviations", np.round(dev, 4))
    assert max(map(abs, dev)) < 0.05
    assert abs(dev[2]) < abs(dev[0]) and abs(dev[3]) < abs(dev[1])
