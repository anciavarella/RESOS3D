"""The LSZ reduction for the neutron and the deuteron, in the continuum and on small lattices."""
import numpy as np
import pytest

from rlm3d.angular import w3j
from rlm3d.basis import HBARC, Params
from rlm3d.exact2b import RelativeBasis
from rlm3d.exact3b import ThreeNucleons
from rlm3d.nd_estimator import NeutronDeuteron, effective_range, lanczos, on_shell, on_shell_exchange, on_shell_weights, resolvent
from rlm3d.nd_propagation import QuartetPropagation, exact_correlators
from rlm3d.pair_coupling import allowed, pair_couplings, pair_loops
from rlm3d.prop_numba import propagate
from rlm3d.three_body_continuum import ThreeBody
from rlm3d.tuning import E_DEUTERON


@pytest.mark.parametrize("channel", ["quartet", "doublet"])
def test_normalization(channel):
    """At the momentum of the energy the amputated amplitude gives k cot(delta) of the scattering equation."""
    X = ThreeBody(channel, 20.0, n=100)
    for E in (0.5 + 0.5j, 1 + 1j, 2 + 1j):
        k = X.momentum(E)
        f = X.scattering_amplitude(X.amputated(k, k, E)[0, 0])
        assert abs(1/f + 1j*k - X.k_cot_delta(E)) < 1e-6
    k = np.array([0.1, 0.3])
    T = X.amputated(k, k, 1 + 1j)
    assert np.allclose(T, T.T)
    # the residue of the pair propagator
    e = 0.75*0.2**2/X.scale
    assert np.isclose(X.pair_propagator(0.2, e + 1e-6j)*1e-6j, X.overlap(), rtol=1e-5)


def test_interpolation():
    """The subtraction of the exchange of a nucleon is required for the interpolation in the momentum."""
    X, E = ThreeBody("quartet", n=100), 1 + 1j
    k = 0.35*np.cos((2*np.arange(6) + 1)*np.pi/24)
    assert abs(on_shell(k, E, X, X.amputated(k, k, E)) - X.k_cot_delta(E)) < 3e-3


def test_interpolation_exchange():
    """The functions of the exchange are more accurate than the polynomial for the momenta of the lattice."""
    X = ThreeBody("quartet", n=100)
    for wall, n in ((18, 4), (24, 4), (24, 6)):
        k = np.arange(1, n + 1)*np.pi/(1.5*(wall + 2))
        for E in (0.5 + 1j, 1 + 1j):
            T, target = X.amputated(k, k, E), X.k_cot_delta(E)
            error = abs(on_shell_exchange(k, E, X, T) - target)
            assert error < 2.5e-3 and error < abs(on_shell(k, E, X, T) - target)


def test_pair_loops():
    """The loop for L = 0 agrees with the resolvent of the two-nucleon reference without the penalty."""
    p = Params(a=1.3, n_r=5, l_max=3, omega=0.0, c_s=0.0, c_t=0.0)
    B = RelativeBasis(p)
    r, (loop,) = pair_loops(p, [0], [-4.0], p.n_r)
    assert np.allclose(loop, B.strength[:, None]*B.free_resolvent(-4.0).real, rtol=1e-10)


def test_lanczos():
    rng = np.random.default_rng(1)
    H = rng.normal(size=(60, 60))
    H = H + H.T
    v, w = rng.normal(size=60), rng.normal(size=(2, 60))
    z = 1.0 + 0.7j
    x = resolvent(lanczos(lambda q: H @ q, v, w, 180), z)
    assert np.allclose(x, w @ np.linalg.solve(z*np.eye(60) - H, v), rtol=1e-6)


def small(n_r=4, l_max=2, a=2.0, omega=4.0):
    p = Params(a=a, n_r=n_r, l_max=l_max, omega=omega, c_s=-300.0, c_t=0.0, n_nucleons=3)
    N = NeutronDeuteron(p, np.arange(1, 3)*np.pi/(1.5*(n_r + 1)*a))
    return N.set_coupling(pair_couplings(p, E_DEUTERON))


def test_correlators():
    """Both correlators agree with dense matrices, and the connected one is zero without the exchange."""
    N = small(3, 2).run(160)
    T, z = N.T, 1 + 1j + E_DEUTERON + 6.0
    eye = np.eye(T.dim)
    H = np.array([T.apply(v) for v in eye])
    H1 = np.array([T.apply(v, 1) for v in eye])
    A = np.array([T.antisymmetrize(v) for v in eye])
    S = N.sources
    D, disc = N.propagators(1 + 1j, E_DEUTERON)
    assert np.allclose(D - N.contact, 3*S @ np.linalg.solve(z*eye - H, A @ S.T), rtol=1e-6)
    assert np.allclose(disc - N.contact, S @ np.linalg.solve(z*eye - H1, S.T), rtol=1e-6)
    # the coupling enters as D = C + C G C, so that D^-1 = C^-1 - M_0 in the space of all states of the source
    assert np.allclose(D, D.T, rtol=1e-6)


def test_amplitude():
    """The amplitude on a coarse lattice below the threshold, without a parameter fitted to three nucleons."""
    N = small(8, 5, 1.5).run(200)
    X = ThreeBody("quartet", n=100)
    e_0, slope = N.threshold(X, E_DEUTERON)
    assert abs(e_0 - E_DEUTERON) < 0.7 and 0.6 < slope < 1.1
    ratio = N.amplitude(-1 + 1j, e_0)/X.amputated(N.k, N.k, -1 + 1j)
    assert np.abs(ratio - 1).max() < 0.25


def test_operators():
    """A pair of finite size gives the amplitude of the contact operator on shell if l_max resolves the center of mass."""
    X, on_shell_ratio = ThreeBody("quartet", n=100), {}
    for omega in (4.0, 1.0):
        N = small(9, 3, 2.0, omega).run(140)
        e_0, _ = N.threshold(X, E_DEUTERON)
        E = N.level(0, e_0, N.poles(X, E_DEUTERON).real[0] + E_DEUTERON - e_0)
        R = N.run_operator(N.extended_pairs(-10 + 1.5*omega), 140)
        ratio = [N.operator_amplitude(E + 1j*q, e_0, R)[0, 0]/N.amplitude(E + 1j*q, e_0)[0, 0] - 1 for q in (0.25, 0.5)]
        assert abs(ratio[1]) > 0.1                                      # the operators differ away from the shell
        on_shell_ratio[omega] = abs(2*ratio[0] - ratio[1])
    assert on_shell_ratio[1.0] < 0.02 < 0.1 < on_shell_ratio[4.0]
    # the general formula reproduces the amplitude of the contact operator, whose term without propagation is zero here
    R = N.run_operator(N.sources, 140)
    mixed = np.array([resolvent(c, 1 + 1j + e_0 + 1.5) for c in R[1]]).T
    assert np.allclose(mixed[:2] + N.contact, N.propagators(1 + 1j, e_0)[1]) and np.allclose(mixed[:2], mixed[2:])


def test_angular_cutoff():
    """With l <= cutoff*r the loops and the Hamiltonian are those of the space without the removed states."""
    p = Params(a=1.5, n_r=3, l_max=3, omega=3.0, c_s=-100.0, c_t=20.0, n_nucleons=3)
    on = allowed(p, 0.7)
    assert on.sum(axis=1).tolist() == [2, 3, 4]
    # one nucleon for each l without the removed radii, and the loop for L = 1 as a sum over the products of states
    r, (loop,) = pair_loops(p, [1], [-3.0], 3, cutoff=0.7)
    kin, direct = HBARC**2/(2*p.m_n), np.zeros((3, 3))
    for l in range(3):
        h = [np.diag(2*kin/p.a**2 + kin*x*(x + 1)/r**2) - kin/p.a**2*(np.eye(3, k=1) + np.eye(3, k=-1)) for x in (l, l + 1)]
        i, j = np.meshgrid(np.flatnonzero(on[:, l]), np.flatnonzero(on[:, l + 1]), indexing="ij")
        pairs = list(zip(i.ravel(), j.ravel()))
        H = np.array([[h[0][a, c]*(b == d) + (a == c)*h[1][b, d] for c, d in pairs] for a, b in pairs])
        G = np.linalg.inv(-3.0*np.eye(len(H)) - H)
        same = [(n, a) for n, (a, b) in enumerate(pairs) if a == b]
        weight = 2*(2*l + 1)*(2*l + 3)*w3j(l, l + 1, 1, 0, 0, 0)**2/(4*np.pi*p.a)
        for n, a in same:
            for m, c in same:
                direct[a, c] += weight*G[n, m]/r[a]**2
    assert np.allclose(loop, direct, rtol=1e-9)
    full, T = ThreeNucleons(p, "doublet", 50.0), ThreeNucleons(p, "doublet", 50.0, allowed=on)
    x = np.random.default_rng(2).normal(size=T.shape)*T.mask
    assert np.allclose(T.apply(x), full.apply(x)*T.mask) and np.allclose(T.antisymmetrize(x), full.antisymmetrize(x))


@pytest.mark.parametrize("disconnected", [False, True])
def test_propagation(disconnected):
    """The Trotter circuit of the fast engine agrees with the exact correlators up to an error of second order in dt."""
    p = Params(a=2.0, n_r=3, l_max=1, omega=4.0, c_s=0.0, c_t=0.0, n_nucleons=3)
    N = NeutronDeuteron(p, [0.2, 0.4]).set_coupling(np.array([[-250.0, -300.0, -320.0], [-200.0, -280.0, -330.0]])).run(60)
    Q = QuartetPropagation(N, disconnected)
    norm = np.sqrt(np.sum(Q.sources**2, axis=1))
    exact = [exact_correlators(c, [0.0, 0.2], not disconnected) for c in (N.disc if disconnected else N.full)]
    error = []
    for steps in (20, 40):
        step = Q.step(0.2/steps)
        x = [propagate(step, v, steps, sinks=Q.sources)[0][[0, -1]] for v in Q.sources]
        d = np.array(x)/np.outer(norm, norm)[:, None] - np.array(exact)/np.outer(norm, norm)[:, None]
        assert np.abs(d[:, 0]).max() < 1e-12
        error.append(np.abs(d[:, 1]).max())
    assert error[1] < 1e-2 and 3.7 < error[0]/error[1] < 4.3


def test_effective_range():
    """The fit at complex energies reproduces a known expansion, and that of the exact amplitude within 3 percent."""
    X, E = ThreeBody("quartet", n=100), np.array([0.25, 0.5, 0.75, 1.0]) + 1j
    assert np.allclose(effective_range(E, -1/4.0 + 0.6*X.momentum(E)**2, X), (4.0, 1.2))
    a, _ = effective_range(E, np.array([X.k_cot_delta(e) for e in E]), X)
    assert abs(a/X.scattering_length() - 1) < 0.03


def test_interpolation_for_sources_with_the_deuteron():
    X = ThreeBody("quartet")
    k = np.array([0.1, 0.2, 0.3])
    for eps, limits in ((1.0, (0.01, 0.005)), (4.0, (np.inf, 0.03))):
        E = 0.5 + 1j*eps
        for deuteron, limit in zip((False, True), limits):
            T = X.amputated_deuteron(k, E) if deuteron else X.amputated(k, k, E)
            w, c = on_shell_weights(k, E, X, deuteron)
            assert abs((c + X.scattering_amplitude(w @ T @ w))/X.amplitude(E) - 1) < limit
    # both exchange terms are equal at the momentum of the energy
    q = X.momentum(E)
    assert np.allclose(X.deuteron_exchange(q, q, E), X.exchange_amplitude(q, q, E))
    assert np.allclose(X.deuteron_vertex(q, 0.3), X.exchange_amplitude(q, 0.3, E))
