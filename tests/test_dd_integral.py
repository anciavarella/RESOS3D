"""The integral equation in time for two deuterons against the exact evolution of four nucleons."""
import numpy as np
import pytest

from rlm3d.angular import orbitals
from rlm3d.basis import Params
from rlm3d.dd_integral import (DISCONNECTED, Kernel, Resolvent, extrapolate, ground_state, rotation, solve_time,
                                trap_effective_range)
from rlm3d.factorized import FourNucleons


def setup(n_r, l_max):
    c = -np.linspace(700, 1500, n_r)
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=4)
    return FourNucleons(p, c), Kernel(p, c)


def pair_at_a_point(Q, K, x):
    """f of the state x[p1, n1, p2, n2] with the pair (p1, n1) on the z axis, from the definition."""
    o, n_r, d = orbitals(Q.p.l_max), Q.p.n_r, Q.d
    z = np.array([np.sqrt((2*l + 1)/(4*np.pi)) if m == 0 else 0 for l, m in o])
    i = np.arange(n_r)
    y = np.einsum('nabx,a,b->nx', x.reshape(n_r, d, n_r, d, -1)[i, :, i], z, z)
    y = y.reshape(n_r, n_r, d, n_r, d)
    out = np.zeros(K.shape, complex)
    for a, (l2, m2) in enumerate(o):
        for b, (l4, m4) in enumerate(o):
            if m2 >= 0 and m4 == -m2:
                out[:, :, l2, :, l4, m2] = y[:, :, a, :, b]
    return out


def test_rotation():
    d = rotation(1, 0.3)
    assert d[1, 1] == pytest.approx(np.cos(0.3)) and d[2, 1] == pytest.approx(-np.sin(0.3)/np.sqrt(2))


@pytest.mark.parametrize("n_r,l_max", [(3, 0), (3, 1), (2, 2)])
def test_kernel_against_the_free_evolution(n_r, l_max):
    """K(t) phi/2 is the amplitude of the state (1 - P_13) S after the evolution without the contact interaction."""
    Q, K = setup(n_r, l_max)
    S = Q.source(0.3, 4.0, n_theta=24)
    phi = K.source(0.3, 4.0)
    x = S - S.transpose(2, 1, 0, 3)
    for t in (0.0, 0.07, 0.05 - 0.03j):
        y = x.astype(complex)
        for i in range(4):
            e, u = np.linalg.eigh(Q.h)
            y = Q._along((u*np.exp(-1j*e*t)) @ u.T, y, i)
        want, got = pair_at_a_point(Q, K, y), K.apply(t, phi/2)
        scale = np.vdot(got, want)/np.vdot(got, got)            # the source of FourNucleons is normalized
        assert abs(scale.imag) < 1e-10*abs(scale)
        assert np.abs(scale*got - want).max() < 1e-9*np.abs(want).max()


@pytest.mark.parametrize("n_r,l_max", [(4, 0), (3, 1)])
def test_correlator_against_the_exact_evolution(n_r, l_max):
    Q, K = setup(n_r, l_max)
    S = Q.source(0.2, 4.0, n_theta=24)
    sink = 4*Q.antisymmetrize(S)
    want, y = [np.sum(sink*S)], S.astype(complex)
    for _ in range(2):
        y = Q.evolve(y, (0, 1, 2, 3), 0.04)
        want.append(np.sum(sink*y))
    got = [solve_time(K, [K.source(0.2, 4.0)], 0.02/2**k, 4*2**k)[:, 0, 0] for k in range(4)]
    errors = [np.abs(x[::2*2**k]/x[0] - np.array(want)/want[0]).max() for k, x in enumerate(got)]
    assert 3.3 < errors[2]/errors[3] < 4.7
    x = extrapolate(got)[::2]
    assert np.abs(x/x[0] - np.array(want)/want[0]).max() < 1e-6


def test_disconnected_correlator():
    """The equation without the exchange terms is the product of the evolutions of the two pairs."""
    Q, K = setup(3, 1)
    S = Q.source(0.2, 4.0, n_theta=24)
    want = np.array([2*np.sum(S*Q.evolve(Q.evolve(S.astype(complex), (0, 1), t), (2, 3), t)) for t in (0, 0.08)])
    got = extrapolate([solve_time(K, [K.source(0.2, 4.0)], 0.02/2**k, 4*2**k, terms=DISCONNECTED)[:, 0, 0] for k in range(4)])
    assert abs(got[-1]/got[0] - want[1]/want[0]) < 1e-6


def test_resolvent_against_the_exact_one():
    """The matrix of correlators at a complex energy above the threshold of two deuterons."""
    from scipy.sparse.linalg import LinearOperator, gmres
    Q, K = setup(3, 1)
    z, ks = -4.0 + 1.0j, (0.1, 0.4)
    S = [Q.source(k, 4.0, n_theta=24) for k in ks]
    A = LinearOperator((S[0].size,)*2, dtype=complex, matvec=lambda x: z*x - Q.apply(x.reshape(S[0].shape), (0, 1, 2, 3)).ravel())
    x = [gmres(A, s.ravel().astype(complex), rtol=1e-11, restart=200)[0].reshape(s.shape) for s in S]
    want = np.array([[np.sum(4*Q.antisymmetrize(a)*b) for b in x] for a in S])
    phi = [K.source(k, 4.0) for k in ks]
    norm = [np.sqrt(np.sum(4*Q.antisymmetrize(s)*s)/K.overlap(f, K.apply(0, f/2)).real) for s, f in zip(S, phi)]
    got = Resolvent(K, z, n_gauss=8).correlator(phi)*np.outer(norm, norm)
    assert np.abs(got - want).max() < 1e-7*np.abs(want).max()
    assert np.abs(got - got.T).max() < 1e-7*np.abs(want).max()


def test_energy_in_the_trap():
    """The lowest antisymmetric state with angular momentum zero, from the exact Hamiltonian."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    Q, _ = setup(3, 1)
    c, trap = -np.array([900., 1500., 2500.]), 3.0
    Q, K = FourNucleons(Q.p, c), Kernel(Q.p, np.tile(c, (3, 1)), trap)
    for l in range(2):
        i = np.arange(Q.dim).reshape(3, 4)[:, [0] if l == 0 else [1, 2, 3]].ravel()
        Q.h[i, i] += np.repeat(Q.p.m_n*trap**2*K.r**2/(2*197.327**2), 2*l + 1)
    shape = (Q.dim,)*4

    def matvec(x):
        x = Q.antisymmetrize(x.reshape(shape))
        return (Q.antisymmetrize(Q.apply(x, (0, 1, 2, 3))) - 500*x).ravel()
    S = Q.source(0.2, 4.0, n_theta=24)
    e = eigsh(LinearOperator((S.size,)*2, dtype=float, matvec=matvec), 1, which='SA', v0=Q.antisymmetrize(S).ravel())[0][0] + 500
    got, _ = ground_state(K, e - 2.0, e - 1.0, n_gauss=8)
    assert abs(got - e) < 1e-4


def test_formula_of_the_trap():
    """The energy for a small scattering length in first order, with the reduced mass m."""
    a, trap = 0.01, 1.0
    shift = 2/np.sqrt(np.pi)*a*np.sqrt(938.92*trap)/197.327*trap
    assert -1/trap_effective_range(1.5*trap + shift, trap)[0] == pytest.approx(a, rel=1e-2)
