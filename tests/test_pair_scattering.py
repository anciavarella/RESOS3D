"""The projection and the common exponent against the exact evolution and the mean field."""
import numpy as np
import pytest

from rlm3d.basis import Params
from rlm3d.hamiltonian import hamiltonian_terms
from rlm3d.pair_scattering import Charges, Exponent, evolve_exponent, evolve_projected, one_radius_source
from rlm3d.separate_field import Sectors, cluster, correlators, derivative, evolve, exact, point_source


def setup(A, l_max=1, n_r=1):
    p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=-825.0, c_t=-75.0, n_nucleons=A)
    S = Sectors(hamiltonian_terms(p), p.n_modes, max(A, 3))
    return p, S, Charges(S, p), point_source(p, A) if A <= 4 or n_r > 1 else one_radius_source(p, A)


def error(S, psi, A, dt):
    t = dt*np.arange(len(psi))
    return abs(correlators(psi)[0] - exact(S, psi[0].real, A, t))


@pytest.mark.parametrize("A, l_max, n_r", [(2, 1, 1), (3, 1, 1), (3, 0, 2), (4, 0, 2)])
def test_exact_without_removed_terms(A, l_max, n_r):
    p, S, Q, source = setup(A, l_max, n_r)
    a = sum(x*evolve_projected(S, Q, m, A, 0.00125, 40, 10) for x, m in source)
    b = sum(x*evolve_exponent(S, Q, m, A, 0.00125, 40, 10) for x, m in source)
    assert abs(a[0] - b[0]).max() == 0          # also the signs of the source
    assert abs(np.linalg.norm(a[0]) - 1) < 1e-14
    assert max(error(S, a, A, 0.0125).max(), error(S, b, A, 0.0125).max()) < 1e-6
    assert abs(a - b).max() < 1e-6


def test_projection_is_the_mean_field_for_a_determinant():
    """At t = 0 the preceding nucleons are in a determinant, and the projection and the contractions act equally on it."""
    p, S, Q, source = setup(4)
    modes = source[0][1]
    rng = np.random.default_rng(2)
    psi = np.ones(1, complex)
    for n, m in enumerate(modes[:3]):
        psi = S.multiply(1, psi, n, cluster(S, (m,), 1))
    x = cluster(S, (modes[3],), 2)
    code = Q.mode[modes[3]]
    allowed = Q.sets[2][None, :] - Q.sets[1][:, None] == code
    x[2] = rng.normal(size=x[2].shape)*allowed
    vacuum, field = derivative(S, 1, x, 2, 2, None), derivative(S, 1, x, 2, 3, S.density(psi, 3))
    after = S.multiply(1, psi, 3, x)
    target = 1j*(S.multiply(1, S.h[3].T @ psi, 3, x) - S.h[4].T @ after) - S.multiply(1, psi, 3, vacuum)
    y, rest = Q.project(psi, 3, 2, target, int(code), int(sum(Q.mode[m] for m in modes)), 1e-9)
    a = S.multiply(1, psi, 3, y)
    b = S.multiply(1, psi, 3, {k: field[k] - vacuum[k] for k in field})
    assert np.linalg.norm(b) > 0.1 and rest > 0.01
    assert np.linalg.norm(a - b) < 1e-7*np.linalg.norm(b)


def test_projection_conserves_the_norm():
    p, S, Q, source = setup(5)
    psi = evolve_projected(S, Q, source[0][1], 2, 0.0025, 24, 8, cut=1e-7)
    assert abs(np.linalg.norm(psi, axis=1) - 1).max() < 2e-3


def test_correlator_is_the_exponential_of_the_first_coefficient():
    p, S, Q, source = setup(4)
    modes = source[0][1]
    e = Exponent(S, Q, modes, 2)
    y = np.random.default_rng(3).normal(size=e.n + 1)*0.1
    assert abs(e.bra(y) @ e.bra(0*y) - np.exp(y[0])) < 1e-14


def test_errors_are_smaller_than_with_the_mean_field():
    p, S, Q, source = setup(4)
    modes, dt = source[0][1], 0.0025
    field = error(S, evolve(S, modes, (1,)*4, 2, "state", dt, 12), 4, dt)
    projected = error(S, evolve_projected(S, Q, modes, 2, dt, 12), 4, dt)
    exponent = error(S, evolve_exponent(S, Q, modes, 2, dt, 12), 4, dt)
    assert projected[-1] < exponent[-1] < 0.1*field[-1]


def test_source():
    with pytest.raises(ValueError):
        one_radius_source(Params(a=2.0, n_r=2, l_max=1, omega=4.0, c_s=0, c_t=0, n_nucleons=5), 5)
