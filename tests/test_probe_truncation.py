"""General contractions (rlm3d/probe_contraction.py) and the proposed changes of the truncation of the probe (rlm3d/probe_truncation.py)."""
from itertools import combinations, permutations

import numpy as np
import pytest

from rlm3d import probe_contraction as pc
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe, generator_matrix, growth_rate, hopping
from rlm3d.probe_truncation import ClassProbe, ClosureProbe, adjoint, box_symmetries, consistency, growing_modes, integrated, stationary_densities
from .helpers import Fock


def symmetric(N, rng):
    Y = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4)
    return Y + Y.transpose(1, 0, 3, 2)


@pytest.fixture(scope="module")
def nucleus():
    """Four nucleons on four sites with their densities."""
    box = OpenBox((2, 2, 1), 2.0, (12.0, -40.0))
    X = ExactNucleus(box, 1)
    psi = X.ground_state()[1]
    rho = X.density(psi).real
    G = X.expectation(psi, psi).two.real
    return box, X, psi, rho, G


def test_contractions_of_rank_3(nucleus):
    """C z and C^2 z/2 + Lambda z for the terms of rank 3 against the functions of Probe, which are tested against the sum over all operators and components."""
    box, X, psi, rho, G = nucleus
    N, rng = box.N, np.random.default_rng(0)
    Y, P, lam = symmetric(N, rng), Probe(box.h, box.V, rho, 2, G), pc.pair_cumulant(G, rho)
    z = [pc.third_rank(box.V, Y)]
    W = pc.symmetric(pc.single(z, 3, rho))
    assert np.abs(W - P.field_two(Y)).max() < 1e-12*np.abs(W).max()
    one = pc.pairs(z, 3, lam) + pc.double(z, 3, rho)
    assert np.abs(one - P.one_from_three(Y)).max() < 1e-12*np.abs(one).max()
    assert np.abs(pc.single([(pc.single(z, 3, rho), (0, 1))], 2, rho) - 2*pc.double(z, 3, rho)).max() < 1e-10
    # the same operator without the use of the diagonal nucleon
    dense, s = np.zeros((N,)*6, complex), np.arange(N)
    dense[:, :, s, :, :, s] = z[0][0].transpose(2, 0, 1, 3, 4)
    sigma = rng.normal(size=(N, N))
    select = lambda ups, lows: (3 in ups) != (3 in lows)
    a, b = pc.pairs(z + [(sigma, (3,))], 4, lam, select=select), pc.pairs([(dense, (0, 1, 2)), (sigma, (3,))], 4, lam, select=select)
    assert np.abs(a - b).max() < 1e-12*np.abs(a).max()
    # the contraction of the open block gives each set of two blocks twice
    assert np.sum(pc.pairs([(a, (0, 1))], 2, lam)) == pytest.approx(2*pc.contract(z + [(sigma, (3,))], 4, pc.crossed_pairs(), lam=lam))


def spin_orbitals(X, R):
    """The tensor of the same operator for the modes (site, component)."""
    N = X.shape[0]
    site, spin = np.arange(4*N)//4, np.arange(4*N) % 4
    same = spin[:, None] == spin[None]
    out = X[np.ix_(*(site,)*(2*R))].astype(complex)
    for i in range(R):
        out = out*same.reshape([4*N if q in (i, R + i) else 1 for q in range(2*R)])
    return out


def antisymmetric(X, R):
    """The average over the permutations of the c^dag and of the c with their signs, which does not change the operator."""
    out = 0
    for p in permutations(range(R)):
        sign = pc._parity(p)
        out = out + sign*X.transpose(*p, *range(R, 2*R))
    X, out = out, 0
    for p in permutations(range(R)):
        sign = pc._parity(p)
        out = out + sign*X.transpose(*range(R), *(R + i for i in p))
    n = len(list(permutations(range(R))))
    return out/n**2


def test_components_against_spin_orbitals():
    """The rules for the four components against the same contractions with one component for the modes (site, component), and the crossed blocks against a sum that is written for antisymmetric tensors."""
    N, rng = 2, np.random.default_rng(1)
    M = 4*N
    random = lambda *n: rng.normal(size=n) + 1j*rng.normal(size=n)
    Z, rho, lam, x = random(*(N,)*6), random(N, N), random(*(N,)*4), random(N, N)
    lam = lam + lam.transpose(1, 0, 3, 2)
    site, spin = np.arange(M)//4, np.arange(M) % 4
    same = (spin[:, None] == spin[None]).astype(float)
    rho_so = rho[np.ix_(site, site)]*same
    direct = lam[np.ix_(site, site, site, site)]*same[:, None, :, None]*same[None, :, None, :]
    lam_so = direct - direct.transpose(0, 1, 3, 2)
    Z_so, x_so = spin_orbitals(Z, 3), x[np.ix_(site, site)]*same
    z, z_so = [(Z, (0, 1, 2))], [(Z_so, (0, 1, 2))]
    for name, a, b in (("single", pc.single(z, 3, rho), pc.single(z_so, 3, rho_so, components=1)), ("double", pc.double(z, 3, rho), pc.double(z_so, 3, rho_so, components=1)),
                       ("pairs", pc.pairs(z, 3, lam), pc.pairs(z_so, 3, lam_so/2, components=1))):
        R = a.ndim//2
        # the results are compared as antisymmetric tensors, since the tensor of an operator is not unique
        assert np.abs(antisymmetric(spin_orbitals(a, R), R) - antisymmetric(b, R)).max() < 1e-10*np.abs(b).max(), name
    crossed = pc.contract(z + [(x, (3,))], 4, pc.crossed_pairs(), lam=lam)
    assert crossed == pytest.approx(pc.contract(z_so + [(x_so, (3,))], 4, pc.crossed_pairs(), lam=lam_so/2, components=1))
    # for an antisymmetric tensor the nine sets of blocks are equal, and the sign of the first one is that of an even permutation
    A = antisymmetric(Z_so, 3)
    assert crossed == pytest.approx(9*np.einsum("abcdef,gh,cgef,abdh->", A, x_so, lam_so, lam_so, optimize=True))


def fock_state(box, M=12):
    """The ground state of four nucleons on three sites in the Fock space."""
    F, N = Fock(M), 3
    number = [(F.cd[j] @ F.c[j]).diagonal().real for j in range(M)]
    use = np.flatnonzero(np.all([sum(number[s::4]) == 1 for s in range(4)], axis=0))
    H = sum(box.h[x, y]*(F.cd[4*x + s] @ F.c[4*y + s]) for x in range(N) for y in range(N) for s in range(4)).toarray()[np.ix_(use, use)].real
    H = H + np.diag(sum(box.V[i//4, j//4]*number[i][use]*number[j][use] for i in range(M) for j in range(i + 1, M)))
    full = np.zeros(2**M)
    full[use] = np.linalg.eigh(H)[1][:, 0]
    return F, full


def test_cumulant_of_three_nucleons():
    """The product of two lam joined by the sign of 2 n - 1 against the exact cumulant of three nucleons for a weak interaction.

    The exact cumulant is the expectation value of an operator of rank 3 in the Fock space without all contractions with rho and lam. The product is its second order for the operators that do not change the number of
    particles above the occupied orbital, and these parts of a random operator are compared.
    """
    N, M, rng = 3, 12, np.random.default_rng(3)
    box = OpenBox((3, 1, 1), 2.0, (0.12, -0.4))
    X = ExactNucleus(box, 1)
    psi = X.ground_state()[1]
    F, full = fock_state(box)
    one = [F.c[a] @ full for a in range(M)]
    two = [[F.c[b] @ one[a] for b in range(M)] for a in range(M)]
    T = np.array([[[F.c[c] @ two[a][b] for c in range(M)] for b in range(M)] for a in range(M)]).reshape(M**3, -1)
    D = (T @ T.T).reshape((M,)*6)                                     # <c^dag_a c^dag_b c^dag_c c_f c_e c_d>
    rho, G = X.density(psi).real, X.expectation(psi, psi).two.real
    lam = pc.pair_cumulant(G, rho)
    n, U = np.linalg.eigh(rho)
    sigma = (U*np.sign(2*n - 1)) @ U.T
    singles = [x[0] for x in pc.singles(3)]
    products = [list(x) for x in combinations(singles, 3) if len({y[1] for y in x}) == 3 and len({y[2] for y in x}) == 3]
    rest = lambda i: tuple(q for q in range(3) if q != i)
    mixed = [[("rho", i, j), ("lam", rest(i), rest(j))] for i in range(3) for j in range(3)]
    Z = np.einsum("abcdef,ai,bj,ck,dl,em,fn->ijklmn", rng.normal(size=(N,)*6) + 1j*rng.normal(size=(N,)*6), U, U, U, U, U, U, optimize=True)
    above = (n < 0.5).astype(int)
    up = above[:, None, None] + above[None, :, None] + above[None, None, :]
    for count in (1, 2):
        mask = (up[:, :, :, None, None, None] == count) & (up[None, None, None] == count)
        part = np.einsum("ijklmn,ai,bj,ck,dl,em,fn->abcdef", Z*mask, U, U, U, U, U, U, optimize=True)
        z = [(part, (0, 1, 2))]
        exact = np.sum(spin_orbitals(part, 3)*D) - pc.contract(z, 3, products, rho) - pc.contract(z, 3, mixed, rho, lam)
        product = -pc.contract(z + [(sigma, (3,))], 4, pc.crossed_pairs(), lam=lam)
        assert abs(product - exact) < 0.01*abs(exact)
    # for a determinant lam and the product vanish
    phi = np.linalg.eigh(box.h)[1][:, :1]
    r = phi @ phi.T
    g = np.multiply.outer(r, r).transpose(0, 2, 1, 3)
    assert np.abs(pc.pair_cumulant(16*g - 4*g.transpose(0, 1, 3, 2), r)).max() < 1e-12


def test_growth_rate():
    """The largest growth rate from Arnoldi vectors of the evolution against the eigenvalues of the full matrix for 8 sites, and real frequencies without the field."""
    box = OpenBox((2, 2, 2), 2.0, (20.0, -15.654))
    X = ExactNucleus(box, 1)
    psi = X.ground_state()[1]
    rho, rng = X.density(psi).real, np.random.default_rng(0)
    theta, Y = rng.normal(size=(8, 8)) + 0j, symmetric(8, rng)
    P = Probe(box.h, box.V, rho, 2)
    # the derivative from the hopping against the exact evolution over a short time
    e, w = np.linalg.eigh(box.h)
    a, b = P.free(theta, Y, (w*np.exp(-1j*e*1e-7)) @ w.T)
    c, d = hopping(box.h, theta, Y)
    assert np.abs((a - theta)/1e-7 - c).max() < 1e-3 and np.abs((b - Y)/1e-7 - d).max() < 1e-3
    exact = growth_rate(P, k=4, dense=True)
    assert exact[0] > 5 and abs(growth_rate(P)[0] - exact[0]) < 0.02
    assert exact[0] - 0.1 < growth_rate(P, tau=0.05, power=4.0)[0] <= exact[0] + 1e-6
    assert abs(growth_rate(Probe(box.h, box.V, None, 2), dense=True)[0]) < 1e-9 and growth_rate(Probe(box.h, box.V, None, 2), restarts=3)[0] == 0
    assert abs(growth_rate(Probe(box.h, box.V, rho, 1), dense=True)[0]) < 1e-9


def test_growing_modes():
    """The sum over the eigenvectors of the generator against the evolution, for four nucleons on four sites."""
    box = OpenBox((2, 2, 1), 2.0, (20.0, -15.654))
    X = ExactNucleus(box, 1)
    psi = X.ground_state()[1]
    theta, right, J = box.probe((0.0, 0.79, 0.3))
    values = [X.expectation(psi, X.act(X.one_body(M), psi)) for M in (right, J)]
    P = Probe(box.h, box.V, X.density(psi).real, 2)
    t = 0.001*np.arange(101)
    C = np.array([[x(*y) for x in values] for y in P.evolve(theta, 0.001, 100)])
    rates, modes, stable, weight = growing_modes(P, theta, values, t)
    assert np.abs(modes - C).max() < 1e-6*abs(C[0, 0])
    assert (rates.real.max() > 0.01) == (weight[1] > 0) and abs(stable[0, 0] - C[0, 0]) == pytest.approx(weight[0]*abs(C[0, 0])) and weight[0] <= weight[1]


def test_operator_on_the_state():
    """The operator of rank 2 applied to the exact state against the expectation values, and the norm from the elements with sorted indices."""
    for shape, n in (((2, 2, 1), 1), ((2, 2, 1), 2), ((3, 1, 1), 1)):
        box, rng = OpenBox(shape, 2.0, (12.0, -40.0)), np.random.default_rng(0)
        X, N = ExactNucleus(box, n), box.N
        psi = X.ground_state()[1]
        assert np.abs(psi - psi.transpose(1, 0, 2, 3)).max() < 1e-10 and np.abs(psi - psi.transpose(3, 1, 2, 0)).max() < 1e-10
        theta, Y = rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N)), symmetric(N, rng)
        chi = X.act(X.one_body(box.probe((0.3, 0, 1.1))[1]), psi)
        v = X.apply_operator(*adjoint(theta, Y), psi)
        assert np.vdot(v, chi) == pytest.approx(X.expectation(psi, chi)(theta, Y))
        keep, weight = X.symmetric_part()
        assert weight.sum() == X.D**4 and np.sum(weight*np.abs(v.ravel()[keep])**2) == pytest.approx(np.vdot(v, v).real)
        assert np.abs(X.expand(v.ravel()[keep]) - v).max() < 1e-10
        # the same elements with reduced storage, in single precision
        assert np.abs(X.apply_operator_reduced(*adjoint(theta, Y), psi) - v.ravel()[keep]).max() < 1e-5*np.abs(v).max()


def test_divided_evolution():
    """For two nucleons the rank 2 without a field is exact, so that <a(s_1)|a(-s_2)> is the exact correlator at s_1 + s_2 for every division."""
    N, rng = 4, np.random.default_rng(0)
    box = OpenBox((2, 2, 1), 2.0, (20.0, -15.654))
    H = (np.kron(box.h, np.eye(N)) + np.kron(np.eye(N), box.h) + np.diag(box.V.ravel()))
    e, u = np.linalg.eigh(H)
    psi = u[:, 0]
    theta = box.probe((0.0, 0.79, 0.3))[0]
    chi = (np.kron(theta, np.eye(N)) + np.kron(np.eye(N), theta)).conj().T @ psi

    def vector(theta, Y):
        """Theta^dag |Psi> for two nucleons of different components."""
        O = np.kron(theta, np.eye(N)) + np.kron(np.eye(N), theta) + Y.reshape(N*N, N*N)
        return O.conj().T @ psi
    P, dt = Probe(box.h, box.V, None, 2), 0.005
    plus = np.array([vector(*x) for x in P.evolve(theta, dt, 40)])
    minus = np.array([vector(*x) for x in P.evolve(theta, -dt, 40)])
    assert np.abs(plus[0] - chi).max() < 1e-12
    t = dt*np.arange(81)
    exact = (np.exp(-1j*np.outer(t, e - e[0]))*np.abs(u.T @ chi)**2).sum(axis=1)
    O = plus.conj() @ minus.T
    i, j = np.meshgrid(np.arange(41), np.arange(41), indexing="ij")
    assert np.abs(O - exact[i + j]).max() < 1e-5


def test_consistent_replacement(nucleus):
    """For the interaction V[k, x] = (v_k + v_x)/2 the terms of rank 3 are sum_p c^dag_p y c_p, and the consistent replacement gives (A - 2) y. For a determinant the rule of contractions is consistent."""
    box, X, psi, rho, G = nucleus
    N, rng = box.N, np.random.default_rng(0)
    theta, Y, v = np.zeros((N, N), complex), symmetric(N, rng), rng.normal(size=N)
    V = (v[:, None] + v[None, :])/2
    a = ClosureProbe(box.h, V, rho, G, 4, consistent=True).derivative(theta, Y)
    b = Probe(box.h, V, None, 2).derivative(theta, Y)
    phase = (v[:, None, None, None] + v[None, :, None, None] - v[None, None, :, None] - v[None, None, None, :])/2
    assert np.abs(a[1] - b[1] - 2j*phase*Y).max() < 1e-10 and np.abs(a[0]).max() < 1e-10
    lam = pc.pair_cumulant(G, rho)
    assert consistency(X, psi, 4, Y, rho, lam) > 0.05
    # the determinant of the lowest orbital of the box without an interaction
    free = ExactNucleus(OpenBox((2, 2, 1), 2.0, (0.0, 0.0)), 1)
    state = free.ground_state()[1]
    r = free.density(state).real
    assert consistency(free, state, 4, Y, r) < 1e-8
    # in this case the correction does not change the operator at the left of the state
    P = ClosureProbe(box.h, box.V, r, None, 4, consistent=True)
    c, d = P.derivative(theta, Y)
    e, f = Probe(box.h, box.V, r, 2).derivative(theta, Y)
    change = free.apply_operator(*adjoint(c - e, d - f), state)
    assert np.abs(change - np.vdot(state, change)*state).max() < 1e-8 and np.abs(d - f).max() > 1e-3


def test_damping_and_integral(nucleus):
    """The damped part of Y has no expectation value of its terms of rank 1 and 2 in a determinant, and the integral of a polynomial against the exact one."""
    box, X, psi, rho, G = nucleus
    N, rng = box.N, np.random.default_rng(0)
    theta, Y = np.zeros((N, N), complex), symmetric(N, rng)
    phi = np.linalg.eigh(box.h)[1][:, :1]
    r = phi @ phi.T
    a = ClosureProbe(box.h, box.V, r, None, 4, damping=0.7).derivative(theta, Y)
    b = Probe(box.h, box.V, r, 2).derivative(theta, Y)
    assert np.abs(a[1] - b[1] + 0.7*Y).max() < 1e-12
    g = np.multiply.outer(r, r).transpose(0, 2, 1, 3)
    two = 16*g - 4*g.transpose(0, 1, 3, 2)
    # <Y> = C^2 Y/2 and <C Y> = C^2 Y in the determinant
    assert np.sum((a[1] - b[1])*two)/2 == pytest.approx(-np.sum((a[0] - b[0])*4*r)/2)
    t = np.linspace(0, 1, 21)
    assert np.abs(integrated(t, 4*t**3 - t) - (t**4 - t**2/2)).max() < 1e-5


def test_class_of_rank_3():
    """The expectation value of the operators with two nucleons at fixed sites against the Fock space, and the power of the time in the error of the correlator without a field, which is 3 for the rank 2 and 4 with this class."""
    box, N = OpenBox((3, 1, 1), 2.0, (12.0, -40.0)), 3
    X = ExactNucleus(box, 1)
    psi = X.ground_state()[1]
    F, full = fock_state(box)
    full = full*np.sign(full[np.abs(full).argmax()])
    right = box.probe((0.3, 0, 1.1))[1]
    chi = X.act(X.one_body(right), psi)
    other = sum(right[k, m]*(F.cd[4*k + s] @ (F.c[4*m + s] @ full)) for k in range(N) for m in range(N) for s in range(4))
    T = X.class_expectation(psi, chi)
    for k, l, x, m in ((0, 1, 2, 1), (2, 2, 2, 0), (1, 0, 0, 1), (0, 1, 1, 1), (2, 0, 2, 2)):
        value = sum(np.vdot(F.c[4*x + c] @ (F.c[4*l + b] @ (F.c[4*k + a] @ full)), F.c[4*x + c] @ (F.c[4*l + b] @ (F.c[4*m + a] @ other))) for a in range(4) for b in range(4) for c in range(4))
        assert T[k, l, x, m] == pytest.approx(value)
    box = OpenBox((2, 2, 1), 2.0, (20.0, -15.654))
    X = ExactNucleus(box, 2)
    E, psi = X.ground_state()
    theta, right, _ = box.probe((0.0, 0.79, 0.79))
    chi = X.act(X.one_body(right), psi) - 4*np.sum(right*X.density(psi))*psi
    e, w = X.response(chi)
    value, three = X.expectation(psi, chi), X.class_expectation(psi, chi)
    t = 0.0025*np.arange(9)
    exact = np.exp(-1j*np.outer(t, e - E)) @ w
    error = lambda P: np.abs(np.array([value(*x[:2]) + (np.sum(x[2]*three) if len(x) == 3 else 0) for x in P.evolve(theta, 0.0025, 8)]) - exact)
    a, b = error(Probe(box.h, box.V, None, 2)), error(ClassProbe(box.h, box.V))
    assert 7 < a[8]/a[4] < 9 and 14 < b[8]/b[4] < 18 and b[8] < a[8]


def test_stationary_densities(nucleus):
    """The Newton steps remove the change of the expectation values of the kept operators, and the densities of a state without an interaction are stationary."""
    box, X, psi, rho, G = nucleus
    r, g, record = stationary_densities(box, rho, G, 4)
    assert record["start"] > 1 and record["end"] < 1e-9 and record["steps"] < 20 and record["projection"] < 1e-12
    assert np.trace(r) == pytest.approx(1) and np.abs(np.einsum("klml->km", g) - 12*r).max() < 1e-9
    # the solution is a fixed point of the function
    assert stationary_densities(box, r, g, 4)[2]["steps"] == 0
    free = OpenBox((2, 2, 1), 2.0, (0.0, 0.0))
    state = ExactNucleus(free, 1)
    psi = state.ground_state()[1]
    assert stationary_densities(free, state.density(psi).real, state.expectation(psi, psi).two.real, 4)[2]["start"] < 1e-9
    assert len(box_symmetries(box.x)) == 16 and len(box_symmetries(OpenBox((2, 2, 2), 2.0, (0.0, 0.0)).x)) == 48


def test_divided_evolution_in_the_periodic_box():
    """The overlap of Theta(s)^dag |Psi_0> with the part of Theta^dag |Psi_0> with the momentum of the probe against the correlator from the expectation values, for the model of helium-4 with L = 2."""
    from rlm3d.alpha_cubic import Alpha
    from rlm3d.cubic import CubicParams
    from rlm3d.probe_cubic import NucleusResponse, localized
    from rlm3d.probe_truncation import apply_distinct, from_overlaps, momentum_part
    X = Alpha(CubicParams(2.0, 2, 0.0, 0.0), (-20.0, -5.0))
    E, f = X.ground_state()
    q, N = (0, 1, 1), 8
    R = NucleusResponse(X, f, q, 2.0)
    local = localized(X.p, X.full(f), 2.0)
    P = Probe(R.h, X.V, R.rho, 2)
    parts, C = [], []
    for y in P.evolve(R.theta, 0.01, 6):
        parts.append(momentum_part(X.p, apply_distinct(*adjoint(*y), local), q).ravel())
        C.append(R.values["exact"][0](*y))
    O = N**3*(np.array(parts).conj() @ np.array(parts).T)
    assert np.abs(O[:, 0] - np.array(C)).max() < 1e-10*abs(C[0])
    assert C[0].real == pytest.approx(X.response(f, q)[1].sum())
    # the full state with the probe has only the momentum of the probe
    excited = apply_distinct(*adjoint(R.theta, None), X.full(f))
    assert np.abs(momentum_part(X.p, excited, (0, 1, 0))).max() < 1e-10 and N*np.sum(np.abs(momentum_part(X.p, excited, q))**2) == pytest.approx(C[0].real)
    corr, estimate = from_overlaps(O)
    assert corr[3] == O[2, 1] and estimate[0] == 0 and estimate[2] == pytest.approx(max(abs(O[2, 0] - O[1, 1]), abs(O[0, 2] - O[1, 1])))


@pytest.mark.parametrize("n", [1, 2])
def test_derivative_for_a_determinant(n):
    """For a determinant the removed normal ordered terms have no expectation value with a one-body operator, so that the derivative of the correlator with the replacement is the exact one.

    The operator has random coefficients, and the Hamiltonian contains the interaction, for which the determinant is not an eigenstate. The exact derivative is i (<H Phi| O |chi> - <Phi| O H |chi>).
    """
    box, rng = OpenBox((2, 2, 1), 2.0, (20.0, -15.654)), np.random.default_rng(0)
    X, N = ExactNucleus(box, n), box.N
    phi = np.linalg.eigh(box.h + 0.3*np.diag(rng.normal(size=N)))[1][:, :n]
    u = np.array([np.linalg.det(phi[list(s)]) for s in X.sets])
    psi = np.einsum("a,b,c,d->abcd", u, u, u, u)
    psi /= np.sqrt(np.sum(psi**2))
    rho = phi @ phi.T
    assert np.abs(X.density(psi) - rho).max() < 1e-12
    chi = X.act(X.one_body(box.probe((0.3, 0.79, 0.4))[1]), psi)
    chi = chi - np.vdot(psi, chi)*psi
    theta, Y, Z = rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N)), symmetric(N, rng), rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4)
    Z = Z + Z.transpose(0, 2, 1, 3)

    def value(left, right, o):
        out = X.expectation(left, right)(o[0], o[1])
        return out + np.sum(o[2]*X.class_expectation(left, right)) if len(o) == 3 else out
    for P, o in ((Probe(box.h, box.V, rho, 2), (theta, Y)), (ClosureProbe(box.h, box.V, rho, None, 4*n, consistent=True), (theta, Y)), (ClassProbe(box.h, box.V, rho), (theta, Y, Z))):
        exact = 1j*(value(X.apply(psi), chi, o) - value(psi, X.apply(chi), o))
        d = list(P.derivative(*o))
        a, b = hopping(box.h, o[0], o[1])
        d[0], d[1] = d[0] + a, d[1] + b
        if len(o) == 3:
            d[2] = d[2] + 1j*(np.einsum("ak,klxm->alxm", box.h, Z) - np.einsum("klxm,mb->klxb", Z, box.h))
        assert abs(value(psi, chi, d) - exact) < 1e-9*abs(exact)


def test_crossed_term_against_the_exact_expectation_value():
    """The term with one lam from each operator (A5) against <: z : X> in the Fock space for a weak interaction, where : z : is z without its replacement.

    Both are of second order in the interaction. For X = c^dag_h c_p with an occupied orbital h and an empty orbital p, the contractions of one c^dag and one c between z and X vanish in this order, and the exact value is much
    smaller than the term. The term is therefore canceled by the cumulant of four nucleons and is not the leading part of the omitted contribution.
    """
    N, M, rng = 3, 12, np.random.default_rng(5)
    box = OpenBox((3, 1, 1), 2.0, (0.12, -0.4))
    X = ExactNucleus(box, 1)
    psi = X.ground_state()[1]
    F, full = fock_state(box)
    rho, G = X.density(psi).real, X.expectation(psi, psi).two.real
    lam = pc.pair_cumulant(G, rho)
    U = np.linalg.eigh(rho)[1]
    x = np.outer(U[:, -1], U[:, 0])
    chi = sum(x[k, m]*(F.cd[4*k + s] @ (F.c[4*m + s] @ full)) for k in range(N) for m in range(N) for s in range(4))
    chi = chi - np.vdot(full, chi)*full

    def lowered(v, r):
        out = [v]
        for _ in range(r):
            out = [F.c[a] @ w for w in out for a in range(M)]
        return np.array(out)
    D = {r: (lowered(full, r).conj() @ lowered(chi, r).T).reshape((M,)*(2*r)) for r in (1, 2, 3)}
    Z = rng.normal(size=(N,)*6) + 1j*rng.normal(size=(N,)*6)
    z = [(Z, (0, 1, 2))]
    W, theta = pc.single(z, 3, rho), pc.pairs(z, 3, lam) - pc.double(z, 3, rho)
    exact = np.sum(spin_orbitals(Z, 3)*D[3]) - np.sum(spin_orbitals(W, 2)*D[2]) - np.sum(spin_orbitals(theta, 1)*D[1])
    crossed = pc.contract(z + [(x, (3,))], 4, pc.crossed_pairs(), lam=lam)
    assert abs(crossed) > 1e-4 and abs(exact) < 0.5*abs(crossed)


def test_higher_orders_of_the_corrected_correlator(nucleus):
    """The orders 2 and 3 against the exact correlator at early times, where the error of the truncated operator is small, for four nucleons on four sites."""
    from types import SimpleNamespace
    from rlm3d.probe_truncation import higher_order
    box, X, psi, rho, G = nucleus
    theta, right, _ = box.probe((0.0, 0.79, 0.3))
    chi = X.act(X.one_body(right), psi) - 4*np.sum(right*rho)*psi
    E = float(np.sum(psi*X.apply(psi)))
    e, w = X.response(chi)
    t = 0.002*np.arange(11)
    exact = np.exp(-1j*np.outer(t, e - E)) @ w
    case, s = SimpleNamespace(X=X, theta=theta), dict(psi=psi, chi=chi, energy=E)
    out = higher_order(case, s, Probe(box.h, box.V, rho, 2, G), "2:pairs+order3", 3, 0.002, t, {})
    assert set(out) == {"2:pairs+order2", "2:pairs+order3"}
    for C in (x[1] for x in out.values()):
        assert C[0] == pytest.approx(w.sum()) and np.abs(C[:4] - exact[:4]).max() < 1e-5*w.sum()


def difference(a, b):
    return max(np.abs(x - y).max()/max(np.abs(x).max(), 1e-300) for x, y in zip(a, b))


CLOSURES = [dict(consistent=True), dict(cumulant="sign"), dict(cumulant="inverse", normalized=True), dict(damping=0.7), dict(consistent=True, cumulant="sign", damping=0.7)]


@pytest.mark.parametrize("terms", CLOSURES)
def test_closure_with_the_kernels(nucleus, terms):
    """The derivative with the additional terms for both engines and for the direct form, which contains the hopping, and the evolution."""
    box, X, psi, rho, G = nucleus
    N, rng = box.N, np.random.default_rng(0)
    theta, Y = rng.normal(size=(N, N)) + 0j, symmetric(N, rng)
    P, Q, R = (ClosureProbe(box.h, box.V, rho, G, 4, **terms, **x) for x in (dict(engine="numpy"), dict(engine="numba"), dict(engine="numba", picture="direct")))
    a, out = P.derivative(theta, Y), np.full_like(Y, np.nan)
    b = Q.derivative(theta, Y, out)
    assert b[1] is out and difference(a, b) < 1e-12
    assert np.abs(a[1] - Probe(box.h, box.V, rho, 2, G).derivative(theta, Y)[1]).max() > 1e-3
    assert difference([x + y for x, y in zip(a, hopping(box.h, theta, Y))], R.derivative(theta, Y)) < 1e-12
    q = box.probe((0.0, 0.79, 0.3))[0]
    for x, y, z in zip(P.evolve(q, 0.0025, 8), Q.evolve(q, 0.0025, 8), R.evolve(q, 0.0025, 8)):
        assert all(np.abs(c - d).max() < 1e-12 for c, d in zip(x, y)) and all(np.abs(c - d).max() < 1e-4 for c, d in zip(x, z))


def test_class_with_the_kernels(nucleus):
    """The derivative and the evolution of the operators with two nucleons at fixed sites for both engines."""
    box, X, psi, rho, G = nucleus
    N, rng = box.N, np.random.default_rng(0)
    Z = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4)
    o = rng.normal(size=(N, N)) + 0j, symmetric(N, rng), Z + Z.transpose(0, 2, 1, 3)
    P, Q = (ClassProbe(box.h, box.V, rho, G, engine) for engine in ("numpy", "numba"))
    assert Q.kernels is not None and difference(P.derivative(*o), Q.derivative(*o)) < 1e-12
    for x, y in zip(P.evolve(box.probe((0.0, 0.79, 0.3))[0], 0.005, 6), Q.evolve(box.probe((0.0, 0.79, 0.3))[0], 0.005, 6)):
        assert all(np.abs(c - d).max() < 1e-12 for c, d in zip(x, y))


def test_damping_with_the_default_engine_on_27_sites():
    """For 27 sites the kernels are the default, and the additional terms are contained in the evolution."""
    box, rng = OpenBox((3, 3, 3), 2.0, (20.0, -15.654)), np.random.default_rng(1)
    r = rng.normal(size=(27, 27))
    rho, theta = r @ r.T/27**2, box.probe((0.0, 0.79, 0.3))[0]
    P, Q, free = ClosureProbe(box.h, box.V, rho, damping=5.0), ClosureProbe(box.h, box.V, rho, damping=5.0, engine="numpy"), Probe(box.h, box.V, rho)
    assert P.kernels is not None and Q.kernels is None
    x, y, z = ([(a.copy(), b.copy()) for a, b in q.evolve(theta, 0.005, 3, 3)][-1] for q in (P, Q, free))
    assert difference(x, y) < 1e-12 and np.abs(x[1] - z[1]).max() > 1e-3*np.abs(z[1]).max()


def test_growth_rate_with_the_kernels(nucleus):
    """The generator and the growth rate for both engines and for the direct form, and for the rank 1 with the arguments of the direct form."""
    box, X, psi, rho, G = nucleus
    probes = [Probe(box.h, box.V, rho, 2, G, **x) for x in (dict(engine="numpy"), dict(engine="numba"), dict(engine="numba", picture="direct"))]
    M = [generator_matrix(P) for P in probes]
    assert all(np.abs(m - M[0]).max() < 1e-11*np.abs(M[0]).max() for m in M[1:])
    rates = [growth_rate(P, tau=0.05, power=1.0, dt=0.0025)[0] for P in probes]
    assert rates[0] > 1 and rates[1] == pytest.approx(rates[0], rel=1e-9) and rates[2] == pytest.approx(rates[0], rel=1e-3)
    single = Probe(box.h, box.V, rho, 2, G, dtype=np.complex64)
    assert growth_rate(single, tau=0.05, power=1.0, dt=0.0025)[0] == pytest.approx(rates[0], rel=1e-3)
    theta = box.probe((0.0, 0.79, 0.3))[0]
    a, b = ([y[0] for y in Probe(box.h, box.V, rho, 1, **x).evolve(theta, 0.005, 10)] for x in (dict(), dict(picture="direct")))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("name", ["2:pairs", "2:pairs+divided", "2:pairs+divided+corrected", "2:pairs+order2", "2:field+damped", "2:pairs+class", "3:pairs"])
def test_techniques_for_both_engines(nucleus, name):
    """The correlators and the estimates of the function technique do not depend on the engine."""
    from types import SimpleNamespace
    from rlm3d.probe_truncation import technique
    box, X, psi, rho, G = nucleus
    theta, right, J = box.probe((0.0, 0.79, 0.3))
    chi = X.act(X.one_body(right), psi) - 4*np.sum(right*rho)*psi
    found = []
    for engine in ("numpy", "numba"):
        case = SimpleNamespace(X=X, box=box, A=4, theta=theta, right=right, J=J)
        s = dict(psi=psi, rho=rho, G=G, values=[X.expectation(psi, chi), X.expectation(psi, X.act(X.one_body(J), psi))], chi=chi, mean=4*np.sum(right*rho), energy=float(np.sum(psi*X.apply(psi))))
        found.append(technique(case, s, name, 0.005, 0.05, growth=False, options=dict(engine=engine)))
    a, b = found
    assert a.keys() == b.keys() and a
    for k in a:
        assert np.abs(a[k][1] - b[k][1]).max() < 1e-9*abs(a[k][1][0]) and np.abs(a[k][2] - b[k][2]).max() < 1e-9*abs(a[k][1][0])
