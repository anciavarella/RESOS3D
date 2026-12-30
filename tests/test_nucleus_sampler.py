"""Sampled positions of several nucleons for the projection of the probe (rlm3d/nucleus_sampler.py), against sums over all positions."""
import numpy as np
import pytest

from rlm3d.alpha_cubic import Alpha, jastrow_state
from rlm3d.cubic import CubicParams
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.nucleus_sampler import (MomentumOperators, NucleusState, PositionOperators, SampledProbe, _cofactors, _energy, _guide, _tables, _vectors, _walk, centered, combine, pair_kinds, sample_matrices, shell, translations)
from rlm3d.probe_projection import OperatorVectors, ProjectedProbe, SymmetricSpace, generators, operators
from rlm3d.projected_alpha import MomentumVectors

Q, G = (0, 0.79, 0.79), (20.0, -15.654)


def periodic(box, L):
    """The box with periodic boundary conditions in place of the walls."""
    d = np.abs(box.x[:, None] - box.x[None])
    t = -box.h[0, np.flatnonzero(box.h[0] < 0)[0]]
    box.h = 6*t*np.eye(box.N)
    for x in range(box.N):
        for k in range(3):
            for s in (1, -1):
                y = box.x[x].copy()
                y[k] = (y[k] + s) % L
                box.h[x, y @ np.array([L*L, L, 1])] -= t
    d = np.minimum(d, L - d).sum(axis=-1)
    box.V = G[0]*(d == 0) + G[1]*(d == 1)
    return box


def build(n, seed=0, R=3, shape=(2, 2, 2), wrap=False):
    """The nucleus in a small box, and a sampled and a stored state with random orbitals and pair functions. The orbitals of one determinant contain a linear dependence at some configurations, so that single determinants vanish."""
    rng = np.random.default_rng(seed)
    box = OpenBox(shape, 2.0, G)
    if wrap:
        box = periodic(box, 2)
    X = ExactNucleus(box, n)
    phi = translations(np.linalg.qr(rng.normal(size=(8, n)))[0], 2) if wrap else np.array([np.linalg.qr(rng.normal(size=(box.N, n)))[0] for _ in range(R)])
    if not wrap:
        phi[0, 0] = 0                                                   # the first determinant vanishes if a nucleon is at the site 0
    state = NucleusState(box.h, box.V, phi, None if wrap else rng.normal(size=R), pair_kinds(box.x, 2 if wrap else None)[0])
    state.values[:] = rng.normal(size=len(state.values))*0.3
    state.alpha = 0.02
    u = np.array([[np.linalg.det(p[list(s)]) for s in X.sets] for p in phi])
    psi = np.einsum("r,ra,rb,rc,rd->abcd", state.c, u, u, u, u)*np.exp(X._pairs(state.logF))
    return X, state, psi


def sites(X, index):
    return np.array([x for i in index for x in X.sets[i]])


def test_cofactors():
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 4, 5, 6):
        for singular in (False, True):
            M, C = rng.normal(size=(n, n)), np.zeros((n, n))
            if singular and n > 1:
                M[-1] = M[0]
            assert np.isclose(_cofactors(M, C), np.linalg.det(M), atol=1e-12)
            for i in range(n):
                v = rng.normal(size=n)
                N = M.copy()
                N[i] = v
                assert np.isclose(v @ C[:, i], np.linalg.det(N), atol=1e-12)


@pytest.mark.parametrize("n, name", [(1, "P2"), (2, "P2n"), (2, "P2"), (3, "P2n"), (4, "P1")])
def test_vectors_of_single_configurations(n, name):
    """Psi, H Psi, b_j, and H b_j agree with those of the stored state for configurations with and without a node."""
    X, state, psi = build(n)
    space, ops = SymmetricSpace(X), PositionOperators(name, np.abs(X.box.x[:, None] - X.box.x[None]).sum(axis=-1) <= 1)
    assert ops.ops == operators(name, X.box.x)
    V = OperatorVectors(space, psi, ops.ops, energy=0.0)
    norm = np.linalg.norm(space.reduce(psi))
    J = np.exp(X._pairs(state.logF)).ravel()[space.keep]
    J = np.broadcast_to(J, space.dim)
    rng = np.random.default_rng(3)
    rows = np.concatenate([rng.choice(space.dim, 12), np.argsort(np.abs(space.reduce(psi)))[:4]])
    H = space.H[rows]
    coupled = np.unique(H.indices)
    want, image = V.block(rows)*norm, H[:, coupled] @ V.block(coupled)*norm
    b = np.zeros((1 + len(ops.near), 8, 8))
    hb = b.copy()
    for a, R in enumerate(rows):
        x = sites(X, space.index[:, R])
        root = np.sqrt(_guide(*(_tables(x, *state._arguments()[:-1])[i] for i in (0, 4, 5)), state.alpha)[0])
        scale = root*J[R]*space.root[R]
        p, h = _vectors(x, *state._arguments(), state.amp, state.diagonal, state.V, ops.near, state.alpha, b, hb)
        got, moved = np.zeros(len(ops.ops)), np.zeros(len(ops.ops))
        use = ops.column >= 0
        got[ops.column[use]], moved[ops.column[use]] = b[use], hb[use]
        size = np.abs(image).max()
        assert np.allclose(got*scale, want[a], atol=1e-11*size)
        assert np.allclose(moved*scale, image[a], atol=1e-11*size)
        assert np.isclose(p*scale, V.psi[R]*norm, atol=1e-11*size) and np.isclose(h*scale, (H[a] @ V.psi)[0]*norm, atol=1e-11*size)
        # the shorter kernel for the energy
        p2, h2, c, hc, _ = _energy(x, *state._arguments(), state.amp, state.diagonal, state.V, state.kinds, len(state.values), state.parts, state.alpha)
        assert np.isclose(p, p2, atol=1e-13) and np.isclose(h, h2, atol=1e-10)
        for k in range(len(state.values)):
            count = np.broadcast_to(X._pairs(1.0*(state.kinds == k)), psi.shape).ravel()[space.keep]*V.psi
            assert np.isclose(c[k]*scale, count[R]*norm, atol=1e-11*size) and np.isclose(hc[k]*scale, (H[a] @ count)[0]*norm, atol=1e-11*size)


def test_distribution_of_the_positions():
    """The frequencies of the configurations agree with G, including those at which Psi vanishes."""
    X, state, psi = build(1, seed=2, R=1)                                # one determinant with a node at the site 0
    weights = {}
    for index in np.ndindex(psi.shape):
        x = sites(X, index)
        t = _tables(x, *state._arguments()[:-1])
        weights[tuple(x)] = _guide(t[0], t[4], t[5], state.alpha)[0]*np.exp(2*sum(state.logF[x[i], x[j]] for i in range(4) for j in range(i)))
    P = np.array([weights[tuple(sites(X, i))] for i in np.ndindex(psi.shape)])
    P /= P.sum()
    rng, x, count = np.random.default_rng(5), np.array([0, 1, 2, 3]), np.zeros(len(P))
    n = 60000
    for _ in range(n):
        _walk(rng, x, 12, *state._arguments(), state.alpha)
        count[x @ np.array([512, 64, 8, 1])] += 1
    big = P*n > 10
    chi = np.sum((count[big] - P[big]*n)**2/(P[big]*n))/big.sum()
    assert 0.8 < chi < 1.25
    assert (P[np.abs(psi.ravel()) < 1e-14]).sum() > 0.01


def test_matrices_agree_with_the_sum_over_all_positions():
    """S and K for eight nucleons with nodes, in units of the statistical error, and the error decreases with the number of samples."""
    X, state, psi = build(2)
    near = np.abs(X.box.x[:, None] - X.box.x[None]).sum(axis=-1) <= 1
    ops, V = PositionOperators("P2n", near), OperatorVectors(SymmetricSpace(X), psi, operators("P2n", X.box.x))
    S, K = generators(V.matrices())
    chains = state.chains(1, 4)
    state.balance(chains)
    parts, rate = sample_matrices(state, ops, chains, 12000, 16)
    assert 0.05 < rate < 0.9
    s, k, E = centered(combine(parts))
    single = [centered(p) for p in parts]
    for got, want, each in ((s, S, [x[0] for x in single]), (k, K["hamiltonian"], [x[1] for x in single])):
        error = np.std(each, axis=0, ddof=1)/np.sqrt(len(each))
        use = error > 1e-3*error.max()
        z = (got - want)[use]/error[use]
        assert 0.7 < np.sqrt(np.mean(z**2)) < 1.5
        assert np.linalg.norm(got - want) < 1.5*np.linalg.norm(error) < 0.1*np.linalg.norm(want)
    assert abs(E - V.energy) < 5*np.std([x[2] for x in single], ddof=1)/np.sqrt(len(single))
    # with the exact matrices the evolution is that of ProjectedProbe
    theta = ops.theta(X.box.probe(Q)[1])
    a, b = SampledProbe(S, K["hamiltonian"], [S, S]), ProjectedProbe(S, K["hamiltonian"])
    t = np.arange(5)*0.1
    C = [np.exp(-1j*np.outer(t, e)) @ w for e, w in (a.response(theta), b.response(theta))]
    assert np.allclose(*C, rtol=1e-6)


def test_momentum_operators_and_translations():
    """In a periodic box the vectors of definite momentum are the sums of those for the sites, the state has total momentum zero, and the symmetry average is the identity for a symmetric state."""
    X, state, psi = build(2, wrap=True)
    q = (0, 1, 1)
    ops, V = MomentumOperators("P2", 2, q), OperatorVectors(SymmetricSpace(X), psi, operators("P2", X.box.x))
    B = np.concatenate([V.block(r) for r in V.rows()])
    U = np.zeros((len(V.ops), len(ops.ops)), complex)
    place = {o: i for i, o in enumerate(V.ops)}
    for i, o in enumerate(ops.ops):
        for k in range(8):
            new = int(ops.site(ops.c[k] + ops.c[o[0]]))
            U[place[(k, new, *(int(ops.site(ops.c[new] + ops.c[e])) for e in o[1:]))], i] += ops.phase[k]
    B = B @ U
    assert np.abs(V.psi @ B).max() < 1e-12*np.linalg.norm(B, axis=0).max()
    S, K = B.conj().T @ B, B.conj().T @ (V.space.H @ B - V.energy*B)
    chains = state.chains(2, 4)
    state.balance(chains)
    parts, _ = sample_matrices(state, ops, chains, 2000, 16)
    for i, want in enumerate((S, K)):
        got = centered(combine(parts), True)[i]
        error = np.std([centered(p, True)[i] for p in parts], axis=0, ddof=1)/np.sqrt(len(parts))
        use = error > 1e-3*error.max()
        assert 0.7 < np.sqrt(np.mean(np.abs((got - want)[use]/error[use])**2)) < 1.5


def test_helium_with_the_product_state():
    """The model of helium-4 with L = 3 and the state of jastrow_state, for which the determinant is one uniform orbital, against MomentumVectors."""
    p = CubicParams(2.0, 3, 0.0, 0.0)
    X = Alpha(p, (19.676, -26.445))
    E, f, _, _ = jastrow_state(X)
    q = (0, 1, 1)
    V = MomentumVectors(X, f, q, "P2n")
    m = V.matrices(commutator=False)
    kinds, _ = pair_kinds(np.array(p.coordinates()), 3)
    from rlm3d.probe_cubic import one_body
    state = NucleusState(one_body(p), X.V, np.full((27, 1), 27**-0.5), kinds=kinds)
    state.values[:] = [np.log(X.pair_function[kinds == k][0]) for k in range(kinds.max() + 1)]
    ops = MomentumOperators("P2n", 3, q)
    assert ops.ops == V.ops
    for M in (m["S"], m["hamiltonian"]):
        assert np.allclose(ops.symmetrize(M), M, atol=1e-9*np.abs(M).max())
    chains = state.chains(3, 4)
    state.balance(chains)
    parts, _ = sample_matrices(state, ops, chains, 8000, 16)
    S, K, energy = centered(combine(parts), True)
    single = [centered(p, True) for p in parts]
    assert abs(energy - E) < 5*np.std([x[2] for x in single], ddof=1)/np.sqrt(len(single))
    for i, (got, want) in enumerate(((S, m["S"]), (K, m["hamiltonian"]))):
        error = np.std([ops.symmetrize(x[i]) for x in single], axis=0, ddof=1)/np.sqrt(len(single))
        assert np.linalg.norm(ops.symmetrize(got) - want) < 1.5*np.linalg.norm(error) < 0.05*np.linalg.norm(want)
    # the average over the symmetries decreases the error
    assert np.linalg.norm(ops.symmetrize(S) - m["S"]) < np.linalg.norm(S - m["S"])


def test_shell_that_is_not_filled():
    """For eight nucleons the sum of the determinants of the p shell is invariant under the symmetries of the cube, and the energy, the overlap with the exact state, and the parts of the groups agree with those of the stored state."""
    X = ExactNucleus(OpenBox((2, 2, 2), 2.0, G), 2)
    phi, groups = shell(np.column_stack([np.ones(8), 1 - 2*X.box.x])/np.sqrt(8), 2)
    state = NucleusState(X.box.h, X.box.V, phi, kinds=pair_kinds(X.box.x)[0], groups=groups)
    u = np.array([[np.linalg.det(p[list(s)]) for s in X.sets] for p in phi])

    def stored(c):
        psi = np.einsum("r,ra,rb,rc,rd->abcd", c, u, u, u, u, optimize=True)*np.exp(X._pairs(state.logF))
        return psi
    chains = state.chains(5, 4)
    state.optimize(chains, 8, 2000, 16)
    psi = stored(state.c)
    norm = np.linalg.norm(psi)
    E, exact = X.ground_state()
    energy = np.sum(psi*X.apply(psi))/norm**2
    assert E < energy < E + 1.5 and abs(np.sum(psi*exact))/norm > 0.98
    value, error = state.energy(chains, 4000, 16)
    assert abs(value - energy) < 5*error
    x = chains[0][1]
    p, _, c, hc, _ = _energy(x, *state._arguments(), state.amp, state.diagonal, state.V, state.kinds, 4, state.parts, state.alpha)
    place = tuple(X.index[tuple(sorted(x[2*s:2*s + 2]))] for s in range(4))
    for g in range(2):
        part = stored(state.parts[g])
        assert np.isclose(c[4 + g]/p, part[place]/psi[place]) and np.isclose(hc[4 + g]/p, X.apply(part)[place]/psi[place])


def test_optimized_pair_functions():
    """The linear method gives the energy of the minimization with all positions (correlated_state) for eight nucleons."""
    X = ExactNucleus(OpenBox((2, 2, 2), 2.0, G), 2)
    phi = np.linalg.eigh(X.box.h)[1][:, :2]
    E, _, _, _ = X.correlated_state(phi)
    state = NucleusState(X.box.h, X.box.V, phi, kinds=pair_kinds(X.box.x)[0])
    chains = state.chains(4, 4)
    state.optimize(chains, 6, 1500, 16)
    psi = np.einsum("a,b,c,d->abcd", *(np.array([np.linalg.det(phi[list(s)]) for s in X.sets]),)*4)*np.exp(X._pairs(state.logF))
    got = np.sum(psi*X.apply(psi))/np.sum(psi**2)
    assert E - 1e-6 < got < E + 0.2
    value, error = state.energy(chains, 3000, 16)
    assert abs(value - got) < 5*error
