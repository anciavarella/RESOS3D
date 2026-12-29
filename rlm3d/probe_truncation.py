"""Proposed changes of the truncation of the probe (TRUNCATION_PLAN.md), for the comparison with the exact response in small boxes.

Every technique changes Probe of probe_cubic.py or the way in which the correlator is obtained from the evolved operator, and the defaults of Probe are not changed. The name of a technique is FORM or FORM+OPTION+..., with the
forms 1:field, 2:field, and 2:pairs of scripts/measure_nucleon_number.py. The options are the following.

corrected    C(0) - i int_0^t <Theta(s) J> ds in place of C(t) (A8). It is returned with every run, since it requires no further evolution.
divided      C(t) = <Psi| Theta(t/2) Theta(-t/2)^dag |Psi> with both operators truncated (A1), from the vectors Theta(s)^dag |Psi> of the exact state. With the option corrected in addition, the correlator
             C(0) - i int_0^t <a(s/2)| H - E |a(-s/2)> ds is returned (combination of A1 and A8).
others       the terms of ClosureProbe and the options of the function technique

The evolution uses the kernels of probe_kernels.py by the rule of Probe (27 or more sites for engine="auto"), and the arguments engine, picture, scheme, and dtype of Probe can be given for the rank 2. The states of an evolution with
the kernels are overwritten in the next step, so that they are used before the generator is continued.

The terms that are added to the derivative use the general contractions of probe_contraction.py, whose cost limits them to boxes with at most 12 sites.
"""
import time

import numpy as np

from . import probe_contraction as pc
from .probe_cubic import COMPONENTS, Probe, error_estimate, generator_matrix, growth_rate, hopping
from .probe_kernels import combine
from .probe_rank3 import TripleProbe


def adjoint(theta, Y):
    """The coefficients of Theta^dag."""
    return theta.conj().T, None if Y is None else Y.transpose(2, 3, 0, 1).conj()


class Vectors:
    """The vectors Theta^dag |Psi> without their component along |Psi>, stored by their elements with sorted indices (symmetric_part in exact_box.py)."""

    def __init__(self, X, psi):
        self.X, self.psi = X, psi
        self.keep, self.weight = X.symmetric_part()

    def __call__(self, theta, Y):
        if self.X.D**4 > 5e7:
            # a state with more elements than can be stored several times
            if not hasattr(self, "short"):
                self.short = self.psi.ravel()[self.keep]
            v = self.X.apply_operator_reduced(*adjoint(theta, Y), self.psi)
            return v - np.sum(self.weight*self.short*v)*self.short
        v = self.X.apply_operator(*adjoint(theta, Y), self.psi)
        v = v - np.vdot(self.psi, v)*self.psi
        return v.ravel()[self.keep]

    def overlaps(self, left, right):
        """<left_i|right_j> for two arrays of vectors."""
        return np.array([(x.conj()*self.weight) @ right.T for x in left])


def divided(case, s, P, dt, t_max, energy=False, every=1):
    """The correlator <a(s_1)|a(-s_2)> with a(s) = Theta(s)^dag |Psi> for s_1 + s_2 = t and |s_1 - s_2| <= dt, and the largest difference from it for all divisions of t as the estimate of the error.

    Theta(-s) is obtained from an evolution with the step -dt, so that no symmetry is used. The overlap of two operators of rank 2 contains the density of four nucleons, which is included here through the exact state.
    With energy, <a(s_1)| H - E |a(-s_2)> for the energy E of the state is returned in addition. For the exact evolution of an eigenstate it is i dC/dt, so that it has the role of <Theta(t) J> for the corrected
    correlator. It contains the density of five nucleons. With every, the vectors are formed only at every given number of steps, and the correlator is returned at the times that are multiples of every dt.
    """
    vector, steps, X = Vectors(case.X, s["psi"]), round(t_max/dt/2)//every, case.X
    large = X.D**4 > 5e7
    if large:
        X.potential = None              # not required for the vectors, and of the size of the state
    plus, minus = np.zeros((2, steps + 1, len(vector.keep)), np.complex64 if large else complex)
    for sign, out in ((1, plus), (-1, minus)):
        for i, x in enumerate(P.evolve(case.theta, sign*dt, steps*every, every)):
            out[i] = vector(*x)
    C, estimate = from_overlaps(vector.overlaps(plus, minus))
    if large:
        X.potential = X._pairs(X.box.V)
    t = dt*every*np.arange(2*steps + 1)
    if not energy:
        return t, C, estimate
    for i in range(steps + 1):
        v = X.expand(minus[i])
        minus[i] = (X.apply(v.real) + 1j*X.apply(v.imag)).ravel()[vector.keep] - s["energy"]*minus[i]
    return t, C, estimate, from_overlaps(vector.overlaps(plus, minus))[0]


def from_overlaps(O):
    """The correlator at the times m dt from the overlaps O[i, j] of the vectors at i dt and -j dt with i + j = m and i - j = 0 or 1, and the largest difference from it for all i + j = m."""
    steps = len(O) - 1
    m = np.arange(2*steps + 1)
    C = O[(m + 1)//2, m//2]
    rows = [np.arange(max(0, k - steps), min(k, steps) + 1) for k in m]
    return C, np.array([np.abs(O[i, k - i] - C[k]).max() for k, i in zip(m, rows)])


def apply_distinct(theta, Y, psi):
    """The operator of apply_operator in exact_box.py on a state psi[x_1, x_2, x_3, x_4] of four nucleons of different components that is symmetric in the positions."""
    N = len(theta)
    one = (theta @ psi.reshape(N, -1)).reshape(psi.shape)
    out = sum(np.moveaxis(one, 0, i) for i in range(4))
    if Y is not None:
        two = (Y.reshape(N*N, N*N) @ psi.reshape(N*N, N*N)).reshape(psi.shape)
        out = out + sum(np.moveaxis(two, (0, 1), (i, j)) for i in range(4) for j in range(i + 1, 4))
    return out


def momentum_part(p, v, q):
    """f[r_2, r_3, r_4] of the part exp(i k x_1) f(x_2 - x_1, x_3 - x_1, x_4 - x_1) of v with the total momentum k = 2 pi q/L on the periodic lattice of p.

    The overlap of two such parts is N sum conj(f) f' for N sites.
    """
    L, N, c = p.L, p.n_sites, np.array(p.coordinates())
    phase = np.exp(-2j*np.pi*(c @ np.array(q))/L)
    f = np.zeros((N,)*3, complex)
    for x, site in enumerate(c):
        r = ((c + site) % L) @ np.array([L*L, L, 1])                 # the site x + r for every r
        f += phase[x]*v[x][np.ix_(r, r, r)]
    return f/N


def replaced_spectator(Y, rho, lam=None):
    """The replacement (theta, Y) of the operator of rank 3 sum_p c^dag_p y c_p for y = (1/2) sum Y c^dag c^dag c c, by the rule C z - C^2 z/2 + Lambda z, or without Lambda if lam is None."""
    z = [(Y/2, (0, 1)), (np.eye(len(rho)), (2,))]
    theta = -pc.double(z, 3, rho)
    if lam is not None:
        theta = theta + pc.pairs(z, 3, lam)
    return theta, pc.symmetric(pc.single(z, 3, rho))


def consistency(X, psi, A, Y, rho, lam=None):
    """The violation of sum_p c^dag_p y c_p = (A - 2) y by the replacement of the left side.

    Both sides are applied to the state at their left, and the component along the state is removed, since a constant does not contribute to the connected correlator. The result is the norm of the difference divided
    by that of the right side.
    """
    vector = Vectors(X, psi)
    theta, new = replaced_spectator(Y, rho, lam)
    exact = vector(np.zeros_like(theta), (A - 2)*Y)
    return float(np.linalg.norm(np.sqrt(vector.weight)*(vector(theta, new) - exact))/np.linalg.norm(np.sqrt(vector.weight)*exact))


def growing_modes(P, theta, values, t, threshold=0.01):
    """The eigenvalues of the truncated generator for 8 sites and the correlators without the modes that increase.

    values are the Expectation for the correlators. The vector of theta at the time zero is expanded in the eigenvectors, so that each correlator is sum_j b_j exp(lambda_j t). Returns the eigenvalues, the correlators (time,
    value) with all modes, those without the modes with a growth rate above the threshold in MeV, and for the first correlator |sum b_j| and sum |b_j| of these modes divided by |C(0)|. The second number exceeds the first if
    the contributions of the modes cancel at the time zero, which is possible since the eigenvectors are not orthogonal.
    """
    N = P.N
    values_, vectors = np.linalg.eig(generator_matrix(P))
    start = np.zeros(len(values_), complex)
    start[:N*N] = theta.ravel()
    a = np.linalg.solve(vectors, start)
    read = np.array([np.concatenate([x.one.ravel(), x.two.ravel()/2]) for x in values])
    b = (read[:, :len(values_)] @ vectors)*a
    phase = np.exp(np.outer(t, values_))
    stable = values_.real <= threshold
    return values_, phase @ b.T, phase[:, stable] @ b[:, stable].T, (float(abs(b[0, ~stable].sum())/abs(b[0].sum())), float(np.abs(b[0, ~stable]).sum()/abs(b[0].sum())))


class ClosureProbe(Probe):
    """The rank 2 of Probe with terms added to the derivative. The arguments select the terms, and without them the derivative is that of Probe.

    consistent   A3. The operator T y = sum_p c^dag_p y c_p of rank 3 is equal to (A - 2) y for A nucleons, which the rule of contractions R does not reproduce. The removed term z of rank 3 is therefore divided into
                 T y' and a remainder without a partial trace, with y' = (S T)^-1 S z, where S is the sum over the sites of one nucleon of z (the contraction with the unit matrix). The replacement is
                 (A - 2) y' + R(z - T y'), which is the correction of Lackner et al. for the reconstructed density of three nucleons, written for the operator. It gives (A - 2) y for z = T y.
    cumulant     A2. The cumulant of three nucleons is approximated by minus the product of two lam that are joined by the matrix sigma of the natural orbitals of rho, with the antisymmetrization of crossed_pairs.
                 For "sign", sigma is the sign of 2 n - 1 for the occupation n (Nakatsuji and Yasuda), and for "inverse" it is 1/(2 n - 1). The change of the cumulant under a change of lam gives the operator N of rank 2,
                 and N - C N is added to the derivative, since N acts on the correlated part of the density of two nucleons. The change of sigma is neglected.
    normalized   the term of cumulant is divided by 1 + sum |lam|^2/4, with the sum over the spin orbitals of two particles and two holes (Tohyama and Schuck)
    damping      A6. The part of Y that remains after its contraction with rho is subtracted, Y - C Y, is damped with this rate in MeV.
    """

    def __init__(self, h, V, rho, pairs=None, A=None, consistent=False, cumulant=None, normalized=False, damping=0.0, **options):
        super().__init__(h, V, rho, 2, pairs, **options)
        self.A, self.consistent, self.cumulant, self.damping = A, consistent, cumulant, damping
        self.lam = None if pairs is None else pc.pair_cumulant(pairs, rho)
        if consistent:
            N = self.N
            self.unit = Probe(h, V, np.eye(N), 2, engine=self.engine)
            # S T y = (4 N - 4) y + t x 1 + 1 x t for the contraction t of y with the unit matrix, so that t follows from a linear equation for matrices
            M = np.zeros((N*N, N*N), complex)
            for i in range(N*N):
                t = np.zeros(N*N)
                t[i] = 1
                M[:, i] = (COMPONENTS*N - 4)*t + self.unit.one_from_two(self._spread(t.reshape(N, N))).ravel()
            self.solve = np.linalg.inv(M)
        if cumulant is not None:
            n, U = np.linalg.eigh(rho)
            self.sigma = (U*(np.sign(2*n - 1) if cumulant == "sign" else 1/(2*n - 1))) @ U.conj().T
            self.norm = 1.0
            if normalized:
                p, o = U[:, n < 0.5], U[:, n >= 0.5]
                a = np.einsum("klmn,ka,lb,mc,nd->abcd", self.lam, p.conj(), p.conj(), o, o, optimize=True)
                self.norm = 1 + float(2*COMPONENTS**2*np.sum(np.abs(a)**2) - 2*COMPONENTS*np.sum(a*a.transpose(0, 1, 3, 2).conj()).real)/4

    def _spread(self, t):
        """t x 1 + 1 x t as the coefficient of an operator of rank 2."""
        d = np.einsum("ab,cd->acbd", t, np.eye(self.N))
        return d + d.transpose(1, 0, 3, 2)

    def trace_part(self, S):
        """y' with S T y' = S, for the coefficient S of the partial trace of an operator of rank 3."""
        N = self.N
        t = (self.solve @ self.unit.one_from_two(S).ravel()).reshape(N, N)
        return (S - self._spread(t))/(COMPONENTS*N - 4)

    def derivative(self, theta, Y, out=None):
        """The derivative of Probe with the additional terms, which do not contain the hopping. With the engine numba that of Y is written into out if this array is given."""
        dtheta, dY = super().derivative(theta, Y, out)
        if self.consistent:
            trace = self.trace_part(self.unit.field_two(Y))
            a, b = replaced_spectator(trace, self.rho, self.lam)
            dtheta = dtheta - a
            dY += (self.A - 2)*trace - b
        if self.cumulant is not None:
            z = [pc.third_rank(self.V, Y), (self.sigma, (3,))]
            new = -pc.pairs(z, 4, self.lam, select=lambda ups, lows: (3 in ups) != (3 in lows))/self.norm
            dtheta = dtheta - pc.single([(new, (0, 1))], 2, self.rho)
            dY += pc.symmetric(new)
        if self.damping:
            dtheta = dtheta + self.damping*self.one_from_two(Y)
            if self.kernels is None:
                dY -= self.damping*Y
            else:
                combine(dY, dY, -self.damping, Y)
        return dtheta, dY

    def crossed(self, Y, X):
        """A5. The part of <: z : X> with one lam from each block for the removed term z of rank 3 of i [V, Y] and the one-body operator X at its right, which is a contribution to dC/dt that the truncated evolution omits."""
        return pc.contract([pc.third_rank(self.V, Y), (X, (3,))], 4, pc.crossed_pairs(), lam=self.lam)


class ClassProbe(Probe):
    """A4. The rank 2 of Probe and the operators sum Z[k, l, x, k'] c^dag_k c^dag_l c^dag_x c_x c_l c_k' of rank 3 with two nucleons at fixed sites, where Z is symmetric in l and x.

    The terms of i [V, Y] in which one nucleon of Y does not move are in this class and are evolved instead of being replaced. The interaction of the three nucleons and the hopping of the first one keep an operator in the
    class. The hopping of a nucleon at a fixed site gives terms of rank 3 outside the class, which are replaced by the rule C z - C^2 z/2 + Lambda z. The terms of rank 4 of i [V, Z] are replaced by
    C z - C^2 z/2 + Lambda z + C^3 z/6 - C Lambda z, where the term with the cumulant of three nucleons is omitted. The part of C z in the class is kept, and the rule for the rank 3 is applied to the remainder.
    Without rho all replaced terms are deleted. The engine is that of the terms of Probe, and the direct form and single precision are not available.
    """

    def __init__(self, h, V, rho=None, pairs=None, engine="auto"):
        super().__init__(h, V, rho, 2, pairs, engine)
        self.lam = None if pairs is None else pc.pair_cumulant(pairs, rho)
        self.three = V[:, :, None, None] + V[:, None, :, None] - V.T[None, :, None, :] - V.T[None, None, :, :]             # [k, l, x, k']
        self.far = V[:, None, None, :, None] - V.T[None, None, None, :, :]                                                   # [k, l, x, y, k']
        self.shapes = [(self.N,)*2, (self.N,)*4, (self.N,)*4]

    def reduce(self, factor):
        """The replacement (theta, Y) of an operator of rank 3."""
        theta = -pc.double([factor], 3, self.rho)
        if self.lam is not None:
            theta = theta + pc.pairs([factor], 3, self.lam)
        return theta, pc.symmetric(pc.single([factor], 3, self.rho))

    def split(self, T):
        """The part Z in the class of the dense tensor T of an operator of rank 3, and T without this part."""
        N, T = self.N, T.copy()
        s = np.arange(N)
        a, b = s[:, None], s[None, :]
        Z = np.einsum("abcdbc->abcd", T).copy()
        T[:, a, b, :, a, b] = 0
        Z += np.einsum("abcadc->bacd", T)
        T[a, :, b, a, :, b] = 0
        Z += np.einsum("abcabf->cabf", T)
        T[a, b, :, a, b, :] = 0
        return (Z + Z.transpose(0, 2, 1, 3))/2, T

    def derivative(self, theta, Y, Z):
        N = self.N
        dtheta, dY = super().derivative(theta, Y)
        diagonal = np.einsum("klml->klm", Y)
        source = 1j*(self.V[:, None, :, None] - self.V.T[None, None, :, :])*diagonal[:, :, None, :]                           # [k, l, x, k']
        dZ = 1j*self.three*Z + (source + source.transpose(0, 2, 1, 3))/2
        if self.rho is None:
            return dtheta, dY, dZ
        # the terms in the class were replaced by the rule in Probe
        a, b = self.reduce((source, (0, 1, 2), (1, 2)))
        dtheta, dY = dtheta - a, dY - b
        # hopping of the two nucleons at fixed sites, [k, u, x, k', l] for the second nucleon
        hop = 2j*self.h[None, :, None, None, :]*(Z.transpose(0, 2, 3, 1)[:, None, :, :, :] - Z[:, :, :, :, None])
        a, b = self.reduce((hop, (0, 1, 2), (2,)))
        dtheta, dY = dtheta + a, dY + b
        # terms of rank 4
        z = [(1j*self.far*Z[:, :, :, None, :], (0, 1, 2, 3), (1, 2, 3))]
        kept, rest = self.split(pc.single(z, 4, self.rho))
        a, b = self.reduce((rest, (0, 1, 2)))
        dtheta, dY, dZ = dtheta + a + pc.contract(z, 4, pc.triples(4), self.rho), dY + b - pc.symmetric(pc.double(z, 4, self.rho)), dZ + kept
        if self.lam is not None:
            dtheta, dY = dtheta - pc.contract(z, 4, pc.mixed(4), self.rho, self.lam), dY + pc.symmetric(pc.pairs(z, 4, self.lam))
        return dtheta, dY, dZ

    def free(self, theta, Y, Z, u):
        theta, Y = super().free(theta, Y, u)
        return theta, Y, np.einsum("ak,klxm,mb->alxb", u.conj().T, Z, u, optimize=True)

    def evolve(self, theta, dt, n_steps, every=1):
        e, w = self.levels
        u = (w*np.exp(-1j*e*dt/2)) @ w.conj().T
        x = (theta.astype(complex), np.zeros((self.N,)*4, complex), np.zeros((self.N,)*4, complex))
        for i in range(n_steps + 1):
            if i % every == 0:
                yield x
            if i == n_steps:
                return
            x = self.step(x, dt, u)


def box_symmetries(x):
    """The permutations of the sites with the coordinates x that are reflections of the box and exchanges of axes with equal lengths."""
    from itertools import permutations, product
    size = x.max(axis=0) + 1
    index = {tuple(c): i for i, c in enumerate(x)}
    out = []
    for axes in permutations(range(3)):
        if any(size[a] != size[b] for a, b in zip(axes, range(3))):
            continue
        for flips in product((False, True), repeat=3):
            y = x[:, axes]
            y = np.where(flips, size - 1 - y, y)
            out.append(np.array([index[tuple(c)] for c in y]))
    return out


def _orbits(N, symmetries, n):
    """The number of the orbit of every set of n indices (2 or 4) under the symmetries, the exchange of the two nucleons, and the exchange of the c^dag with the c, and the same number for the exchange with a sign."""
    grid = np.indices((N,)*n).reshape(n, -1)
    flat = lambda g: np.ravel_multi_index(tuple(g), (N,)*n)
    swap = [grid] + ([grid[[1, 0, 3, 2]]] if n == 4 else [])
    images = [flat(p[g]) for p in symmetries for g in swap]
    plain = np.min(images, axis=0)                                           # without the exchange of c^dag and c
    turned = plain[flat(grid[[1, 0]] if n == 2 else grid[[2, 3, 0, 1]])]
    return plain, turned


def stationary_densities(box, rho, G, A, steps=200, tol=1e-9, damping=1.0):
    """Densities rho and G for which the expectation values of all kept operators do not change under the truncated equations of motion with the correlations of two nucleons (A7).

    The exact densities are not stationary, since the removed terms of rank 3 have an expectation value that is given by the cumulant of three nucleons. The conditions are <d O/dt> = 0 for the operators O = i (X - X^dag) of rank 1
    and 2 that are invariant under the symmetries of the box, with the generator of Probe for the densities themselves. They are solved for the invariant real densities by Newton steps of the smallest norm from the given
    densities, with the conditions that the number of nucleons and the relation between G and rho from the sum over one nucleon are kept. Returns rho, G, and a dictionary with the number of steps, the largest residual at the
    start and at the end in MeV, and the relative changes of rho and G.
    """
    N, symmetries = box.N, box_symmetries(box.x)
    scale = lambda v: v/np.sqrt(np.sum(np.abs(v)**2))
    basis, operators = [], []
    for n in (2, 4):
        plain, turned = _orbits(N, symmetries, n)
        for o in np.unique(np.minimum(plain, turned)):
            mask = ((plain == o) | (turned == o)).reshape((N,)*n).astype(float)
            basis.append((n, scale(mask)))
        for o in np.unique(plain):
            p = turned[o]
            if p > o:
                operators.append((n, scale(1j*((plain == o).astype(float) - (plain == p)).reshape((N,)*n))))
    unpack = lambda u: (sum(c*b for c, (n, b) in zip(u, basis) if n == 2), sum(c*b for c, (n, b) in zip(u, basis) if n == 4))
    zero2, zero4 = np.zeros((N, N), complex), np.zeros((N,)*4, complex)

    def residual(u):
        r, g = unpack(u)
        P = Probe(box.h, box.V, r, 2, g)
        out = []
        for n, x in operators:
            theta, Y = (x, zero4) if n == 2 else (zero2, x)
            a, b = P.derivative(theta, Y)
            c, d = hopping(box.h, theta, Y)
            out.append((COMPONENTS*np.sum((a + c)*r) + np.sum((b + d)*g)/2).real)
        # the number of nucleons and the sum over one nucleon of G
        return np.concatenate([out, [np.trace(r) - A/COMPONENTS], (np.einsum("klml->km", g) - (A - 1)*COMPONENTS*r).ravel()])
    u = np.array([np.sum(b*(rho if n == 2 else G)) for n, b in basis])
    start = unpack(u)
    r = residual(u)
    first = float(np.abs(r).max())
    for step in range(steps + 1):
        if np.abs(r).max() < tol or step == steps:
            break
        J = np.array([(residual(u + 1e-6*e) - residual(u - 1e-6*e))/2e-6 for e in np.eye(len(u))]).T
        u = u - damping*np.linalg.lstsq(J, r, rcond=1e-10)[0]
        r = residual(u)
    new = unpack(u)
    norm = lambda a, b: float(np.linalg.norm(a - b)/np.linalg.norm(b))
    return new[0], new[1], dict(steps=step, start=first, end=float(np.abs(r).max()), change_rho=norm(new[0], start[0]), change_G=norm(new[1], start[1]), unknowns=len(u), conditions=len(operators),
                                projection=max(norm(start[0], rho), norm(start[1], G)))


def integrated(t, x):
    """The integral of x from 0 to every time of the uniform times t, with the correction of the trapezoidal rule of error_estimate."""
    step = (x[1:] + x[:-1])/2*(t[1] - t[0])
    slope = np.gradient(x, t, edge_order=2)
    step = step - (slope[1:] - slope[:-1])*(t[1] - t[0])**2/12
    return np.concatenate([[0], np.cumsum(step)])


def higher_order(case, s, P, name, order, dt, t, info):
    """The corrected correlator with derivatives up to the given order (asked for by Anthony on 2026-12-28).

    For an eigenstate d^n C/dt^n = (-i)^n <Theta(t) J_n> with J_n |Psi> = (H - E)^n Theta^dag |Psi>. The correlator of the order n is the Taylor series with the exact derivatives at the time zero up to n - 1 and the n-fold
    integral of (-i)^n <Theta(s) J_n> from the truncated evolution. The order 1 is the corrected correlator of A8. The vectors (H - E)^n Theta^dag |Psi> are formed with the exact state, and for a large nucleus J_n requires the
    density of 2 + n nucleons. The estimate is that of the order 0, so that all orders have the same last time. Returns the orders 2 to order with the names NAME+orderN.
    """
    X, vectors = case.X, [s["chi"]]
    for _ in range(order):
        v = vectors[-1]
        vectors.append(X.apply(v.real) + 1j*X.apply(v.imag) - s["energy"]*v)
    values = [X.expectation(s["psi"], v) for v in vectors]
    D = np.array([[x(*y) for x in values] for y in P.evolve(case.theta, dt, len(t) - 1)])
    estimate = error_estimate(t, D[:, 0], D[:, 1])
    out, base = {}, "+".join(x for x in name.split("+") if not x.startswith("order"))
    for n in range(2, order + 1):
        C, factor = np.zeros(len(t), complex), 1.0
        for k in range(n):
            C, factor = C + factor*np.vdot(vectors[0], vectors[k]), factor*(-1j*t)/(k + 1)
        rest = D[:, n]
        for _ in range(n):
            rest = integrated(t, rest)
        out[f"{base}+order{n}"] = (t, C + (-1j)**n*rest, estimate, info)
    return out


def three_body(case, s, density=False):
    """Adds the arrays three for the rank 3 to the expectation values of the state s of the case, and with density the density T of three nucleons. They are stored in the file s["file"] if it is given."""
    X, file = case.X, s.get("file")
    if file is not None and file.exists():
        with np.load(file) as f:
            found = {k: f[k] for k in f.files}
    else:
        found = {}
    # for a state with 2e8 elements (8 nucleons on 16 sites, chi is None) the real and the imaginary part of each right state are formed one at a time, since a complex state requires 3 GB and several are formed in X.act
    matrices, means = (X.one_body(case.right), X.one_body(case.J)), (s["mean"], 0.0)
    for i, (v, M, mean) in enumerate(zip(s["values"], matrices, means)):
        if v.three is None:
            if f"three_{i}" not in found:
                if s["chi"] is not None:
                    found[f"three_{i}"] = X.expectation_three(s["psi"], s["chi"] if i == 0 else X.act(M, s["psi"]))
                else:
                    found[f"three_{i}"] = sum(z*X.expectation_three(s["psi"], X.act(m, s["psi"]) - c*s["psi"]) for z, m, c in ((1, M.real, np.real(mean)), (1j, M.imag, np.imag(mean))))
            v.three = found[f"three_{i}"]
    if density and "T" not in s:
        if "T" not in found:
            found["T"] = X.expectation_three(s["psi"], s["psi"]).real
        s["T"] = found["T"]
    if file is not None:
        np.savez(file, **found)


WEIGHTS = {0.5: 8/3, 1.0: -2.0, 2.0: 1/3}        # extrapolation to no damping with a polynomial of degree 2


def technique(case, s, name, dt, t_max, growth=True, options=None):
    """Dictionary from the name of each result of the technique to (times, connected correlator, estimate of its error, further columns).

    case is the Case of scripts/measure_truncation.py and s is its dictionary of the state. The options are corrected and divided of the docstring of the module, the arguments consistent, sign, inverse, and normalized of
    ClosureProbe, crossed (A5, the integral of ClosureProbe.crossed is added to the correlators), class (A4, ClassProbe), stationary (A7, the densities of stationary_densities in the field, for the form 2:pairs), orderN (higher_order), and damped (A6, with the rates 0.5, 1, and 2 times the largest growth rate without damping and the extrapolation to no
    damping, which has the name of the technique). The argument options is a dictionary with the arguments engine, picture, scheme, and dtype of Probe, of which the option class and the rank 3 accept only the engine.
    """
    chosen = options or {}
    form, *options = name.split("+")
    rank, box, N = int(form[0]), case.box, case.box.N
    pairs = s["G"] if form == "2:pairs" else None
    density = s["rho"]
    if "stationary" in options:
        if "stationary" not in s:
            s["stationary"] = stationary_densities(box, s["rho"], s["G"], case.A)
        density, pairs, record = s["stationary"]
    closure = dict(consistent="consistent" in options, cumulant="sign" if "sign" in options else "inverse" if "inverse" in options else None, normalized="normalized" in options)
    if any(closure.values()) or "crossed" in options or "damped" in options:
        make = lambda damping=0.0: ClosureProbe(box.h, box.V, density, pairs, case.A, damping=damping, **closure, **chosen)
    elif "class" in options:
        make = lambda: ClassProbe(box.h, box.V, density, pairs, **chosen)
        if "three" not in s:
            s["three"] = [case.X.class_expectation(s["psi"], v) for v in (s["chi"], case.X.act(case.X.one_body(case.J), s["psi"]))]
    elif rank == 3:
        # the forms 3:none, 3:field, 3:pairs (with lam), and 3:triples (with lam and lam3) of probe_rank3.py
        three_body(case, s, form == "3:triples")
        kind = ("none", "field", "pairs", "triples").index(form[2:])
        make = lambda: TripleProbe(box.h, box.V, density if kind else None, s["G"] if kind > 1 else None, s["T"] if kind > 2 else None, **chosen)
        growth = False
    else:
        make = lambda: Probe(box.h, box.V, density, rank, pairs, **chosen)
    P = make()
    info = dict(coefficients=N*N + (N**4 if rank >= 2 else 0) + (N**4//2 if "class" in options else 0) + (N**6 if rank == 3 else 0))
    if "stationary" in options:
        info["stationary"] = record
    if "class" in options and N > 8:
        growth = False              # two further evolutions of 20 minutes each
    if growth or "damped" in options:
        # the derivatives with the general contractions are slower, so that the estimate from the norm of a random operator is used for them and for more than 12 sites
        slow = type(P) is not Probe or N > 12
        info["growth"] = round(float(growth_rate(P, **(dict(tau=0.05, power=2.0) if slow else {}))[0]), 3)
    steps = round(t_max/dt)
    t = dt*np.arange(steps + 1)

    def one(P, label):
        """The results of one evolution."""
        start = time.time()
        if "divided" in options:
            # for a large state the vectors are formed at every second step
            times, C, estimate, *rate = divided(case, s, P, dt, t_max, "corrected" in options, 2 if case.X.D**4 > 5e7 else 1)
            more = info | dict(step=round((time.time() - start)/steps, 4))
            if not rate:
                return {label: (times, C, estimate, more)}
            # the corrected correlator of the divided evolution, with the difference of the two as the estimate of both
            new = C[0] - 1j*integrated(t, rate[0])
            plain = label.replace("+corrected", "")
            return {plain: (t, C, estimate, more), plain + "+corrected": (t, new, C - new, more)}
        C, extra = [], []
        for y in P.evolve(case.theta, dt, steps):
            C.append([x(*y[:3 if rank == 3 else 2]) for x in s["values"]])
            if "class" in options:
                C[-1] = [c + np.sum(y[2]*T) for c, T in zip(C[-1], s["three"])]
            if "crossed" in options:
                extra.append([P.crossed(y[1], X) for X in (case.right, case.J)])
        C = np.array(C)
        if "crossed" in options:
            C = C + np.array([integrated(t, x) for x in np.array(extra).T]).T
        estimate = error_estimate(t, C[:, 0], C[:, 1])
        more = info | dict(step=round((time.time() - start)/steps, 4))
        # the corrected correlator has the same estimate with the opposite sign
        return {label: (t, C[:, 0], estimate, more), label + "+corrected": (t, C[:, 0] + estimate, -estimate, more)}
    orders = [int(x[5:]) for x in options if x.startswith("order")]
    if orders:
        return higher_order(case, s, P, name, max(orders), dt, t, info)
    if "damped" not in options:
        return one(P, name)
    out, total = {}, {}
    for factor, weight in WEIGHTS.items():
        new = one(make(factor*info["growth"]), name + f"={factor:g}")
        out |= new
        for label, (_, C, estimate, more) in new.items():
            key = label.replace(f"={factor:g}", "")
            old = total.get(key, (t, 0, 0, more))
            total[key] = (t, old[1] + weight*C, old[2] + weight*estimate, more)
    return out | total
