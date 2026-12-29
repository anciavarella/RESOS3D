"""Heisenberg evolution of a one-body operator with a cutoff of the rank and a mean field from the nucleus.

The operator does not depend on the spin and the isospin of the nucleons, and the interaction V[x, y] of two nucleons is diagonal in the sites. The evolved operator is

    Theta(t) = sum theta[k, k'] c^dag_{k s} c_{k' s} + (1/2) sum Y[k, l, k', l'] c^dag_{k s} c^dag_{l s'} c_{l' s'} c_{k' s} + ...,

where s and s' are the four components, Y[k, l, k', l'] = Y[l, k, l', k'], and the terms above the rank 1 or 2 are removed. The number of coefficients does not depend on the number of nucleons.

The removal is that of separate_field.py for an operator with equal numbers of c^dag and c. With the density rho[l, o] = <c^dag_l c_o> of one component, a term z of rank R + 1 is replaced by exp(-C) P_R exp(C) z, where C
contracts one pair of c^dag and c. For rank 1 this is C z, and for rank 2 it is C z - C^2 z/2. Without the field the removed terms are deleted. The rank 1 without a field is the free evolution of the struck nucleon, and the
rank 2 without a field is the exact evolution of two nucleons in the absence of the others. In contrast to the operators c(t), Theta(t) acts on the nucleus at the time zero, so that rho does not depend on the time.

The factor C^2 z/2 contains products of rho for two nucleons of the nucleus. With the density of two nucleons, G[k, l, k', l'] = sum over s and s' of <c^dag_k c^dag_l c_l' c_k'>, the correlated part lambda (G without the products of rho) is
included, and z is replaced by C z - C^2 z/2 + Lambda z, where Lambda contracts two pairs with lambda. Since the contraction of two pairs with G is C^2 z/2 + Lambda z, the term of rank 1 is this contraction minus C^2 z. The replacement
of z for the rank 1 contains one contraction and does not depend on lambda, except for a constant. The components are assumed to be equivalent (a state that is a singlet of SU(4)).

The commutator of V with Y has terms of rank 3 with one contraction, i [V(1, 3) + V(2, 3), Y(1, 2)] for a third nucleon. All contractions with rho are products of rho with one index of Y or traces, and the cost is N^5.

With engine="numba" the derivative of the rank 2 is computed by the kernels of probe_kernels.py, which use only the nonzero elements of V. The equations are the same. Because of the compilation this is slower for 8 or 12 sites, so that
engine="auto", the default, uses the kernels for 27 or more sites and numpy for smaller systems.

With picture="direct" the hopping is a part of the derivative, and no operation of order N^5 remains. The step is then limited by the largest frequency of the evolution (Probe.largest_frequency), and the error of the step differs from that
of the interaction picture, which is the default. The integrators of the direct form are

- rk4, the Runge-Kutta method of fourth order, with four arrays of N^4 elements,
- ck45, the scheme of fourth order with five stages of Carpenter and Kennedy (NASA TM 109112), with three arrays.
"""
import numpy as np

from .probe_kernels import Kernels, combine, free_in_place, traces

COMPONENTS = 4
ENGINES, PICTURES = ("auto", "numpy", "numba"), ("interaction", "direct")
NUMBA_SITES = 27            # smallest number of sites for which the engine auto uses the kernels
# coefficients of ck45, and the largest product of the step and a real frequency for which the integrators are stable
CK_A = (0.0, -567301805773/1357537059087, -2404267990393/2016746695238, -3550918686646/2091501179385, -1275806237668/842570457699)
CK_B = (1432997174477/9575080441755, 5161836677717/13612068292357, 1720146321549/2090206949498, 3134564353537/4481467310338, 2277821191437/14882151754819)
STABLE = dict(rk4=2.828, ck45=3.34)


class Probe:
    def __init__(self, h, V, rho=None, rank=2, pairs=None, engine="auto", picture="interaction", scheme="rk4", dtype=complex):
        """h is the one-body Hamiltonian for the sites, rho is None if no field is used, and pairs is the density G of two nucleons or None if their correlations are neglected.

        engine is "numpy", "numba", or "auto", which is numba for at least NUMBA_SITES sites and for the options that require it, and numpy otherwise. picture is "interaction" or "direct", which requires the engine numba, and scheme is the integrator of the direct form.
        dtype is complex or np.complex64, which requires the engine numba. The four have no effect for the rank 1. The difference to the result in double precision has to be determined for every size.
        """
        if engine not in ENGINES:
            raise ValueError(f"engine has to be one of {ENGINES}")
        if picture not in PICTURES or scheme not in STABLE:
            raise ValueError(f"picture has to be one of {PICTURES}, and scheme one of {tuple(STABLE)}")
        dtype = np.dtype(dtype)
        if engine == "auto":
            engine = "numba" if len(h) >= NUMBA_SITES or picture == "direct" or dtype == np.complex64 else "numpy"
        self.engine = engine
        if picture == "direct" and engine != "numba":
            raise ValueError("the direct form requires the engine numba")
        if picture == "interaction" and scheme != "rk4":
            raise ValueError("the interaction picture is integrated with rk4")
        if dtype not in (np.dtype(np.complex128), np.dtype(np.complex64)) or (dtype == np.complex64 and rank == 2 and engine != "numba"):
            raise ValueError("dtype has to be complex128, or complex64 with the engine numba")
        self.picture, self.scheme, self.dtype = picture, scheme, dtype
        if rank not in (1, 2):
            raise ValueError("rank has to be 1 or 2")
        if pairs is not None and (rho is None or rank == 1):
            raise ValueError("the density of two nucleons is used only for the rank 2 with a field")
        self.kernels = Kernels(V, rho, COMPONENTS, h if picture == "direct" else None, dtype, pairs) if engine == "numba" and rank == 2 else None
        self.pairs = pairs
        if pairs is not None and self.kernels is None:
            G = pairs
            self.near = np.einsum("xa,laoa->xlo", V, G, optimize=True)           # sum over a of V[x, a] G[l, a, l', a]
            # the interaction of the site x of the third nucleon with the other indices of G
            self.right = G*(V[:, :, None, None] - V[:, None, :, None] - V[:, None, None, :])                                    # [x, l, k', l']
            self.left = G.transpose(2, 0, 1, 3)*(V[:, :, None, None] + V[:, None, :, None] - V[:, None, None, :])               # [x, k, l, l']
        self.h, self.V, self.rho, self.rank, self.N = h, V, rho, rank, len(h)
        self.levels = np.linalg.eigh(h)
        if rho is not None:
            self.n = V @ np.diag(rho).real

    def one_from_two(self, W):
        """The contraction of (1/2) sum W c^dag c^dag c c with rho, for W[k, l, k', l'] that is symmetric under the exchange of the two nucleons."""
        if self.kernels is not None:
            return self.kernels.contraction(traces, np.ascontiguousarray(W, self.dtype), self.kernels.r)
        return COMPONENTS*np.einsum("kalb,ab->kl", W, self.rho, optimize=True) - np.einsum("kaol,ao->kl", W, self.rho, optimize=True)

    def field_one(self, theta):
        """The contraction of i [V, theta] with rho."""
        V, r, n = self.V, self.rho, self.n
        direct = 1j*theta*(n[:, None] - n[None, :])
        w = theta*r
        direct = direct + 1j*np.diag(V @ (w.sum(axis=1) - w.sum(axis=0)))
        # exchange: theta[k, o] rho[l, o] (V[k, l] - V[o, l]) and theta[a, l] rho[a, k] (V[k, a] - V[k, l])
        exchange = 1j*(V*(theta @ r.T) - theta @ (V*r).T) + 1j*((V*r).T @ theta - V*(r.T @ theta))
        return COMPONENTS*direct - exchange

    def field_two(self, Y):
        """W, the contraction of the terms of rank 3 in i [V, Y] with rho."""
        V, r, n = self.V, self.rho, self.n
        out = 1j*Y*(n[:, None, None, None] + n[None, :, None, None] - n[None, None, :, None] - n[None, None, None, :])*COMPONENTS
        # the index k' of Y is replaced by that of the third nucleon, rho[k', o] Y[k, l, o, l']
        a = np.einsum("klop,qo->klqp", Y, r, optimize=True)
        b = np.einsum("klop,qo->klqp", Y, V*r, optimize=True)
        E = -1j*(a*(V[:, None, :, None] + V[None, :, :, None] - V[None, None, :, :]) - b)
        # the index k of Y is replaced, rho[o, k] Y[o, l, k', l']
        a = np.einsum("olqp,ok->klqp", Y, r, optimize=True)
        b = np.einsum("olqp,ok->klqp", Y, V*r, optimize=True)
        E += -1j*(b + a*(V[:, :, None, None] - V[:, None, :, None] - V[:, None, None, :]))
        # both indices of one nucleon of Y are contracted, which leaves the other one and the third nucleon at the site x
        X = self._spectator(Y)
        s = np.arange(self.N)
        E[:, s, :, s] += X
        return out + E + E.transpose(1, 0, 3, 2)

    def _spectator(self, Y):
        """X[x, l, l'] of the terms in which the third nucleon is at the site x."""
        V, r = self.V, self.rho
        left = np.einsum("alop,ao->alp", Y, r, optimize=True)               # summed over the index k'
        right = np.einsum("alop,ao->olp", Y, r, optimize=True)              # summed over the index k
        M = left.sum(axis=0)
        X = COMPONENTS*1j*(np.einsum("ax,alp->xlp", V, left - right, optimize=True) + M[None]*(V[:, :, None] - V[:, None, :]))
        left = np.einsum("alpo,ao->alp", Y, r, optimize=True)               # the index k of one and l' of the other nucleon
        right = np.einsum("alpo,ao->olp", Y, r, optimize=True)
        M = left.sum(axis=0)
        return X - 1j*(np.einsum("ax,alp->xlp", V, left - right, optimize=True) + M[None]*(V[:, :, None] - V[:, None, :]))

    def one_from_three(self, Y):
        """The contraction of two pairs of the terms of rank 3 in i [V, Y] with the density G of two nucleons.

        The operators c^dag and c that remain belong to the same nucleon (factor 1) or to different nucleons (factor -1/4, since only one component of the first pair contributes).
        """
        V, G, M, N, s = self.V, self.pairs, self.near, self.N, np.arange(self.N)
        own = M[s, s] - M[s, :, s].T                                                        # [l, l'], the third nucleon and the contracted one
        flat = lambda A: A.reshape(N, -1)
        # one nucleon of Y remains
        out = np.einsum("klop,klp->ko", Y, M, optimize=True) - np.einsum("klop,olp->ko", Y, M, optimize=True) + np.einsum("klop,lp->ko", Y, own, optimize=True)
        P = Y*G
        out[s, s] += V @ (P.sum(axis=(1, 2, 3)) - P.sum(axis=(0, 1, 3)))
        # c^dag of one and c of the other nucleon of Y
        x = np.einsum("klop,klo->kp", Y, M, optimize=True) - np.einsum("klop,plo->kp", Y, M, optimize=True) + np.einsum("klop,lo->kp", Y, own, optimize=True)
        # c^dag of Y and c of the third nucleon
        x = x + V*(flat(Y) @ flat(G).T) + flat(Y) @ flat(self.right).T
        # c^dag of the third nucleon and c of Y
        turned = flat(Y.transpose(2, 0, 1, 3)).T
        x = x + flat(self.left) @ turned - V*(flat(G.transpose(2, 0, 1, 3)) @ turned)
        return 1j*(out - x/COMPONENTS)

    def derivative(self, theta, Y, out=None):
        """The derivative from the interaction, and in the direct form also that from the hopping. With the engine numba that of Y is written into out if this array is given."""
        if self.rank == 1:
            return (np.zeros_like(theta) if self.rho is None else self.field_one(theta)), None
        if self.kernels is not None:
            out = np.empty_like(Y) if out is None else out
            return self.kernels.derivative(theta, Y, out), out
        V, s = self.V, np.arange(self.N)
        dY = 1j*Y*(V[:, :, None, None] - V[None, None, :, :])
        lead = 1j*theta[None]*(V[:, :, None] - V[:, None, :])               # [l, k, k'] for the second nucleon at l
        dY[:, s, :, s] += lead
        dY[s, :, s, :] += lead
        if self.rho is None:
            return np.zeros_like(theta), dY
        W = self.field_two(Y)
        if self.pairs is not None:
            return self.one_from_three(Y) - self.one_from_two(W), dY + W
        return -self.one_from_two(W)/2, dY + W

    def free(self, theta, Y, u):
        """Theta -> exp(i h tau) Theta exp(-i h tau) for u = exp(-i h tau)."""
        theta = u.conj().T @ theta @ u
        if Y is not None:
            N = self.N
            for v in (u.conj(), u.conj(), u, u):        # each product moves the first index to the end
                Y = (Y.reshape(N, -1).T @ v).reshape((N,)*4)
        return theta, Y

    def evolve(self, theta, dt, n_steps, every=1):
        """Generator of (theta, Y) at the times k every dt.

        With the engine numba Y is the array of the state, which is overwritten in the next step. It has to be used or copied before the generator is continued.
        """
        if self.kernels is not None:
            yield from (self._evolve_direct if self.picture == "direct" else self._evolve_in_place)(theta, dt, n_steps, every)
            return
        e, w = self.levels
        u = (w*np.exp(-1j*e*dt/2)) @ w.conj().T
        x = (theta.astype(complex), np.zeros((self.N,)*4, complex) if self.rank == 2 else None)
        for i in range(n_steps + 1):
            if i % every == 0:
                yield x
            if i == n_steps:
                return
            x = self.step(x, dt, u)

    def step(self, x, dt, u):
        """One step of the evolution of x = (theta, Y), with the fourth order Runge-Kutta rule for the interaction between two exact evolutions with u = exp(-i h dt/2). In the direct form the derivative of the rank 2 contains the hopping, and u is not used."""
        free = (lambda *y: y[:-1]) if self.picture == "direct" and self.kernels is not None else self.free
        add = lambda a, b, z: tuple(None if q is None else q + z*p for q, p in zip(a, b))
        k1 = free(*self.derivative(*x), u)
        y = free(*x, u)
        k2 = self.derivative(*add(y, k1, dt/2))
        k3 = self.derivative(*add(y, k2, dt/2))
        k4 = self.derivative(*free(*add(y, k3, dt), u))
        return add(free(*add(add(add(y, k1, dt/6), k2, dt/3), k3, dt/3), u), k4, dt/6)

    def _evolve_in_place(self, theta, dt, n_steps, every):
        """The method of evolve with four arrays of N^4 elements, which are the state Y, the sum of the stages, the argument of a stage, and the derivative."""
        e, w = self.levels
        u = ((w*np.exp(-1j*e*dt/2)) @ w.conj().T).astype(self.dtype)
        free = lambda x: u.conj().T @ x @ u
        theta = theta.astype(self.dtype)
        Y, total, stage, D = (np.zeros((self.N,)*4, self.dtype) for _ in range(4))
        for i in range(n_steps + 1):
            if i % every == 0:
                yield theta, Y
            if i == n_steps:
                return
            k1 = free(self.derivative(theta, Y, D)[0])
            free_in_place(D, stage, u)
            y = free(theta)
            free_in_place(Y, stage, u)
            combine(total, Y, dt/6, D)
            combine(stage, Y, dt/2, D)
            k2 = self.derivative(y + dt/2*k1, stage, D)[0]
            combine(total, total, dt/3, D)
            combine(stage, Y, dt/2, D)
            k3 = self.derivative(y + dt/2*k2, stage, D)[0]
            combine(total, total, dt/3, D)
            combine(stage, Y, dt, D)
            free_in_place(stage, Y, u)          # Y is not required after this line and is used as the buffer
            k4 = self.derivative(free(y + dt*k3), stage, D)[0]
            free_in_place(total, stage, u)
            combine(Y, total, dt/6, D)
            theta = free(y + dt/6*k1 + dt/3*k2 + dt/3*k3) + dt/6*k4

    def largest_frequency(self):
        """Estimate of the largest frequency of the derivative in MeV, which is the sum of the largest differences for the four indices of Y of the energies of h, of V, and of the field at the sites. The exchange terms are not included."""
        spread = 2*np.ptp(self.levels[0]) + np.ptp(self.V)
        return float(spread + (0 if self.rho is None else 2*COMPONENTS*np.ptp(self.n)))

    def _evolve_direct(self, theta, dt, n_steps, every):
        """The evolution with the hopping in the derivative. An error is raised if the step is above the limit of the integrator."""
        limit = STABLE[self.scheme]/self.largest_frequency()
        if abs(dt) > limit:
            raise ValueError(f"the step {dt:g} is above the limit {limit:.4g} MeV^-1 of the scheme {self.scheme} for the largest frequency {self.largest_frequency():.0f} MeV")
        theta = theta.astype(self.dtype)
        Y, total, D = (np.zeros((self.N,)*4, self.dtype) for _ in range(3))
        stage = np.empty_like(Y) if self.scheme == "rk4" else None
        change = np.zeros_like(theta)
        for i in range(n_steps + 1):
            if i % every == 0:
                yield theta, Y
            if i == n_steps:
                return
            if self.scheme == "ck45":
                for a, b in zip(CK_A, CK_B):            # total is a total + dt D, and the state is increased by b total
                    k = self.derivative(theta, Y, D)[0]
                    combine(total, total, dt, D, a)
                    change = a*change + dt*k
                    combine(Y, Y, b, total)
                    theta = theta + b*change
                continue
            k = self.derivative(theta, Y, D)[0]
            combine(total, Y, dt/6, D)
            new = theta + dt/6*k
            for part, weight in ((dt/2, dt/3), (dt/2, dt/3), (dt, dt/6)):
                combine(stage, Y, part, D)
                k = self.derivative(theta + part*k, stage, D)[0]
                combine(total, total, weight, D)
                new = new + weight*k
            theta, Y, total = new, total, Y


# Spectrum of the truncated generator -------------------------------------------------------------------------------------

def hopping(h, theta, Y):
    """The derivative i [h, Theta] from the one-body Hamiltonian, which is applied exactly in Probe.free."""
    out = 1j*(h @ theta - theta @ h)
    if Y is None:
        return out, None
    N = len(h)
    flat = lambda A: A.reshape(N, -1)
    dY = flat(h @ flat(Y)).reshape(Y.shape) + np.einsum("bl,klop->kbop", h, Y, optimize=True)
    dY = dY - np.einsum("klap,ao->klop", Y, h, optimize=True) - (flat(Y.reshape(-1, N) @ h)).reshape(Y.shape)
    return out, 1j*dY


def _generator(P):
    """The function x -> dx/dt for the vector x of theta and Y, and the dimension. Y is made symmetric under the exchange of the two nucleons before the derivative is taken.

    In the direct form the derivative of the rank 2 contains the hopping."""
    N = P.N
    n = N*N

    def apply(x):
        theta = x[:n].reshape(N, N).astype(P.dtype)
        if P.rank == 1:
            return (P.derivative(theta, None)[0] + hopping(P.h, theta, None)[0]).ravel()
        Y = x[n:].reshape((N,)*4).astype(P.dtype)
        Y = (Y + Y.transpose(1, 0, 3, 2))/2
        a, b = P.derivative(theta, Y)
        if P.picture == "direct":
            return np.concatenate([a.ravel(), b.ravel()])
        c, d = hopping(P.h, theta, Y)
        return np.concatenate([(a + c).ravel(), (b + d).ravel()])
    return apply, n + (N**4 if P.rank == 2 else 0)


def generator_matrix(P):
    """The matrix of the truncated generator, d(theta, Y)/dt = M (theta, Y), from its columns."""
    apply, dim = _generator(P)
    M = np.zeros((dim, dim), complex)
    x = np.zeros(dim, complex)
    for i in range(dim):
        x[i] = 1
        M[:, i] = apply(x)
        x[i] = 0
    return M


def growth_rate(P, k=2, dense=False, tau=0.25, dt=0.005, tol=1e-4, vectors=None, restarts=40, power=None):
    """The k largest real parts in MeV of the eigenvalues of the truncated generator of Probe, which contains the hopping and P.derivative.

    A positive value is the rate of a mode that increases as exp(rate t), and the exact generator has only imaginary eigenvalues. With dense, the eigenvalues of the full matrix are computed, which is possible for 8 sites.
    Otherwise the eigenvalues mu with the largest magnitude of the evolution over the time tau are obtained from Arnoldi vectors (their number is vectors), and the rates are ln|mu|/tau. The evolution uses the steps
    of Probe.evolve. The real parts of the generator alone do not separate the modes, since the imaginary parts are larger by a factor of 30. If no mode increases, the iteration does not converge, and the values
    that have not converged after the given number of restarts are 0. With power = T, a random operator is evolved for the time T, and the rate of the increase of its norm in the second half of this time is returned as the
    only value. This requires T/dt steps and is an estimate from below, since the modes with smaller rates are still present (5 percent below for T = 2 MeV^-1 and a rate of 5.6 MeV).
    """
    if dense:
        return np.sort(np.linalg.eigvals(generator_matrix(P)).real)[::-1][:k]
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs
    N, steps = P.N, max(1, round(tau/dt))
    shapes = getattr(P, "shapes", [(N, N)] + ([(N,)*4] if P.rank == 2 else []))             # the arrays that are evolved
    ends = np.cumsum([int(np.prod(x)) for x in shapes])
    dim = int(ends[-1])
    e, w = P.levels
    u = ((w*np.exp(-1j*e*tau/steps/2)) @ w.conj().T).astype(P.dtype)

    def apply(x):
        y = [x[a:b].reshape(shape).astype(P.dtype) for a, b, shape in zip([0, *ends[:-1]], ends, shapes)]
        if len(y) > 1:
            y[1] = (y[1] + y[1].transpose(1, 0, 3, 2))/2
        if len(y) > 2 and y[2].ndim == 6:               # the rank 3 of probe_rank3.py
            y[2] = sum(y[2].transpose(*q, *(3 + i for i in q)) for q in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))/6
        y = tuple(y) if len(y) > 1 else (y[0], None)
        for _ in range(steps):
            y = P.step(y, tau/steps, u)
        return np.concatenate([q.ravel() for q in y if q is not None])
    start = np.random.default_rng(0).normal(size=dim) + 0j
    if power is not None:
        count, logs, x = round(power/tau), [], start
        for _ in range(count):
            x = apply(x)
            logs.append(np.log(np.linalg.norm(x)))
            x = x/np.linalg.norm(x)
        return np.array([np.sum(logs[count//2:])/(tau*(count - count//2))])
    try:
        values = eigs(LinearOperator((dim, dim), matvec=apply, dtype=complex), k=k, which="LM", tol=tol, v0=start, ncv=vectors, maxiter=restarts, return_eigenvectors=False)
    except ArpackNoConvergence as failure:
        values = failure.eigenvalues
    rates = np.sort(np.log(np.abs(values))/tau)[::-1]
    return np.concatenate([rates, np.zeros(k - len(values))])


# Expectation values in the nucleus ---------------------------------------------------------------------------------------

def one_body(p):
    """The kinetic term h[x, y] of the lattice of p as a matrix of the sites."""
    x = np.array(p.coordinates())
    k = 2*np.pi*x/p.L
    w = np.exp(1j*x @ k.T)/np.sqrt(p.n_sites)
    return ((w*(2*p.hopping*(3 - np.cos(k).sum(axis=1)))) @ w.conj().T).real


def probe_operators(p, q, h):
    """The matrices of Theta_q, of Theta_q^dag, and of J = [H, Theta_q^dag], which is a one-body operator since the interaction commutes with the density."""
    e = np.exp(2j*np.pi*(np.array(p.coordinates()) @ np.array(q))/p.L)
    return np.diag(e.conj()), np.diag(e), h*(e[None, :] - e[:, None])


class Expectation:
    """<left| Theta(t) X |right> = sum theta one + (1/2) sum Y two + (1/6) sum Z three for a one-body operator X. three is required only for the rank 3 (probe_rank3.py)."""

    def __init__(self, one, two, three=None):
        self.one, self.two, self.three = one, two, three

    def __call__(self, theta, Y, Z=None):
        value = np.sum(theta*self.one)
        # the sum over the first index is in double precision also for arrays in single precision
        if Y is not None:
            value = value + sum(complex(np.dot(a.ravel(), b.ravel())) for a, b in zip(Y, self.two))/2
        if Z is not None:
            value = value + sum(complex(np.dot(a.ravel(), b.ravel())) for a, b in zip(Z, self.three))/6
        return value


def symmetric_state(left, right, X, factor=1.0, two=True, dtype=complex):
    """Expectation for two states of four different nucleons that are symmetric in the positions, psi[x_1, x_2, x_3, x_4], multiplied by the factor. dtype is that of the two-nucleon part."""
    N = len(X)
    chi = sum(np.moveaxis(np.tensordot(X, right, axes=(1, i)), 0, i) for i in range(4))
    one = COMPONENTS*factor*(left.reshape(N, -1) @ chi.reshape(N, -1).T)
    if not two:
        return Expectation(one, None)
    two = COMPONENTS*(COMPONENTS - 1)*factor*(left.astype(dtype, copy=False).reshape(N*N, -1) @ chi.astype(dtype, copy=False).reshape(N*N, -1).T).reshape((N,)*4)
    return Expectation(one, two)


def determinant(rho, X, two=True, weights=None):
    """Expectation for determinants with the (transition) density rho[l, o] = <c^dag_l c_o> of each component, from the contractions of all operators.

    The density of the determinants for the left and the right state may be different (projected_determinant). For an array of densities the sum with the weights is given.
    """
    rho = np.asarray(rho)
    rho, weights = (rho[None], np.ones(1)) if rho.ndim == 2 else (rho, np.asarray(weights))
    N = rho.shape[-1]
    D = COMPONENTS*np.einsum("ab,rab->r", X, rho)
    P = rho @ X.T @ (np.eye(N) - rho)
    left = rho*D[:, None, None] + P
    one = COMPONENTS*np.einsum("r,rab->ab", weights, left)
    if not two:
        return Expectation(one, None)
    flat = lambda a: a.reshape(len(a), -1)
    pairs = (flat(left).T*weights) @ flat(rho) + (flat(rho).T*weights) @ flat(P)       # sum of a[k, k'] b[l, l'] with the index (k k', l l')
    G = pairs.reshape((N,)*4).transpose(0, 2, 1, 3)
    return Expectation(one, COMPONENTS**2*G - COMPONENTS*G.transpose(0, 1, 3, 2))


def determinant_energy(h, V, rho):
    """Energy in MeV of the density rho of one component, which is an upper bound of the energy of the nucleus if rho is the projector on occupied orbitals."""
    d = np.diag(rho)
    return float(COMPONENTS*np.sum(h*rho) + (COMPONENTS**2*d @ V @ d - COMPONENTS*np.sum(V*rho**2))/2)


def hartree_fock(h, V, n, start, steps=1000, tol=1e-9):
    """n orbitals phi[x, i] that are occupied by all four components, and the energy of the determinant. start is the density of one component at the beginning of the iteration.

    The energy is a quadratic function of the density, so that the fraction of the new density with the smallest energy is used in every iteration. The energy of the last determinant is an upper bound also if the iteration
    has not converged.
    """
    rho = start
    for _ in range(steps):
        f = h + COMPONENTS*np.diag(V @ np.diag(rho)) - V*rho
        phi = np.linalg.eigh(f)[1][:, :n]
        change = phi @ phi.T - rho
        slope, d = COMPONENTS*np.sum(f*change), np.diag(change)
        curvature = (COMPONENTS**2*d @ V @ d - COMPONENTS*np.sum(V*change**2))/2
        rho = rho + (1.0 if curvature <= 0 or -slope > 2*curvature else max(-slope/(2*curvature), 0.0))*change
        if abs(slope) < tol:
            break
    return phi, determinant_energy(h, V, phi @ phi.T)


def projected_determinant(p, phi, X, two=True):
    """Expectation for the determinant of phi at the left and the sum of its translations at the right, which has the total momentum zero, divided by the overlap of the two."""
    c, L = np.array(p.coordinates()), p.L
    index = lambda x: (x % L) @ np.array([L*L, L, 1])
    densities, weights = [], []
    for R in c:
        right = phi[index(c - R)]
        S = phi.T @ right
        weight = np.linalg.det(S)**COMPONENTS
        if abs(weight) > 1e-12:
            weights.append(weight)
            densities.append((right @ np.linalg.solve(S, phi.T)).T)         # <c^dag_l c_o> between the two determinants
    return determinant(densities, X, two, np.array(weights)/np.sum(weights))


def localized(p, psi, width):
    """The part of the state psi with the nucleus at the origin (see NucleusResponse)."""
    N, c = p.n_sites, np.array(p.coordinates())
    d = np.minimum(c, p.L - c)*p.a
    G = np.exp(-(d**2).sum(axis=1)/(2*width**2))
    shifted = np.array([G[((c - R) % p.L) @ np.array([p.L**2, p.L, 1])] for R in c])            # [R, x]
    pair = np.einsum("Rx,Ry->Rxy", shifted, shifted).reshape(N, -1)
    return (psi.reshape(N*N, N*N)*(np.outer(pair[0], pair[0])/(pair.T @ pair))).reshape(psi.shape)


class NucleusResponse:
    """C(t) of alpha_cubic.py from the evolved probe for the ground state f of Alpha.

    The nucleus has the total momentum zero, and its density is uniform. The state is therefore divided into parts Psi_R with the nucleus at the site R, sum_R Psi_R = Psi, with the weights w_R(x_1, ..., x_4) = g_R/sum_R g_R and
    g_R = prod_i G(x_i - R) for a Gaussian function G. By translation invariance, C(t) = N <Psi_0| Theta(t) Theta^dag |Psi>, and the field is computed with the density of Psi_0. The result with all ranks does not depend on
    this choice.

    states    names of the states for the expectation value: exact, determinant (Hartree-Fock), and projected (the determinant with total momentum zero)
    density   exact (density of Psi_0) or determinant, for the field

    others    dictionary of further functions f of the form of Alpha.ground_state, for which the expectation values are computed with the same evolution. The names exact in states and density stand for the state f that is given,
              which can also be an approximate one
    options   dictionary with the arguments engine, picture, scheme, and dtype of Probe
    two       False if only the rank 1 is used, for which the two-nucleon part is not required

    The correlators are returned together with those of Theta(t) with J = [H, Theta^dag] in place of Theta^dag. For an eigenstate dC/dt = -i <Theta(t) J>, which is not satisfied by the truncated evolution (error_estimate).
    """

    def __init__(self, alpha, f, q, width=2.0, states=("exact",), density="exact", two=True, others=None, options=None):
        self.options = options or {}
        dtype = self.options.get("dtype", complex)
        self.alpha, self.p = alpha, alpha.p
        p, N = alpha.p, alpha.p.n_sites
        self.h = one_body(p)
        self.theta, *right = probe_operators(p, q, self.h)
        self.values, self.energy = {}, None
        if "exact" in states or density == "exact":
            psi = alpha.full(f)
            local = localized(p, psi, width)
            x = local.reshape(N, -1)
            self.rho = x @ x.T/np.sum(x**2)
            self.share = float(N*np.sum(local*psi))
            if "exact" in states:
                self.values["exact"] = [symmetric_state(local, psi, X, N, two, dtype) for X in right]
        for name, g in (others or {}).items():
            psi = alpha.full(g)
            self.values[name] = [symmetric_state(localized(p, psi, width), psi, X, N, two, dtype) for X in right]
        if density == "determinant" or set(states) - {"exact"}:
            c = np.minimum(np.array(p.coordinates()), p.L - np.array(p.coordinates()))*p.a
            g = np.exp(-(c**2).sum(axis=1)/(2*width**2))
            self.phi, self.energy = hartree_fock(self.h, alpha.V, 1, np.outer(g, g)/np.sum(g**2))
            rho = self.phi @ self.phi.T
            if density == "determinant":
                self.rho = rho
            if "determinant" in states:
                self.values["determinant"] = [determinant(rho, X, two) for X in right]
            if "projected" in states:
                self.values["projected"] = [projected_determinant(p, self.phi, X, two) for X in right]

    def correlators(self, rank, field, dt, n_steps, every=1):
        """Dictionary from the state to the array (time, 2) with C(t) and <Theta(t) J>."""
        P = Probe(self.h, self.alpha.V, self.rho if field else None, rank, **self.options)
        out = {k: [] for k in self.values}
        for theta, Y in P.evolve(self.theta, dt, n_steps, every):
            for k, v in self.values.items():
                out[k].append([x(theta, Y) for x in v])
        return {k: np.array(v) for k, v in out.items()}

    def correlator(self, rank, field, dt, n_steps, every=1):
        return self.correlators(rank, field, dt, n_steps, every)["exact"][:, 0]


def error_estimate(t, c, c_J):
    """C(0) - i int_0^t <Theta(s) J> ds - C(t) on the uniform times t, which vanishes for the exact evolution of an eigenstate. It is the integrated residual of the equation of motion and estimates the error of C(t)."""
    step = (c_J[1:] + c_J[:-1])/2*(t[1] - t[0])
    # the correction of the trapezoidal rule at the ends of each interval uses the derivative from finite differences
    slope = np.gradient(c_J, t, edge_order=2)
    step = step - (slope[1:] - slope[:-1])*(t[1] - t[0])**2/12
    return c[0] - 1j*np.concatenate([[0], np.cumsum(step)]) - c


def stopping_time(t, c, estimate, w, eps):
    """The time T with the smallest estimated error of S(w), and this error for all times.

    The estimate is the sum of the largest transform of the estimated error of C up to T and of exp(-eps T) C(0)/(pi eps), which is
    a bound of the transform of the later part, since |C(t)| <= C(0).
    """
    phase = np.exp(1j*np.multiply.outer(w + 1j*eps, t))*(t[1] - t[0])
    x = phase*estimate
    sums = np.concatenate([np.zeros((len(w), 1)), np.cumsum((x[:, 1:] + x[:, :-1])/2, axis=1)], axis=1)
    total = np.abs(sums.real).max(axis=0)/np.pi + np.exp(-eps*t)*abs(c[0])/(np.pi*eps)
    return float(t[np.argmin(total)]), total
