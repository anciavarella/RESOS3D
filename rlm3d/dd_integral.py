"""Integral equation in time for two deuterons with the total spin 2 and the total orbital angular momentum 0.

Without the penalty the evolution without the contact interaction is the product of four evolutions of one nucleon. The
contact interaction acts on a proton and a neutron at one point. Therefore, the correlator follows from the amplitude
f(t; y, x_2, x_4) = psi(y, y, x_2, x_4) of the antisymmetric state psi(p1, n1, p2, n2) with one pair at the point y, which satisfies

    f(t) = K(t) phi/2 - i int_0^t ds K(t - s) v f(s) ,    v = C(r)/(a r^2) .

The kernel K is the sum of four terms, one for each pair in which the interaction took place at the time s,

    (p1 n1)  the same pair, which is the loop of two nucleons,
    (p1 n2), (p2 n1)  the exchange of a nucleon, with a minus sign from the antisymmetry,
    (p2 n2)  the other pair.

Each term is a product of four evolutions of one nucleon. The function phi is the source, which contains two pairs at one point each.

The state is invariant under rotations, so that y is placed on the z axis. The amplitude is the array f[n, n2, l2, n4, l4, m], which multiplies
Y_{l2 m}(x_2) Y_{l4 -m}(x_4). The elements for m and -m are equal, and only m >= 0 is stored. The angular integrals are exact.

The Fourier transform of the equation contains the integral of exp(i z t) K(t) over the time. K(t) contains only energies of nucleons without
the contact interaction, which are positive. Therefore, for Re z < 0 the integral can be evaluated at the times t = -i s, where it converges with a small number
of nodes. This includes the energies between the threshold of two deuterons and that of four nucleons. The equation is then a linear
equation for one vector (class Resolvent).

A harmonic trap that acts on each nucleon, (1/2) m trap^2 r_i^2, does not change the product form. The center of mass is separated from the relative
motion in this trap, and the scattering length follows from the levels of two deuterons (trap_effective_range).
"""
import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import LinearOperator, eigs, gmres
from scipy.special import eval_legendre, gamma, sph_harm_y

from .angular import cg
from .basis import HBARC, M_N


def rotation(l, theta):
    """d^l_{m mu}(theta) with Y_{l mu}(R^-1 x) = sum_m d^l_{m mu} Y_{l m}(x) for the rotation R about the y axis."""
    m = np.arange(-l, l)
    up = np.diag(np.sqrt(l*(l + 1) - m*(m + 1.0)), -1)      # J_+ with the row m + 1 and the column m
    return expm(-theta*(up - up.T)/2)


ALL = ("loop", "exchange", "other")
DISCONNECTED = ("loop", "other")        # no exchange of nucleons between the two deuterons


class Kernel:
    """The kernel K(t) for the parameters p with omega = 0 and the coupling c in MeV fm^3.

    c is C_3S1(r_n) or, with the index (L, n), the coupling C(L, r_n) of pair_coupling.py for the angular momentum L of the pair. The last
    row is used for larger L. The argument trap is the frequency of the trap of each nucleon in MeV.
    """

    def __init__(self, p, c, trap=0.0):
        if p.omega != 0:
            raise ValueError("the evolution without the contact interaction is a product only for omega = 0")
        self.p = p
        n_r, n_l = p.n_r, p.l_max + 1
        self.r = p.a*np.arange(1, n_r + 1)
        c = np.asarray(c, float)
        if c.ndim == 2:
            c = c[np.minimum(np.arange(2*n_l - 1), len(c) - 1)]
        self.v = (c if c.ndim == 2 else np.broadcast_to(c, n_r))/(p.a*self.r**2)
        kin = HBARC**2/(2*p.m_n)
        hop = (2*np.eye(n_r) - np.eye(n_r, k=1) - np.eye(n_r, k=-1))*kin/p.a**2
        self.levels = [np.linalg.eigh(hop + np.diag(kin*l*(l + 1)/self.r**2 + p.m_n*trap**2*self.r**2/(2*HBARC**2))) for l in range(n_l)]
        self.shape = (n_r, n_r, n_l, n_r, n_l, n_l)
        l = np.arange(n_l)
        self.on = (l <= l[:, None])[:, None, :] & (l <= l[:, None])[None]           # index (l2, l4, m)
        self.weight = np.where(l > 0, 2.0, 1.0)*self.on                             # sum over m and -m
        # The integrand is a polynomial of degree 4 l_max in cos(theta) after the integral over the azimuth.
        x, w = np.polynomial.legendre.leggauss(2*p.l_max + 1)
        theta, self.w = np.arccos(x), 2*np.pi*w
        self.Y = self.harmonics(theta)
        self.P = np.array([(2*k + 1)/(4*np.pi)*eval_legendre(k, x) for k in l])     # index (l, theta)
        self.P_pair = np.array([eval_legendre(L, x) for L in range(2*n_l - 1)])
        self.D = np.zeros((n_l, len(x), n_l, n_l))                                  # index (l, theta, m, mu)
        for k in l:
            for q, t in enumerate(theta):
                d = rotation(k, t)[k:]
                self.D[k, q, :k + 1, 0] = d[:, k]
                for mu in range(1, k + 1):
                    self.D[k, q, :k + 1, mu] = d[:, k + mu] + (-1)**mu*d[:, k - mu]
        self.sign = (-1.0)**l
        # The sum over m and -m cancels for odd l2 + l4 + L, so that these pairs do not contribute.
        self.cg = np.array([[[[cg(a, m, b, -m, L, 0) if (a + b + L) % 2 == 0 else 0.0 for m in l] for b in l] for a in l] for L in range(2*n_l - 1)])

    def single_precision(self):
        """Use 32 bit numbers in the kernel, which is sufficient for a relative accuracy of about 1e-5 of the linear equations."""
        for name in ("weight", "Y", "P", "P_pair", "D", "sign", "cg", "w", "v"):
            setattr(self, name, getattr(self, name).astype(np.float32))
        self.precision = np.float32
        return self

    def harmonics(self, theta):
        """Y_{l m}(theta, 0) with the index (l, m, theta), where m >= 0."""
        n_l = self.p.l_max + 1
        return np.array([[sph_harm_y(l, m, theta, 0.0).real if m <= l else 0*theta for m in range(n_l)] for l in range(n_l)])

    def propagators(self, t):
        """The evolution of one nucleon for the time t, with the index (l, n, n'). The result is real for t = -i s."""
        if np.iscomplexobj(t) and np.real(t) == 0:
            return np.array([(u*np.exp(np.imag(t)*e)) @ u.T for e, u in self.levels])
        return np.array([(u*np.exp(-1j*e*t)) @ u.T for e, u in self.levels])

    def apply(self, t, f, g=None, terms=ALL):
        """K(t) f. The argument terms selects the terms of the kernel."""
        g = self.propagators(t) if g is None else g
        n_r, _, n_l = self.shape[:3]
        F = np.einsum('aij,njaybm->niaybm', g, f, optimize=True)
        F = np.einsum('bij,nxajbm->nxaibm', g, F, optimize=True)                     # both nucleons are evolved
        point = np.einsum('lq,lij->ijq', self.P, g)                                  # evolution between two points
        out = np.zeros(self.shape, F.dtype)
        if "loop" in terms:
            pair = np.einsum('ijq,Lq,q->Lij', point**2, self.P_pair, self.w)
            c = np.einsum('nxaybm,Labm,abm->Lnxayb', F, self.cg, self.weight, optimize=True)
            c = np.einsum('Lij,Ljxayb->Lixayb', pair, c, optimize=True)
            out += np.einsum('Lnxayb,Labm->nxaybm', c, self.cg, optimize=True)
        if "exchange" in terms:
            # p1 and n2 at the point X, n1 at x_4 moves to the point Y, and p2 at x_2 is rotated to the frame of Y
            E = self._contract('jxaibu,buq->jixauq', F, self.Y)
            E = E*(point.transpose(1, 0, 2)*self.w)[:, :, None, None, None, :]
            A = np.empty((n_r, n_r, n_r, n_l, n_l, n_l), E.dtype)                    # index (X, Y, x, a, m, b)
            for a in range(n_l):
                DY = np.einsum('qmu,m,bmq->uqmb', self.D[a], self.sign, self.Y)
                A[:, :, :, a] = np.tensordot(E[:, :, :, a], DY, ((3, 4), (0, 1)))
            T = np.einsum('byj,jixamb->ixaybm', g, A, optimize=True)
            out -= T + T.transpose(0, 3, 4, 1, 2, 5)
        if "other" in terms:
            i = np.arange(n_r)
            two = np.einsum('m,amq,bmq->abmq', self.sign, self.Y, self.Y)
            B = np.tensordot(F[:, i, :, i]*self.weight, two, ((2, 3, 4), (0, 1, 2)))  # index (Y, X, theta)
            J = np.tensordot(B*self.w, two, (2, 3))
            J = np.einsum('byj,ijabm->ijyabm', g, J, optimize=True)
            out += np.einsum('axj,ijyabm->ixaybm', g, J, optimize=True)
        return out*self.on[:, None]

    @staticmethod
    def _contract(rule, x, y):
        return np.einsum(rule, x, y, optimize=True)

    def source(self, k=0.0, b=4.0, n_theta=60):
        """The function phi for the source of FourNucleons.source, without the normalization of that function."""
        x, w = np.polynomial.legendre.leggauss(n_theta)
        Y = self.harmonics(np.arccos(x))
        two = np.einsum('m,amq,bmq->qabm', (-1.0)**np.arange(self.p.l_max + 1), Y, Y)
        if self.v.ndim == 2:
            raise NotImplementedError("the source is defined for a coupling that depends only on the radius")
        c, r, n_r = self.v*self.r**2, self.r, self.p.n_r
        out = np.zeros(self.shape)
        for i in range(n_r):
            for j in range(n_r):
                R2 = (r[i]**2 + r[j]**2 + 2*r[i]*r[j]*x)/4
                rho = np.sqrt(r[i]**2 + r[j]**2 - 2*r[i]*r[j]*x)
                out[i, j, :, j] = np.tensordot(2*np.pi*w*c[i]*c[j]*np.exp(-R2/(2*b**2))*np.sinc(k*rho/np.pi), two, 1)
        return out*self.on[:, None]

    def overlap(self, phi, f):
        """The correlator 2 <S|psi> from the amplitude f of psi for the source S with the function phi."""
        return 8*np.pi*np.einsum('nxaybm,nxaybm,abm->', phi, f, self.weight, optimize=True)

    def interaction(self, f):
        """v f."""
        if self.v.ndim == 1:
            return self.v[:, None, None, None, None, None]*f
        c = np.einsum('nxaybm,Labm,abm->Lnxayb', f, self.cg, self.weight, optimize=True)
        return np.einsum('Ln,Lnxayb,Labm->nxaybm', self.v, c, self.cg, optimize=True)


def solve_time(K, sources, dt, n_steps, tol=1e-12, terms=ALL):
    """The correlators with the index (step, sink, source) from the integral equation with the trapezoidal rule.

    The error is a series in dt^2. The equation at every step is implicit, since K(0) is not zero, and is solved with GMRES. dt may be complex.
    With terms=DISCONNECTED the result is the correlator of two deuterons that do not interact.
    """
    g = [K.propagators(n*dt) for n in range(n_steps + 1)]
    size = np.prod(K.shape)
    A = LinearOperator((size, size), dtype=complex,
                       matvec=lambda x: x + 0.5j*dt*K.apply(0, K.interaction(x.reshape(K.shape)), g[0], terms).ravel())
    out = np.empty((n_steps + 1, len(sources), len(sources)), complex)
    for s, phi in enumerate(sources):
        past = []
        for n in range(n_steps + 1):
            f = K.apply(0, phi/2, g[n], terms)
            for q, y in enumerate(past):
                f += -1j*dt*(0.5 if q == 0 else 1.0)*K.apply(0, y, g[n - q], terms)
            if n:
                f, info = gmres(A, f.ravel(), rtol=tol, atol=0, restart=60)
                if info:
                    raise RuntimeError("the linear equation of one time step is not converged")
                f = f.reshape(K.shape)
            past.append(K.interaction(f))
            out[n, :, s] = [K.overlap(x, f) for x in sources]
    return out


def extrapolate(results):
    """Extrapolation in dt^2 from runs in which dt is divided by two each time, at the times of the first run."""
    rows = [x[::2**k] for k, x in enumerate(results)]
    while len(rows) > 1:
        order = 4**(len(results) - len(rows) + 1)
        rows = [(order*b - a)/(order - 1) for a, b in zip(rows, rows[1:])]
    return rows[0]


class Resolvent:
    """The Fourier transform of the integral equation at the complex energy z in MeV with Re z < e_min.

    e_min is the lowest energy of four nucleons without the contact interaction. The integral over s = i t is divided into intervals whose
    lengths increase by the factor ratio, with n_gauss nodes in each.
    """

    def __init__(self, K, z, terms=ALL, n_gauss=4, ratio=3.0, cut=30.0):
        low, high = (4*x for x in (min(e[0] for e, _ in K.levels), max(e[-1] for e, _ in K.levels)))
        if np.real(z) >= low:
            raise ValueError("the real part of the energy has to be below that of four nucleons without the contact interaction")
        edges = [1/high]
        while edges[-1] < cut/(low - np.real(z)):
            edges.append(edges[-1]*ratio)
        edges = np.array([0.0] + edges)
        x, w = np.polynomial.legendre.leggauss(n_gauss)
        half = np.diff(edges)[:, None]/2
        self.s, weights = (edges[:-1, None] + half*(1 + x)).ravel(), (half*w).ravel()
        self.K, self.z, self.terms = K, z, terms
        self.weights = -weights*np.exp(z*self.s)
        self.g = [K.propagators(-1j*s) for s in self.s]
        if getattr(K, 'precision', None) is np.float32:
            self.g = [g.astype(np.float32) for g in self.g]
        self.applications = 0

    def free(self, f):
        """The resolvent (z - H_0)^-1 in place of K(t)."""
        self.applications += 1
        f = f.astype(np.result_type(self.g[0], np.complex64 if np.iscomplexobj(f) else np.float32))
        return sum(w*self.K.apply(0, f, g, self.terms) for w, g in zip(self.weights, self.g))

    def correlator(self, sources, tol=1e-9, restart=60):
        """2 <S'| (1 - P_13) (z - H)^-1 |S> for all pairs of sources, from -i int dt exp(i z t) of the correlator."""
        K, size, out = self.K, np.prod(self.K.shape), []
        A = LinearOperator((size, size), dtype=complex, matvec=lambda x: x - self.free(K.interaction(x.reshape(K.shape))).ravel())
        for phi in sources:
            f, info = gmres(A, self.free(phi/2).ravel(), rtol=tol, atol=0, restart=restart, maxiter=20)
            if info:
                raise RuntimeError("the linear equation is not converged")
            out.append([K.overlap(x, f.reshape(K.shape)) for x in sources])
        return np.array(out).T

    def eigenvalue(self, start=None, tol=1e-7):
        """The largest eigenvalue of (z - H_0)^-1 v for real z. A bound state has the energy z if it is 1."""
        K, size = self.K, np.prod(self.K.shape)
        A = LinearOperator((size, size), dtype=float, matvec=lambda x: self.free(K.interaction(x.reshape(K.shape))).ravel())
        start = np.zeros(K.shape) if start is None else start
        if not start.any():
            r = K.r/5
            start[:, :, 0, :, 0, 0] = np.einsum('i,j,k->ijk', *(3*[r*np.exp(-r)]))
        w, x = eigs(A, 1, which='LR', v0=start.ravel(), tol=tol, ncv=12)
        return w[0].real, x[:, 0].real.reshape(K.shape)


def ground_state(K, e_0, e_1, terms=ALL, tol=1e-5, max_iter=12, **options):
    """The lowest energy of the four nucleons from the secant method for the eigenvalue 1, and the amplitude f."""
    x = None
    values = []
    for e in (e_0, e_1):
        w, x = Resolvent(K, e, terms, **options).eigenvalue(x)
        values.append((e, w - 1))
    for _ in range(max_iter):
        (a, u), (b, v) = values[-2:]
        e = b - v*(b - a)/(v - u)
        if abs(e - b) < tol:
            return e, x
        w, x = Resolvent(K, e, terms, **options).eigenvalue(x)
        values.append((e, w - 1))
    raise RuntimeError("the energy is not converged")


def trap_effective_range(e_rel, trap, m_n=M_N):
    """k cot(delta) in fm^-1 and k^2 in fm^-2 of two deuterons from their relative energy in the trap.

    The two deuterons have the mass 2 m each and the reduced mass m. The formula is that of two particles in a harmonic trap with an interaction of short range.
    """
    length = HBARC/np.sqrt(m_n*trap)
    x = e_rel/(2*trap)
    return -2/length*gamma(0.75 - x)/gamma(0.25 - x), 2*m_n*e_rel/HBARC**2
