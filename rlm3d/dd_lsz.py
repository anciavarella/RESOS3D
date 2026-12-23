"""LSZ reduction for two deuterons with total spin 2 and total L = 0 on the lattice.

The interpolating operator creates two pairs, each at one point, with the wavefunction chi_k = phi(R) j_0(k rho), where R is the center of the pairs and rho their
distance. The source contains the couplings of both pairs, and phi is a Gaussian of width b. In the sink phi = 1, so that the total momentum is zero. The
relative energy z of the correlator is then well defined without a confinement of the center of mass. The matrices

    D_{k'k}(z) = <chi_k'|C C (1 - P_13) (z - H)^-1 C C|chi_k> ,    D_disc without the exchange of nucleons,

are obtained from the integral equation of dd_integral.py. With the overlaps M_{k'k} = <chi_k'|chi_k>, the amputated amplitude is

    T = M D_disc^-1 (D - D_disc) D_disc^-1 M / int d^3R phi(R) .

For equal momenta the propagator of two deuterons is tau_2 = D_disc/M, which has the pole Z^2/(z - E_k) with E_k = 2 E_d + k^2/(2 m). Both E_d and Z^2 are measured from it.
The amplitude f = -(m/2 pi) Z^2 T at the momentum of the energy is obtained with a polynomial in k^2 and k'^2.

Status (2026-12-23). This module is not validated and has no tests. The amplitude depends strongly on N_r and on the degree of the polynomial, and it is not to be used for
results. The work was stopped, since the integral equation is not a propagation of operators.
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import eval_legendre

from .basis import HBARC
from .dd_integral import ALL, DISCONNECTED, Resolvent


def momenta(p, number):
    """k_n = n pi/rho_max with the largest distance rho_max of the pairs for R = 0."""
    return np.arange(1, number + 1)*np.pi/(2*(p.n_r + 1)*p.a)


class Waves:
    """The wavefunctions chi_k of two pairs. b is the width of the center of mass, or None for the total momentum zero."""

    def __init__(self, K, ks, b=None, n_theta=48, d=None):
        p, r = K.p, K.r
        x, w = np.polynomial.legendre.leggauss(n_theta)
        plus, minus = (r[:, None, None]**2 + r[None, :, None]**2 + s*2*r[:, None, None]*r[None, :, None]*x for s in (1, -1))
        phi = 1.0 if b is None else np.exp(-plus/(8*b**2))
        if d is not None:
            phi = phi*np.exp(-minus/(2*d**2))
        self.chi = np.array([phi*np.sinc(k*np.sqrt(minus)/np.pi) for k in ks])          # index (k, r, r', angle)
        self.measure = 8*np.pi**2*(p.a*r**2)[:, None, None]*(p.a*r**2)[None, :, None]*w
        self.volume = None if b is None else (2*np.pi)**1.5*b**3
        L = np.arange(2*p.l_max + 1)
        c = (K.v if K.v.ndim == 2 else np.tile(K.v, (len(L), 1)))*p.a*r**2               # C(L, r)
        P = np.array([eval_legendre(q, x) for q in L])
        chi_L = np.einsum('knmq,Lq,q,L->kLnm', self.chi, P, w, L + 0.5, optimize=True)
        s = np.einsum('kLnm,Ln,Lm,Lq->knmq', chi_L, c, c, P, optimize=True)
        Y = K.harmonics(np.arccos(x))
        two = 2*np.pi*np.einsum('m,amq,bmq,q->qabm', K.sign, Y, Y, w)
        i = np.arange(p.n_r)
        self.phi = np.zeros((len(ks),) + K.shape)
        for q in range(len(ks)):
            self.phi[q][:, i, :, i] = np.tensordot(s[q].transpose(1, 0, 2), two, 1)*K.on

    def overlap(self, other):
        return np.einsum('knmq,lnmq,nmq->kl', self.chi, other.chi, self.measure, optimize=True)


def solve(R, waves, sinks, tol=1e-7, restart=80):
    """The matrix D(z) with the index (sink, source) for the resolvent R, and the number of applications of the kernel."""
    K, size, out = R.K, np.prod(R.K.shape), []
    kind = float if np.isrealobj(R.weights) else complex
    A = LinearOperator((size, size), dtype=kind, matvec=lambda x: x - R.free(K.interaction(x.reshape(K.shape))).ravel())
    for phi in waves.phi:
        f, info = gmres(A, R.free(phi/2).ravel(), rtol=tol, atol=0, restart=restart, maxiter=5)
        if info:
            raise RuntimeError("the linear equation is not converged")
        out.append([K.overlap(x, f.reshape(K.shape))/2 for x in sinks.phi])
    return np.array(out).T


def correlators(K, z, waves, sinks, n_gauss=4, ratio=3.0, cut=22.0, tol=1e-7):
    """D and D_disc at the total energy z in MeV."""
    return [solve(Resolvent(K, z, t, n_gauss, ratio, cut), waves, sinks, tol) for t in (ALL, DISCONNECTED)]


def amputate(D, D_disc, M, volume):
    """T of the module docstring in MeV^-1 fm^3/(MeV^2 fm^6), and tau_2^-1 for each momentum."""
    X = M @ np.linalg.inv(D_disc)
    return X @ (D - D_disc) @ np.linalg.inv(D_disc) @ M/volume, np.diag(X)


def threshold(z, ks, inverse, m_n, degree=2, number=None):
    """The energy 2 E_d and Z^2 from tau_2^-1 as a function of z - k^2/(2 m), from the points with the smallest distance to the zero.

    z and inverse may contain several energies, with the index (energy, momentum) of inverse.
    """
    x = np.ravel(np.asarray(z)[..., None] - HBARC**2*np.asarray(ks)**2/(2*m_n))
    y = np.ravel(inverse)
    order = np.argsort(np.abs(y))[:number or degree + 3]
    x, y = x[order], y[order]
    c = np.polynomial.polynomial.polyfit(y, x, degree)          # the inverse function, so that the zero is the constant
    return c[0], c[1]


def on_shell(T, ks, k2, number=3):
    """T at the squared momentum k2 of both states from the polynomial through the first momenta."""
    x = np.asarray(ks)[:number]**2
    w = np.array([np.prod([(k2 - x[j])/(x[i] - x[j]) for j in range(number) if j != i]) for i in range(number)])
    return w @ T[:number, :number] @ w


def k_cot_delta(T, ks, z, e_0, Z2, m_n, number=3):
    """k cot(delta) in fm^-1 and k^2 in fm^-2 at the total energy z, relative to the threshold e_0 of the lattice."""
    k2 = 2*m_n*(z - e_0)/HBARC**2
    f = -m_n/(2*np.pi*HBARC**2)*Z2*on_shell(T, ks, k2, number)
    k = np.sqrt(k2 + 0j)
    return 1/f + 1j*k, k2
