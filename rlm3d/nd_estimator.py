"""LSZ reduction for the scattering of a neutron and a deuteron in the exact reference (Stage 12).

The interpolating operator creates a pair 3S1 at the point x and a neutron at the point y with the function
F_k = phi_0s(R) j_0(k rho), R = (2 x + y)/3, rho = |y - x|, multiplied by the coupling C(x) of the contact
interaction. The propagator of the pair and the nucleon is

    D_k'k(E) = <F_k'| C |F_k> + <F_k'| C G(E) C |F_k>,

where G contains the antisymmetric states of three nucleons. In D_disc only the nucleons of the pair interact.
The amputated amplitude is T(k', k; E) = (D - D_disc)_k'k/(tau(k') tau(k)). The pair propagator tau has the pole of
the deuteron with the residue Z, and the scattering amplitude is f = -(2 m/3) Z T/(2 pi) at the momentum of the
energy. On the lattice 1/tau is replaced by a matrix (amplitude). The formulas are derived in writeup/nd_estimator_note.tex.

Energies are relative to the threshold, i.e. to the energy of the deuteron plus 3 omega/2.
"""
import math

import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import LinearOperator, cg

from .angular import w3j
from .basis import HBARC
from .exact3b import ThreeNucleons


def lanczos(apply, v, left, n_steps):
    """Coefficients (norm, alpha, beta) of the Lanczos recursion from v and the overlaps left . q_j.

    With them <left|(z - H)^-1|v> is known at every z (resolvent). The vectors are not stored.
    """
    norm = np.linalg.norm(v)
    q, last = v/norm, np.zeros_like(v)
    alpha, beta, overlap = [], [], []
    b = 0.0
    for _ in range(n_steps):
        overlap.append(left @ q)
        w = apply(q)
        w -= b*last
        a = float(w @ q)
        w -= a*q
        b = float(np.linalg.norm(w))
        alpha.append(a)
        beta.append(b)
        last, q = q, w/b
    return norm, np.array(alpha), np.array(beta), np.array(overlap)


def resolvent(coefficients, z, n=None):
    """<left|(z - H)^-1|v> for all rows of left, after n steps of the recursion."""
    norm, alpha, beta, overlap = coefficients
    n = len(alpha) if n is None else n
    band = np.zeros((3, n), complex)
    band[0, 1:] = band[2, :-1] = -beta[:n - 1]
    band[1] = z - alpha[:n]
    e = np.zeros(n, complex)
    e[0] = norm
    return overlap[:n].T @ la.solve_banded((1, 1), band, e)


class NeutronDeuteron:
    """The correlators of the interpolating operators with the relative momenta k (fm^-1) in the quartet channel."""

    def __init__(self, p, momenta, n_z=240):
        self.T = T = ThreeNucleons(p, "quartet")
        self.p, self.k = p, np.asarray(momenta, float)
        r, L = T.r, np.arange(p.l_max + 1)
        z, w = np.polynomial.legendre.leggauss(n_z)
        P = np.array([np.polynomial.legendre.Legendre.basis(int(q))(z) for q in L])*np.sqrt(2*L + 1)[:, None]*w
        b2 = HBARC**2/(3*p.m_n*p.omega)
        x, y = r[:, None, None], r[None, :, None]
        R2 = (4*x**2 + y**2 + 4*x*y*z)/9
        rho = np.sqrt(np.maximum(x**2 + y**2 - 2*x*y*z, 0))
        cm = (np.pi*b2)**-0.75*np.exp(-R2/(2*b2))
        # amplitudes F[k, x, y, l] for the normalized states of the point x, the radius y, and the angular momentum l
        self.F = np.array([2*np.pi*np.einsum('xyz,lz->xyl', cm*np.sinc(k*rho/np.pi), P) for k in self.k])
        self.F *= (r*math.sqrt(p.a))[None, None, :, None]
        self.measure = p.a*r**2
        g = np.array([math.sqrt((2*a + 1)*(2*b + 1))*w3j(a, b, c, 0, 0, 0) for a, b, c in T.t.tolist()])
        self.pair = g/math.sqrt(4*math.pi)
        self.norm = np.einsum('kxyl,qxyl,x->kq', self.F, self.F, self.measure)
        self.set_coupling(np.broadcast_to(p.c_s, len(r)) + np.broadcast_to(p.c_t, len(r)))

    def set_coupling(self, c):
        """Coupling of 3S1 in the Hamiltonian and in the sources, as C(x) or as C(L, x) for the angular momentum L."""
        self.c = np.broadcast_to(c, (self.p.l_max + 1, self.p.n_r))
        self.T.set_contact([self.c])
        self.contact = np.einsum('kxyl,qxyl,x,lx->kq', self.F, self.F, self.measure, self.c)
        self.sources = np.array([self.vector(self.c.T[:, None]*F) for F in self.F])
        return self

    def vector(self, F):
        """F(x, y) for the nucleons 1 and 2 at x with the isospin 0 of the pair, and the nucleon 3 at y."""
        v = np.zeros(self.T.shape)
        for n in range(self.p.n_r):
            v[n, n, :, :, 0] = F[n][:, self.T.t[:, 2]]*self.pair
        return v.ravel()

    def run(self, n_steps, n_disc=None):
        """The Lanczos recursions for all sources, for the full and for the disconnected correlator."""
        T = self.T
        self.full, self.disc = [], []
        for v in self.sources:
            self.full.append(lanczos(lambda x: T.antisymmetrize(T.apply(x)), T.antisymmetrize(v), self.sources,
                                     n_steps))
            self.disc.append(lanczos(lambda x: T.apply(x, 1), v, self.sources, n_disc or n_steps))
        return self

    def propagators(self, E, e_d, n=None):
        """D and D_disc in MeV fm^3 at the complex energy E above the threshold with the deuteron at e_d."""
        z = E + e_d + 1.5*self.p.omega
        # the projector on antisymmetric states is one third of the sum over the cyclic permutations
        full = 3*np.array([resolvent(c, z, n) for c in self.full]).T
        disc = np.array([resolvent(c, z, n) for c in self.disc]).T
        return self.contact + full, self.contact + disc

    # couplings ---------------------------------------------------------------------------------------

    def spectator_coupling(self, i=0, rtol=1e-8, by_l=False):
        """Coupling C(x) for which the pair and a free nucleon with the momentum k_i have a level at E = 3 k_i^2/(4 m).

        The condition is C(x)^-1 F_k = G_0 F_k at the energy of the deuteron plus 3 k^2/(4 m) + 3 omega/2, where G_0
        is the resolvent without the contact interaction. It is projected onto F_k in the coordinates of the nucleon,
        so that one value for each radius of the pair is obtained, or one value for each angular momentum L of the
        pair and each radius if by_l is True. The energy has to be below all levels of H_0.
        """
        from .tuning import E_DEUTERON
        T, F = self.T, self.F[i]
        z = E_DEUTERON + 0.75*self.k[i]**2*HBARC**2/self.p.m_n + 1.5*self.p.omega
        v = self.vector(F)
        op = LinearOperator((T.dim,)*2, matvec=lambda x: T.apply(x.ravel(), 0) - z*x.ravel(), dtype=float)
        d = 1/(T.diagonal() - z)
        x, info = cg(op, v, rtol=rtol, maxiter=5000, M=LinearOperator((T.dim,)*2, matvec=lambda x: d*x.ravel()))
        if info:
            raise RuntimeError("the energy is not below the levels without the contact interaction")
        x = x.reshape(T.shape)
        which = np.eye(self.p.l_max + 1)[T.t[:, 2]]
        loop = np.array([np.einsum('yt,yt,t,tl->l', x[n, n, :, :, 0], F[n][:, T.t[:, 2]], self.pair, which)
                         for n in range(self.p.n_r)]).T
        norm = np.sum(F**2, axis=1).T
        if not by_l:
            loop, norm = loop.sum(axis=0), norm.sum(axis=0)
        return -norm*self.measure/loop

    # other interpolating operators -----------------------------------------------------------------

    def extended_pairs(self, energies, rtol=1e-8):
        """The states (e_i - H_0)^-1 C|F_i>, i.e. a pair of finite size and a nucleon, one for each momentum.

        H_0 contains the kinetic energy and the penalty. The energies are absolute and below all levels of H_0. At the
        energy of the deuteron and the nucleon the state is the product of the deuteron on the lattice, the nucleon, and
        the 0s state of the center of mass. At a lower energy the pair is smaller than the deuteron.
        """
        T, out = self.T, []
        for e, v in zip(np.broadcast_to(energies, len(self.k)), self.sources):
            d = 1/(T.diagonal() - e)
            x, info = cg(LinearOperator((T.dim,)*2, matvec=lambda x: T.apply(x.ravel(), 0) - e*x.ravel(), dtype=float),
                         -v, rtol=rtol, maxiter=5000,
                         M=LinearOperator((T.dim,)*2, matvec=lambda x: d*x.ravel(), dtype=float))
            if info:
                raise RuntimeError("the energy is not below the levels without the contact interaction")
            out.append(x)
        return np.array(out)

    def run_operator(self, S, n_steps):
        """The Lanczos recursions for the sources S of another operator, and their overlaps with C|F_k>."""
        T, both = self.T, np.concatenate([S, self.sources])
        return ([lanczos(lambda x: T.antisymmetrize(T.apply(x)), T.antisymmetrize(v), S, n_steps) for v in S],
                [lanczos(lambda x: T.apply(x, 1), v, both, n_steps) for v in S])

    def operator_amplitude(self, E, e_0, recursions, n=None):
        """T(k', k; E) from the sources S of run_operator.

        With X = <F|C G_12(E)|S> the amplitude is M X^-T (D^S - D^S_disc) X^-1 M, and X = D_disc for the source C|F_k>.
        The amplitude depends on the operator by terms proportional to E - E_k, which are zero on shell.
        """
        z, m = E + e_0 + 1.5*self.p.omega, len(self.k)
        full = 3*np.array([resolvent(c, z, n) for c in recursions[0]]).T
        disc = np.array([resolvent(c, z, n) for c in recursions[1]]).T
        P = np.linalg.solve(disc[m:], self.norm)
        T = P.T @ (full - disc[:m]) @ P
        return (T + T.T)/2

    def overlap(self, bound):
        """Overlap Z of the pair operator with the deuteron on the lattice for each momentum.

        bound contains the states of extended_pairs at the energies of poles. In the continuum the result is overlap of
        ThreeBody, and it is larger if l_max does not resolve the pair at a distance from the origin.
        """
        return np.einsum('ij,ij->i', bound, self.sources)**2/np.einsum('ij,ij->i', bound, bound)/np.diag(self.norm)

    def level(self, i, e_0, start, eps=0.5, h=0.02, n_iter=10):
        """Energy at which the diagonal element i of M D_disc^-1 M is zero, from its value and slope at a distance eps.

        It is the energy of the deuteron and the nucleon with the momentum k_i on the lattice relative to e_0.
        """
        def f(E):
            return (self.norm @ np.linalg.solve(self.propagators(E, e_0)[1], self.norm))[i, i]
        E = start
        for _ in range(n_iter):
            z = E + 1j*eps
            E = (z - 2*h*f(z)/(f(z + h) - f(z - h))).real
        return E

    # LSZ reduction -------------------------------------------------------------------------------------

    def poles(self, exact, e_d, E=-1 + 1j):
        """Energies of the pair and the nucleon for each k relative to e_d, from D_disc = <k|k> tau near its pole.

        The part of the pair propagator without the pole is taken from the continuum (exact is a ThreeBody).
        """
        tau = np.diag(self.propagators(E, e_d)[1])/np.diag(self.norm)
        regular = 1/exact.pair_propagator(self.k, E) - (E - self.kinetic())/exact.overlap()
        return E - exact.overlap()*(1/tau - regular)

    def kinetic(self):
        return 0.75*self.k**2*HBARC**2/self.p.m_n

    def threshold(self, exact, e_d):
        """Energy e_0 of the pair and the nucleon at k = 0 relative to 3 omega/2, and the slope in 3 k^2/(4 m).

        Both are fitted to the poles, and e_0 replaces the energy of the deuteron. The slope is 1 in the continuum.
        """
        slope, shift = np.polyfit(self.kinetic(), self.poles(exact, e_d).real, 1)
        return e_d + shift, slope

    def amplitude(self, E, e_0, diagonal=False, n=None):
        """Matrix T(k', k; E) in 1/(MeV fm^3), with the propagator of the pair measured in D_disc.

        The states of the momenta are not eigenstates of the pair and the nucleon on the lattice, so D_disc is not
        diagonal. The matrix P = M D_disc^-1, where M contains the overlaps of the states, replaces 1/tau. With
        diagonal = True only the diagonal elements are used.
        """
        D, disc = self.propagators(E, e_0, n)
        if diagonal:
            P = np.diag(np.diag(self.norm)/np.diag(disc))
        else:
            P = np.linalg.solve(disc.T, self.norm.T).T
        T = P @ (D - disc) @ P.T
        return (T + T.T)/2

    def k_cot_delta(self, E, exact, T):
        """k cot(delta) in fm^-1 at the complex energy E from the matrix T at the fixed momenta.

        The exchange of a nucleon has a cut next to the physical energies. It is known and is subtracted before the
        interpolation in k^2 and k'^2 to the momentum of the energy.
        """
        return on_shell(self.k, E, exact, T)


def on_shell(k, E, exact, T):
    """k cot(delta) from the matrix T(k', k; E) by interpolation of T - B, where B is the exchange of a nucleon."""
    kz = exact.momentum(E)
    x = np.asarray(k)**2
    weights = np.array([np.prod([(kz**2 - x[j])/(x[i] - x[j]) for j in range(len(x)) if j != i])
                        for i in range(len(x))])
    rest = weights @ (T - exact.exchange_amplitude(k, k, E)) @ weights
    f = exact.scattering_amplitude(rest + exact.exchange_amplitude(kz, kz, E)[0, 0])
    return 1/f + 1j*kz


def on_shell_exchange(k, E, exact, T, nodes=(0.0, 0.3)):
    """k cot(delta) from the matrix T(k', k; E), with the functions B(k, q) for the dependence on the momentum.

    In T - B = B tau B + ... every external momentum enters through the exchange B(k, q) with an internal momentum q. The
    remainder is therefore a sum of products B(k', q) M(q, q') B(q', k), where M is not known. It is fitted with q equal to
    the momentum of the energy, where tau has its pole, and to the nodes (fm^-1). A polynomial in k^2 (on_shell) converges
    only for k below about the binding momentum of the deuteron. The number of nodes is smaller than that of the
    momenta, and the weights are obtained with least squares.
    """
    kz = exact.momentum(E)
    q = np.array([kz, *np.maximum(nodes, 1e-3)])
    weights = exact.exchange_amplitude(kz, q, E)[0] @ np.linalg.pinv(exact.exchange_amplitude(k, q, E))
    rest = weights @ (T - exact.exchange_amplitude(k, k, E)) @ weights
    f = exact.scattering_amplitude(rest + exact.exchange_amplitude(kz, kz, E)[0, 0])
    return 1/f + 1j*kz


def on_shell_weights(k, E, exact, deuteron=False, nodes=(0.0, 0.3)):
    """The weights w and the constant c with f = exact.scattering_amplitude(w T w) + c at the momentum of the energy.

    For the pair operator at one point this is on_shell_exchange. With deuteron = True, T is the amplitude of sources with the wavefunction of the deuteron (extended_pairs), for which the external momenta enter through the functions
    b(k, q) and the exchange of a nucleon has a different form (three_body_continuum.py). These functions do not depend on the energy, and the interpolation remains accurate for a larger epsilon.
    """
    kz = exact.momentum(E)
    q = np.array([kz, *np.maximum(nodes, 1e-3)])
    if deuteron:
        w = exact.deuteron_vertex(kz, q)[0] @ np.linalg.pinv(exact.deuteron_vertex(k, q))
        known = exact.deuteron_exchange(k, k, E)
    else:
        w = exact.exchange_amplitude(kz, q, E)[0] @ np.linalg.pinv(exact.exchange_amplitude(k, q, E))
        known = exact.exchange_amplitude(k, k, E)
    return w, exact.scattering_amplitude(exact.exchange_amplitude(kz, kz, E)[0, 0] - w @ known @ w)


def effective_range(E, values, exact):
    """The scattering length and the effective range in fm from k cot(delta) = -1/a + r k^2/2 at complex energies.

    The two real parameters are fitted with least squares to the real and the imaginary parts. exact is a ThreeBody, of which only
    the relation of k and E is used. This continues the results at E + i epsilon to real energies.
    """
    x = exact.momentum(np.asarray(E))**2/2
    A = np.stack([np.ones(len(x)), x], axis=1)
    c = np.linalg.lstsq(np.concatenate([A.real, A.imag]), np.concatenate([np.real(values), np.imag(values)]), rcond=None)[0]
    return -1/c[0], c[1]
