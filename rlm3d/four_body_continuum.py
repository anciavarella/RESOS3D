"""Scattering of two deuterons with total spin 2 in the continuum with contact interactions of zero range.

The equation is that of dd_integral.py for the total momentum zero, in momentum space. The amplitude F(q_2, q_4) = C psi(y, y, q_2, q_4) of a pair with
two further nucleons depends on Q = q_2 + q_4 and p = (q_2 - q_4)/2. In the units m = gamma = 1,

    tau^-1 F(Q, p) = int d^3p' F(Q, p')/(z - Q^2/2 - p^2 - p'^2) - int d^3Q' G_0 [F(Q', q_2 - Q'/2) + F(Q', q_4 - Q'/2)] ,

with tau^-1 = (1 - sqrt(Q^2/2 + p^2 - z))/(4 pi) and the measure d^3p/(2 pi)^3. The first term is the interaction of the other pair, and it conserves Q. The
second term is the exchange of a nucleon. The incoming wave of two deuterons is separated from F, and the remainder has a pole only at the momentum of the
energy. All integration momenta are multiplied by exp(-i angle), so that this pole and the cut of the breakup are not on the path of integration, and the equation can be
solved at real energies. The result does not depend on the angle. No three-body or four-body parameter is required for spin 2.

Status (2026-12-23). This module has no tests. The scattering length is 0.60 a_t. Above the threshold of the breakup, |S| changes by a few percent with the grid and the angle.
"""
import numpy as np

from .basis import HBARC, M_N
from .tuning import E_DEUTERON


def _barycentric(nodes, x):
    """Matrix of the polynomial interpolation from the nodes to the points x."""
    d = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(d, 1.0)
    w = 1/np.prod(d/np.abs(d).max(), axis=1)
    e = x[..., None] - nodes
    e[np.abs(e) < 1e-14] = 1e-14
    t = w/e
    return t/t.sum(-1, keepdims=True)


class TwoDeuterons:
    """The S wave with n_Q and n_p momenta, n_y angles between Q and p, and n_c angles in the exchange term."""

    def __init__(self, n_Q=24, n_p=20, n_y=4, n_c=20, scale=(0.7, 1.5), angle=0.0, m_n=M_N, energy=E_DEUTERON):
        self.gamma, self.unit = np.sqrt(-m_n*energy)/HBARC, -energy          # fm^-1 and MeV
        x, w = np.polynomial.legendre.leggauss(n_Q)
        self.Q, self.wQ = scale[0]*(1 + x)/(1 - x), scale[0]*2*w/(1 - x)**2
        self.t, w = np.polynomial.legendre.leggauss(n_p)
        self.scale_p = scale[1]
        self.p, self.wp = scale[1]*(1 + self.t)/(1 - self.t), scale[1]*2*w/(1 - self.t)**2
        y, w = np.polynomial.legendre.leggauss(2*n_y)
        self.y, self.wy = y[n_y:], w[n_y:]                                     # F is even in y, and the weights have the sum 1
        self.c, self.wc = np.polynomial.legendre.leggauss(n_c)
        self.shape = (n_Q, n_p, n_y)
        self.phase = np.exp(-1j*angle)

    @staticmethod
    def _average(z, Q, p2, Qp, p, c, c_p):
        """The average of G_0 over the azimuth of Q' about the axis q_2, for the angles c of Q' and c_p of p."""
        A = z - Q**2/2 - 2*p2 - Qp**2 + 2*Qp*p*c*c_p
        B = 2*Qp*p*np.sqrt(np.maximum(1 - c**2, 0))*np.sqrt(np.maximum(1 - c_p**2, 0))
        return 1/(A*np.sqrt(1 - (B/A)**2 + 0j))

    def _exchange_geometry(self):
        Q, p, y = np.meshgrid(self.Q, self.p, np.concatenate([self.y, -self.y]), indexing='ij')
        q2 = np.sqrt(Q**2/4 + p**2 + Q*p*y)
        return Q, p, q2, np.clip((p + Q*y/2)/q2, -1, 1)                       # the angle between p and q_2

    def solve(self, z, k):
        """F without the incoming wave at the energy z for the incoming momentum k, which may be complex."""
        n_Q, n_p, n_y = self.shape
        size, u = n_Q*n_p*n_y, self.phase
        Q, p, q2, c_p = self._exchange_geometry()
        A = np.zeros((size, size), complex)
        rhs = np.zeros(self.shape, complex)
        for c, wc in zip(self.c, self.wc):
            pp2 = (u*q2)**2 - u*q2*k*c + k**2/4
            term = wc/2*8*np.pi/(pp2 + 1)*self._average(z, u*Q, (u*p)**2, k, u*p, c, c_p)
            rhs += term[:, :, :n_y] + term[:, :, n_y:]
        q2, c_p, Q, p = (x.reshape(-1, 2*n_y) for x in (q2, c_p, Q, p))
        for j, (Qp, w) in enumerate(zip(self.Q, self.wQ)):
            pp = np.sqrt(np.maximum(q2[..., None]**2 - q2[..., None]*Qp*self.c + Qp**2/4, 1e-24))
            angle = np.clip((q2[..., None]*self.c - Qp/2)/pp, -1, 1)
            t = (pp - self.scale_p)/(pp + self.scale_p)
            G = self._average(z, u*Q[..., None], (u*p[..., None])**2, u*Qp, u*p[..., None], self.c, c_p[..., None])
            G = G*self.wc*w*Qp**2*u**3/(4*np.pi**2)
            part = np.einsum('iyc,iyca,iycb->iyab', G, _barycentric(self.t, t), _barycentric(self.y**2, angle**2), optimize=True)
            part = part[:, :n_y] + part[:, n_y:]
            A[:, j*n_p*n_y:(j + 1)*n_p*n_y] = part.reshape(size, -1)
        i = np.arange(size).reshape(self.shape)
        for a in range(n_Q):
            x = (u*self.p)**2
            e = z - (u*self.Q[a])**2/2 - x
            A[i[a].ravel(), i[a].ravel()] += np.repeat((1 - np.sqrt(-e + 0j))/(4*np.pi), n_y)
            other = self.wp*self.p**2*u**3/(2*np.pi**2)/(e[:, None] - x)
            # The integral for F = 1/(p^2 + 1) is known, and its error on the grid is removed. The deuteron then has the exact energy
            exact = -1/(4*np.pi*(1 + np.sqrt(-e + 0j)))
            error = (exact - other @ (1/(x + 1)))*(x + 1)
            A[i[a].ravel(), i[a].ravel()] -= np.repeat(error, n_y)
            for b in range(n_y):
                A[np.ix_(i[a, :, b], i[a].ravel())] -= (other[:, :, None]*self.wy).reshape(n_p, -1)
        return np.linalg.solve(A, rhs.ravel()).reshape(self.shape)

    def _overlap(self, Q, p, y, k, n=16):
        """The average over the direction of k of the product of the wavefunctions phi of the two deuterons of the final state."""
        c, wc = np.polynomial.legendre.leggauss(n)
        out = 0
        q, r = (np.sqrt(Q**2/4 + p**2 + s*Q*p*y + 0j) for s in (1, -1))            # p2 = Q/2 + p, n1 = Q/2 - p
        cos = (Q**2/4 - p**2)/(q*r)
        for x, w in zip(c, wc):
            a = q**2 - q*k*x + k**2/4 + 1
            A = r**2 + r*k*x*cos + k**2/4 + 1
            B2 = (r*k)**2*(1 - x**2)*(1 - cos**2)
            out = out + w/2*8*np.pi/(a*A*np.sqrt(1 - B2/A**2 + 0j))
        return out

    def amplitude(self, z):
        """The scattering amplitude f in units of 1/gamma at the energy z (units gamma^2/m) and the momentum of this energy."""
        k = np.sqrt(2*(z + 2) + 0j)
        F = self.solve(z, k)
        Q, p, y = np.meshgrid(self.Q, self.p, self.y, indexing='ij')
        w = np.einsum('i,j,k->ijk', self.wQ*self.Q**2, self.wp*self.p**2, self.wy)/(4*np.pi**4)
        phase = self.phase
        T = -2*np.sum(w*phase**6*F*self._overlap(phase*Q, phase*p, y, k))
        u, wu = np.polynomial.legendre.leggauss(16)
        P, U = np.meshgrid(phase*self.p, u, indexing='ij')
        inc = -8*np.pi/(P**2 + 1)
        T -= 2*np.sum(self.wp[:, None]*self.p[:, None]**2*phase**3*wu/(4*np.pi**2)*inc*self._overlap(k, P, U, k))
        return -T/(2*np.pi), k

    def k_cot_delta(self, energy):
        """k cot(delta) in fm^-1, S, and k in fm^-1 at the energy (MeV) relative to the threshold of two deuterons, with Im energy >= 0
        or a positive angle."""
        f, k = self.amplitude(-2 + energy/self.unit)
        return (1/f + 1j*k)*self.gamma, 1 + 2j*k*f, k*self.gamma
