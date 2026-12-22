"""Exact two-nucleon reference with one pion exchange, for 1S0 and for 3S1 coupled to 3D1.

The states are |n1 l1, n2 l2; Lambda, S; J J_z> with the total orbital angular momentum Lambda of the
two nucleons about the origin. For 1S0, J = S = 0 and Lambda = 0. For 3S1, J = S = 1 and Lambda = 0, 1, 2. The
value Lambda = 1 with even parity does not occur if the center of mass is in an s state. It is coupled by the
tensor force in the truncated basis and is therefore included. Both channels are symmetric
under the exchange of the positions of the nucleons.

The states are ordered in blocks with n1 = 1, ..., N_r and n2 <= n1. Only the kinetic term couples different
blocks, so the Hamiltonian is block tridiagonal. The energies of the correlator are far below the
largest energies of the lattice. Therefore, the resolvent is computed with a Krylov space of
(H - sigma)^(-1), where sigma is below the spectrum, which gives all energies with one factorization.
"""
import numpy as np
import scipy.linalg as la
from scipy.special import sph_harm_y, spherical_jn

from .angular import cg
from .basis import HBARC, Mode, mode_index
from .continuum import SPIN_WAVES
from .ope import V_PI, w_t, w_y
from .sources import _pair_projections, cm_wavefunction, cm_width

SPIN = {"1S0": 0, "3S1": 1}


def _angular_channels(l_max, S):
    """The list of (l1, l2, Lambda) with even parity."""
    out = [(l, l, 0) for l in range(l_max + 1)]
    if S == 1:
        out += [(l, l, 1) for l in range(1, l_max + 1)] + [(l, l, 2) for l in range(1, l_max + 1)]
        out += [(l, l + 2, 2) for l in range(l_max - 1)] + [(l + 2, l, 2) for l in range(l_max - 1)]
    return out


class CoupledBasis:
    """Two nucleons in the channel 1S0 or 3S1, with one pion exchange if p.r_0 is given.

    The matrix elements are integrals over z = r1hat . r2hat. For a scalar operator the sum over J_z of
    the integrand is invariant under rotations, so it is evaluated with r1hat along the z axis
    and r2hat in the x-z plane.
    """

    def __init__(self, p, channel, n_quad=300):
        self.p, self.channel, S = p, channel, SPIN[channel]
        self.states = _angular_channels(p.l_max, S)
        self.waves = SPIN_WAVES[channel]
        self.r = p.a*np.arange(1, p.n_r + 1)
        self.strength = 1/(4*np.pi*p.a*self.r**2)       # as in RelativeBasis
        na = len(self.states)
        x, w = np.polynomial.legendre.leggauss(n_quad)
        x, w = (x + 1)/2, w/2
        self.x, self.z = x, 1 - 2*x**2
        self.comp = [(M, s) for M in range(-S, S + 1) for s in range(-S, S + 1)]    # (J_z, S_z)
        self.weight = 8*np.pi**2/(2*S + 1)*4*x*w        # the measure of the angles, with dz = 4 x dx
        th = np.arccos(self.z)
        psi = np.zeros((na, len(self.comp), n_quad))
        for i, (l1, l2, La) in enumerate(self.states):
            for k, (M, s) in enumerate(self.comp):
                m = M - s
                if abs(m) <= min(La, l2):
                    psi[i, k] = (cg(La, m, S, s, S, M)*np.sqrt((2*l1 + 1)/(4*np.pi))
                                 * cg(l1, 0, l2, m, La, m)*sph_harm_y(l2, m, th, 0.0).real)
        self.psi = psi
        # isometry from the states with n1 = n2 that are symmetric under exchange
        cols = []
        for i, (l1, l2, La) in enumerate(self.states):
            if l1 == l2 and La % 2 == 0:
                cols.append(np.eye(na)[i])
            elif l1 < l2:
                j = self.states.index((l2, l1, La))
                cols.append((np.eye(na)[i] + (-1)**(l1 + l2 - La)*np.eye(na)[j])/np.sqrt(2))
        self.U = np.array(cols).T
        self.na, self.ns = na, self.U.shape[1]
        self.sizes = [(n - 1)*na + self.ns for n in range(1, p.n_r + 1)]
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)])
        self.dim = self.starts[-1]
        # contact vectors for the pair angular momenta Lambda = 0 and 2
        self.pairs = (0,) if S == 0 else (0, 2)
        self.contact = self.U.T @ np.array(
            [[np.sqrt((2*l1 + 1)*(2*l2 + 1)/(2*La + 1))*cg(l1, 0, l2, 0, La, 0) if La == P else 0.0
              for P in self.pairs] for l1, l2, La in self.states])
        self._build()

    def _geometry(self, r1, r2):
        """r12, |R|, and the sine and cosine of the angle of r12 with the z axis (sine with sign)."""
        r12 = np.sqrt((r1 - r2)**2 + 4*r1*r2*self.x**2)
        R = np.sqrt(np.maximum((r1 + r2)**2 - 4*r1*r2*self.x**2, 0))/2
        return r12, R, -r2*np.sqrt(1 - self.z**2)/r12, (r1 - r2*self.z)/r12

    def _tensor(self, s, c):
        """S_12 = 6 (S.n)^2 - 4 for S = 1 and n = (s, 0, c), with the indices (S_z, S_z', z)."""
        h = np.sqrt(0.5)
        o = np.zeros_like(s)
        Sn = np.array([[-c, h*s, o], [h*s, o, h*s], [o, h*s, c]])   # S_z = -1, 0, 1
        return 6*np.einsum('abz,bcz->acz', Sn, Sn) - 4*np.eye(3)[:, :, None]

    def _apply_potential(self, f, geometry):
        """One pion exchange times the function f with the indices (..., component, z)."""
        r12, _, s, c = geometry
        out = -3*V_PI*w_y(r12, self.p.r_0)*f
        if self.channel == "3S1":
            shape = f.shape
            g = f.reshape(shape[:-2] + (3, 3, shape[-1]))
            t = -3*V_PI*w_t(r12, self.p.r_0)*self._tensor(s, c)
            out = out + np.einsum('abz,...bz->...az', t, g).reshape(shape)
        return out

    def _build(self):
        """Diagonal blocks, and the couplings between neighboring blocks as diagonal matrices."""
        p, na = self.p, self.na
        l1, l2 = np.array([(a, b) for a, b, _ in self.states]).T
        kin = HBARC**2/(2*p.m_n)
        trap = p.m_n*p.omega**2/(2*p.n_nucleons*HBARC**2)
        flat = (self.psi*self.weight).reshape(na, -1)
        cosine = flat @ (self.psi*self.z).reshape(na, -1).T
        self.hop = -kin/p.a**2
        self.blocks = []
        for n in range(1, p.n_r + 1):
            A = np.zeros((self.sizes[n - 1],)*2)
            for k in range(1, n + 1):
                r1, r2 = self.r[n - 1], self.r[k - 1]
                h = (np.diag(4*kin/p.a**2 + kin*(l1*(l1 + 1)/r1**2 + l2*(l2 + 1)/r2**2)
                             + trap*(r1**2 + r2**2)) + 2*trap*r1*r2*cosine)
                if p.r_0 is not None:
                    h = h + flat @ self._apply_potential(self.psi, self._geometry(r1, r2)).reshape(na, -1).T
                s = slice((k - 1)*na, k*na if k < n else None)
                A[s, s] = h if k < n else self.U.T @ h @ self.U
                if k < n:           # hopping of the second nucleon
                    t = slice(k*na, (k + 1)*na if k + 1 < n else None)
                    B = self.hop*(np.eye(na) if k + 1 < n else np.sqrt(2)*self.U)
                    A[s, t], A[t, s] = B, B.T
            self.blocks.append((A + A.T)/2)

    def _up(self, n, x):
        """Kinetic coupling from block n to block n + 1 (n starts at 1), applied to x."""
        out = np.zeros((self.sizes[n],) + x.shape[1:], x.dtype)
        m = (n - 1)*self.na
        out[:m] = self.hop*x[:m]
        out[m:m + self.na] = self.hop*np.sqrt(2)*(self.U @ x[m:])
        return out

    def _down(self, n, y):
        """Transpose of _up."""
        m = (n - 1)*self.na
        return np.concatenate([self.hop*y[:m], self.hop*np.sqrt(2)*(self.U.T @ y[m:m + self.na])])

    def _contact_block(self, n, c):
        """Contact interaction with the coupling c in the states with n1 = n2 = n."""
        return c*self.strength[n - 1]*self.contact @ self.contact.T

    def dense(self, c=None):
        """The Hamiltonian as a dense matrix, for tests."""
        H = np.zeros((self.dim,)*2)
        for n in range(1, self.p.n_r + 1):
            s = slice(self.starts[n - 1], self.starts[n])
            H[s, s] = self.blocks[n - 1]
            if c is not None:
                H[s, s][-self.ns:, -self.ns:] += self._contact_block(n, c[n - 1])
            if n < self.p.n_r:
                t = slice(self.starts[n], self.starts[n + 1])
                H[t, s] = self._up(n, np.eye(self.sizes[n - 1]))
                H[s, t] = H[t, s].T
        return H

    def factor(self, sigma, c=None):
        """Cholesky factors of H - sigma, where sigma is below the spectrum. The contact is optional."""
        out, prev = [], None
        for n in range(1, self.p.n_r + 1):
            A = self.blocks[n - 1].copy()
            A[np.diag_indices(len(A))] -= sigma
            if c is not None:
                A[-self.ns:, -self.ns:] += self._contact_block(n, c[n - 1])
            if n > 1:
                Q = la.lapack.dpotri(prev, lower=1)[0]
                Q = np.tril(Q) + np.tril(Q, -1).T
                m = (n - 2)*self.na
                E = self.hop**2*Q
                W = np.sqrt(2)*self.U
                A[:m, :m] -= E[:m, :m]
                B = E[:m, m:] @ W.T
                A[:m, m:m + self.na] -= B
                A[m:m + self.na, :m] -= B.T
                A[m:m + self.na, m:m + self.na] -= W @ E[m:, m:] @ W.T
            prev, info = la.lapack.dpotrf(A, lower=1, overwrite_a=1)
            if info:
                raise ValueError(f"sigma = {sigma} is not below the spectrum")
            out.append(prev)
        return out

    def solve(self, factors, b):
        """(H - sigma)^(-1) b."""
        N, x = self.p.n_r, []
        for n in range(1, N + 1):
            y = b[self.starts[n - 1]:self.starts[n]]
            if n > 1:
                y = y - self._up(n - 1, x[-1])
            x.append(la.cho_solve((factors[n - 1], True), y))
        for n in range(N - 1, 0, -1):
            x[n - 1] = x[n - 1] - la.cho_solve((factors[n - 1], True), self._down(n, x[n]))
        return np.concatenate(x)

    # sources ---------------------------------------------------------------------------------------

    def point_vector(self, values, pair=0):
        """State with both nucleons at one point and the amplitude values(r_n), as in RelativeBasis."""
        v = np.zeros(self.dim)
        for n in range(1, self.p.n_r + 1):
            v[self.starts[n] - self.ns:self.starts[n]] = values[n - 1]*self.contact[:, pair]
        return v

    def at_contact(self, x, pair=0):
        """The adjoint of point_vector, the values <x_n|x> for all radii."""
        return np.array([self.contact[:, pair] @ x[self.starts[n] - self.ns:self.starts[n]]
                         for n in range(1, self.p.n_r + 1)])

    def relative_functions(self, geometry, momenta, wave):
        """sqrt(4 pi) j_L(k r12)/k^L times the angular function, with the indices (momentum, component, z)."""
        r12, _, s, c = geometry
        L, S = self.waves[wave], SPIN[self.channel]
        th = np.arccos(np.clip(c, -1, 1))
        out = np.zeros((len(momenta), len(self.comp), len(self.x)))
        ang = np.zeros((len(self.comp), len(self.x)))
        for k, (M, sz) in enumerate(self.comp):
            m = M - sz
            if abs(m) <= L:
                ang[k] = (cg(L, m, S, sz, S, M)*sph_harm_y(L, m, th, 0.0).real
                          * np.where(s < 0, (-1)**m, 1))
        for i, q in enumerate(momenta):
            j = spherical_jn(L, q*r12)/q**L if q else r12**L/(1 if L == 0 else 15)
            out[i] = np.sqrt(4*np.pi)*j*ang
        return out

    def pion_vectors(self, momenta, state="0s", b=None):
        """V_pi |phi_L(k); center of mass> for all momenta and partial waves, with the wave slowest."""
        p, nk = self.p, len(momenta)
        b = cm_width(p) if b is None else b
        out = np.zeros((self.dim, nk*len(self.waves)))
        if p.r_0 is None:
            return out
        flat = (self.psi*self.weight).reshape(self.na, -1)
        for n in range(1, p.n_r + 1):
            for k in range(1, n + 1):
                r1, r2 = self.r[n - 1], self.r[k - 1]
                g = self._geometry(r1, r2)
                cm = cm_wavefunction(g[1], b, state)
                if cm.max() < 1e-14:
                    continue
                f = np.concatenate([self.relative_functions(g, momenta, w)
                                    for w in range(len(self.waves))])
                v = p.a*r1*r2*flat @ (self._apply_potential(f, g)*cm).reshape(len(f), -1).T
                i = self.starts[n - 1] + (k - 1)*self.na
                if k < n:
                    out[i:i + self.na] = np.sqrt(2)*v
                else:
                    out[i:i + self.ns] = self.U.T @ v
        return out


    def mode_source(self, v, tol=1e-14):
        """The state v as the dictionary {(a, b): s_ab} of sum s_ab c^dag_a c^dag_b |0> with a < b.

        The component is J_z = 0 for 1S0 and J_z = 1 for 3S1, with T_z = 0, as in sources.py. The coefficient
        is sqrt(2) times the antisymmetric wavefunction of the two nucleons.
        """
        S, l_max = SPIN[self.channel], self.p.l_max
        spin = {M: _pair_projections(S, M) for M in range(-S, S + 1)}
        isospin = _pair_projections(1 - S, 0)
        # amplitudes of each angular state in (l1 m1 s1, l2 m2 s2)
        parts = []
        for l1, l2, La in self.states:
            rows = []
            for M, sp in spin.items():
                m = S - M
                if abs(m) > La:
                    continue
                for m1 in range(-l1, l1 + 1):
                    if abs(m - m1) <= l2:
                        x = cg(La, m, S, M, S, S)*cg(l1, m1, l2, m - m1, La, m)
                        rows += [((l1, m1, s1), (l2, m - m1, s2), x*y) for s1, s2, y in sp if x]
            parts.append(rows)
        out, cut = {}, tol*np.abs(v).max()
        for n in range(1, self.p.n_r + 1):
            block = v[self.starts[n - 1]:self.starts[n]]
            for k in range(1, n + 1):
                y = (block[(k - 1)*self.na:k*self.na]*np.sqrt(0.5) if k < n
                     else self.U @ block[(n - 1)*self.na:])
                for amp, rows in zip(y, parts):
                    if abs(amp) <= cut:
                        continue
                    for (l1, m1, s1), (l2, m2, s2), x in rows:
                        for t1, t2, ct in isospin:
                            i = mode_index(Mode(n, l1, m1, s1, t1), l_max)
                            j = mode_index(Mode(k, l2, m2, s2, t2), l_max)
                            # for n1 > n2 the exchanged term of the wavefunction gives the same operator
                            z = amp*x*ct*(np.sqrt(0.5) if k == n else np.sqrt(2))
                            key, z = ((i, j), z) if i < j else ((j, i), -z)
                            out[key] = out.get(key, 0.0) + z
        return out


class Resolvent:
    """Matrix <v_i| (z - H)^(-1) |v_j> for all energies z from one factorization at sigma.

    A block Lanczos iteration with complete orthogonalization is performed with (H - sigma)^(-1).
    """

    def __init__(self, basis, vectors, sigma, c=None, factors=None, tol=1e-9, max_blocks=60, test=()):
        self.sigma = sigma
        factors = basis.factor(sigma, c) if factors is None else factors
        norm = np.linalg.norm(vectors, axis=0)
        norm[norm == 0] = 1.0
        q, s, vt = la.svd(vectors/norm, full_matrices=False)
        keep = s > 1e-11*s[0]
        Q = [q[:, keep]]
        self.left = (s[keep, None]*vt[keep])*norm        # coefficients of the vectors in the first block
        T, old, self.change = np.zeros((0, 0)), None, np.inf
        for k in range(max_blocks):
            y = basis.solve(factors, Q[-1])
            B = np.concatenate(Q, axis=1)
            h = B.T @ y
            T = np.block([[T, h[:len(T)]], [h[:len(T)].T, h[len(T):]]]) if k else h
            y -= B @ h
            y -= B @ (B.T @ y)
            self.theta, u = la.eigh((T + T.T)/2)
            self.first = u[:len(self.left)].T @ self.left
            if len(test):
                new = np.array([self(z) for z in test])
                if old is not None:
                    self.change = np.abs(new - old).max()/np.abs(new).max()
                    if self.change < tol:
                        break
                old = new
            q, r = la.qr(y, mode='economic')
            if np.abs(np.diag(r)).min() < 1e-13*self.theta.max():
                break
            Q.append(q)
        self.size = len(T)

    def __call__(self, z):
        w = self.theta/((z - self.sigma)*self.theta - 1)
        return self.first.T @ (w[:, None]*self.first)
