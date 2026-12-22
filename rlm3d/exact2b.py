"""Exact evolution of two nucleons, the reference for the propagation.

Two forms are provided.

PairBasis      The states c^dag_a c^dag_b |0> with a < b. The Trotter step of trotter.py acts in this
               basis as a sequence of rotations of two states, and the continuous-time evolution uses
               the sparse Hamiltonian.
RelativeBasis  The states of one channel with total orbital angular momentum zero. The contact
               interaction and the penalty conserve the spin, the isospin, and the total orbital
               angular momentum, so this form is exact in continuous time. The dimension is
               (l_max + 1) N_r (N_r + 1)/2. The Trotter factors do not conserve the total orbital
               angular momentum and cannot be used here.

The radial lattice ends at N_r points with the condition u = 0 at the next point.
"""
import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse.linalg import expm_multiply, splu

from .angular import orbitals
from .basis import HBARC
from .hamiltonian import hamiltonian_terms
from .sources import cm_wavefunction, cm_width
from .trotter import trotter_terms


def evolve(H, v, w, t_max, n_steps):
    """<w| exp(-i H t) |v> at the times t_max k/n_steps, with real vectors w in the rows of w."""
    w = np.atleast_2d(w)
    out = np.empty((n_steps + 1, len(w)), complex)
    out[0] = w @ v
    A = (-1j*H).tocsr()
    x = np.asarray(v, complex)
    block = 50
    dt = t_max/n_steps
    for start in range(0, n_steps, block):
        k = min(block, n_steps - start)
        X = expm_multiply(A, x, start=0, stop=k*dt, num=k + 1, endpoint=True)
        out[start + 1:start + k + 1] = X[1:] @ w.T
        x = X[-1]
    return out


@njit(cache=True)
def _apply(x, rows, cols, cos, msin, phase):
    """Apply exp(-i theta (|i><j| + |j><i|)), or exp(-i theta |i><i|) for i = j, in order."""
    for k in range(rows.shape[0]):
        i, j = rows[k], cols[k]
        if i == j:
            x[i] *= phase[k]
        else:
            a, b = x[i], x[j]
            x[i] = cos[k]*a + msin[k]*b
            x[j] = cos[k]*b + msin[k]*a


class PairBasis:
    """States c^dag_a c^dag_b |0> with a < b, optionally restricted to one symmetry sector.

    The sector is (M_L, 2 S_z, 2 T_z). Every fermion term conserves these three numbers.
    """

    def __init__(self, p, sector=None):
        self.p = p
        a, b = np.triu_indices(p.n_modes, 1)
        if sector is not None:
            j = np.arange(p.n_modes)
            m = np.array([m for _, m in orbitals(p.l_max)])[(j//4) % (p.l_max + 1)**2]
            q = np.stack([m, 1 - 2*((j//2) % 2), 1 - 2*(j % 2)])
            keep = np.all(q[:, a] + q[:, b] == np.array(sector)[:, None], axis=0)
            a, b = a[keep], b[keep]
        self.a, self.b, self.dim = a, b, len(a)
        self.index = np.full((p.n_modes,)*2, -1, np.int64)
        self.index[a, b] = np.arange(self.dim)
        self.index[b, a] = np.arange(self.dim)

    def vector(self, source):
        """Real vector of the state sum s_ab c^dag_a c^dag_b |0>."""
        v = np.zeros(self.dim)
        for (a, b), x in source.items():
            i = self.index[a, b]
            if i < 0:
                raise ValueError("the source is outside of the sector")
            v[i] = x
        return v

    def elements(self, term):
        """Arrays (i, j, h) with the term equal to sum h (|i><j| + |j><i|), or h |i><i| for i = j.

        The pairs (i, j) of one term with i != j are disjoint.
        """
        if len(term.cre) == 2:
            i, j = self.index[term.cre], self.index[term.ann]
            if (i < 0) != (j < 0):
                raise ValueError("the term connects two sectors")
            i, j = np.array([i]), np.array([j])
            h = np.array([term.coef])
        else:
            x, y = term.cre[0], term.ann[0]
            k = np.arange(self.p.n_modes)
            k = k[(k != x) & (k != y)]
            i, j = self.index[x, k], self.index[y, k]
            # The state (x, k) is c^dag_x c^dag_k |0> for x < k and has the opposite sign for x > k.
            h = term.coef*np.where((x < k) == (y < k), 1.0, -1.0)
        ok = i >= 0
        return i[ok], j[ok], h[ok]

    def _collect(self, terms_with_time):
        parts = [(i, j, tau*h) for t, tau in terms_with_time for i, j, h in [self.elements(t)]]
        return tuple(np.concatenate(x) for x in zip(*parts))

    def hamiltonian(self):
        """Sparse two-nucleon Hamiltonian in MeV."""
        i, j, h = self._collect((t, 1.0) for t in hamiltonian_terms(self.p))
        off = i != j
        return sp.csr_matrix((np.concatenate([h, h[off]]),
                              (np.concatenate([i, j[off]]), np.concatenate([j, i[off]]))),
                             shape=(self.dim,)*2)

    def trotter_correlator(self, v, w, dt, n_steps, form="grouped"):
        """<w| U^k |v> for k = 0, ..., n_steps, with the Trotter step U of trotter.py."""
        w = np.atleast_2d(w)
        i, j, theta = self._collect((t, tau) for g, tau in trotter_terms(self.p, dt, form) for t in g)
        args = (i, j, np.cos(theta), -1j*np.sin(theta), np.exp(-1j*theta))
        x = np.asarray(v, complex).copy()
        out = [w @ x]
        for _ in range(n_steps):
            _apply(x, *args)
            out.append(w @ x)
        return np.array(out)


class RelativeBasis:
    """Total orbital angular momentum zero, symmetric under the exchange of the two positions.

    The angular functions are sqrt(2l+1) P_l(z)/(4 pi), which are the states
    sum_m (-1)^m |l m, l -m>/sqrt(2l+1). The contact interaction is C_ch sum_n k_n |x_n><x_n| with
    |x_n> = sum_l sqrt(2l+1) |n n l>, so it has rank N_r, and the correlator at every coupling
    follows from the resolvent at C_ch = 0.
    """

    def __init__(self, p):
        self.p = p
        n_r, n_l = p.n_r, p.l_max + 1
        self.r = p.a*np.arange(1, n_r + 1)
        n1, n2 = np.triu_indices(n_r)
        k = np.arange(len(n1))
        # isometry from the symmetric states to the products |n1 n2>
        amp = np.where(n1 == n2, 1.0, np.sqrt(0.5))
        off = n1 != n2
        S = sp.csr_matrix((np.concatenate([amp, amp[off]]),
                           (np.concatenate([n1*n_r + n2, (n2*n_r + n1)[off]]),
                            np.concatenate([k, k[off]]))), shape=(n_r**2, len(k)))
        l = np.arange(n_l)
        kin = HBARC**2/(2*p.m_n)
        lap = sp.diags([2.0, -1.0, -1.0], [0, 1, -1], shape=(n_r, n_r))/p.a**2
        trap = p.m_n*p.omega**2/(2*p.n_nucleons*HBARC**2)
        one = sp.identity(n_r)

        def both(h):
            return S.T @ (sp.kron(h, one) + sp.kron(one, h)) @ S

        z = l[1:]/np.sqrt(4.0*l[1:]**2 - 1)
        self.H0 = (sp.kron(both(kin*lap + trap*sp.diags(self.r**2)), sp.identity(n_l))
                   + sp.kron(both(kin*sp.diags(1/self.r**2)), sp.diags(l*(l + 1.0)))
                   + sp.kron(2*trap*S.T @ sp.kron(sp.diags(self.r), sp.diags(self.r)) @ S,
                             sp.diags([z, z], [1, -1], shape=(n_l, n_l)))).tocsc()
        self.dim = self.H0.shape[0]
        diag = np.flatnonzero(~off)
        self.X = sp.csc_matrix((np.tile(np.sqrt(2*l + 1.0), n_r),
                                ((diag[:, None]*n_l + l).ravel(), np.repeat(np.arange(n_r), n_l))),
                               shape=(self.dim, n_r))
        self.strength = 1/(4*np.pi*p.a*self.r**2)       # k_n in fm^-3

    def hamiltonian(self, c_ch):
        """Sparse Hamiltonian of the channel with the coupling c_ch(r_n), or a constant, in MeV fm^3."""
        return (self.H0 + self.X @ sp.diags(c_ch*self.strength) @ self.X.T).tocsr()

    def source_profile(self, state="0s", b=None):
        """phi(r_n), the coefficients of the source in the states |x_n>."""
        return cm_wavefunction(self.r, cm_width(self.p) if b is None else b, state)

    def vector(self, state="0s", b=None, weight=1.0):
        """Source with the center-of-mass wavefunction multiplied by the weight at each radius."""
        return self.X @ (weight*self.source_profile(state, b))

    def free_resolvent(self, z):
        """Matrix <x_n| (z - H_0)^(-1) |x_n'> at the complex energy z in MeV."""
        lu = splu((z*sp.identity(self.dim, format='csc') - self.H0).tocsc().astype(complex),
                  permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True, DiagPivotThresh=0.0))
        X = self.X.toarray().astype(complex)
        return X.T @ lu.solve(X)

    def dress(self, g0, c_ch):
        """The same matrix with the contact interaction, g = g0 + g0 C k g."""
        return np.linalg.solve(np.eye(len(g0)) - c_ch*g0*self.strength[None, :], g0)
