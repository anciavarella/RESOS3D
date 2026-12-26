"""Separately evolved operators c(t) on the cubic lattice up to weight 3, without the state of A nucleons.

Every operator of the product O = X_1 X_2 ... X_A is

    X(t) = sum_m x_1[m] c_m + (1/2) sum_{k m m'} x_2[k; m, m'] c^dag_k c_m' c_m,

with x_2 antisymmetric in m and m'. The equations are those of separate_field.py for one nucleon in each cluster and the rank R = 1 or 2, with the fields "vacuum" and "separate". In the
field "separate" the density is rho[l, o] = sum_i phi_i[l] phi_i[o]^*, where phi_i is the normalized x_1 of the preceding operators. Three changes make larger lattices possible.

- x_2 is stored as arrays over three sites for the components that are allowed by the conserved spin and isospin. These are at most five arrays with L^9 elements.
- The interaction changes only elements with equal sites. The kinetic term is applied exactly as a matrix for each leg, and the rest is integrated with the fourth order Runge-Kutta method in the
  interaction picture. The mean field of the preceding nucleons multiplies the legs.
- The matrix element <0| X_1 ... X_A c^dag_{m_1} ... c^dag_{m_A} |0> is evaluated without the state (vacuum_element). A sum over A anticommuting variables eta_m gives the product of the c^dag as the coherent
  state exp(sum_m c^dag_m psi_m) |0>, with psi_m = eta_m. The operator 1 + epsilon X with an anticommuting epsilon maps a coherent state to a coherent state, with

      psi_k -> psi_k + (1/2) epsilon sum x_2[k; m, m'] psi_m psi_m'    and the factor    exp(epsilon sum_m x_1[m] psi_m),

  which is exact since epsilon^2 = 0. Therefore, only functions of one site are stored, one for each set of variables. Their number depends on A and not on the lattice.

The three-body coupling is not implemented.
"""
import numpy as np

from .cubic import site_terms

FIELDS = ("vacuum", "separate")


class SeparateOperators:
    """The products of A operators c_{modes[0]} c_{modes[1]} ... on the lattice p with the largest rank 1 or 2."""

    def __init__(self, p, modes, rank=2, field="separate", dtype=complex):
        if p.d_3:
            raise ValueError("the three-body coupling is not implemented")
        if rank not in (1, 2) or field not in FIELDS:
            raise ValueError(f"rank has to be 1 or 2, and field one of {FIELDS}")
        self.p, self.modes, self.rank, self.field, self.dtype = p, list(modes), rank, field, dtype
        n = self.n = p.n_sites
        self.V = {}             # antisymmetric matrix elements V[a, b, c, d] of (1/4) sum V c^dag_a c^dag_b c_d c_c at one site
        for t in site_terms(p)[0]:
            for (a, b), (c, d) in {(t.cre, t.ann), (t.ann, t.cre)}:
                for q, s in (((a, b, c, d), 1), ((b, a, c, d), -1), ((a, b, d, c), -1), ((b, a, d, c), 1)):
                    self.V[q] = s*t.coef
        x = np.arange(p.L)
        k = 2*np.pi*x/p.L
        self._modes = np.exp(1j*np.outer(x, k))/np.sqrt(p.L), 2*p.hopping*(1 - np.cos(k))
        self.kinds = [m % 4 for m in self.modes]
        self.blocks = [self._blocks(a) if j and rank == 2 else [] for j, a in enumerate(self.kinds)]
        self.x1, self.x2 = [], []
        for m, blocks in zip(self.modes, self.blocks):
            phi = np.zeros(n, dtype)
            phi[m//4] = 1
            self.x1.append(phi)
            self.x2.append({b: np.zeros((n, n, n), dtype) for b in blocks})

    @staticmethod
    def _charge(s):
        return np.array([1 - 2*(s//2), 1 - 2*(s % 2)])

    def _blocks(self, a):
        """Components (k, m, m') with m <= m' of x_2 for an operator of the component a."""
        q = self._charge
        return [(k, m, l) for k in range(4) for m in range(4) for l in range(m, 4) if np.array_equal(q(m) + q(l) - q(k), q(a))]

    @property
    def stored(self):
        """Number of coefficients of all operators."""
        return sum(x.size for x in self.x1) + sum(v.size for x in self.x2 for v in x.values())

    def _propagator(self, tau):
        """exp(-i h tau) for one direction. The kinetic term is a sum over the three directions."""
        w, e = self._modes
        return ((w*np.exp(-1j*e*tau)) @ w.conj().T).astype(self.dtype)

    def _leg(self, u, x):
        """Multiply the first index of x, which is a site, with u for each direction, and move it to the end."""
        L = self.p.L
        for _ in range(3):          # the directions x, y, and z are the first index in turn, and each is moved to the end
            x = x.reshape(L, -1).T @ u
        return x.reshape(self.n, -1) if x.size > self.n else x.reshape(-1)

    def _free(self, y, u):
        """The kinetic evolution: c -> exp(-i h tau) c, and the complex conjugate for c^dag."""
        out = []
        for x1, x2 in y:
            new = {}
            for b, x in x2.items():
                x = x.reshape(self.n, -1)
                for v in (u.conj(), u, u):
                    x = self._leg(v, x).reshape(self.n, -1)
                new[b] = x.reshape((self.n,)*3)
            out.append((self._leg(u, x1), new))
        return out

    def _antisymmetric(self, x2, k, m, l):
        """The array x_2 for the components in any order, or None, with its sign."""
        if (k, m, l) in x2:
            return x2[k, m, l], 1
        if (k, l, m) in x2:
            return x2[k, l, m].transpose(0, 2, 1), -1
        return None, 0

    def _derivative(self, j, y, orbitals):
        """The part of dX_j/dt from the interaction. orbitals contains the pairs (component, phi) of the density."""
        V, n, s = self.V, self.n, np.arange(self.n)
        x1, x2 = y[j]
        a0 = self.kinds[j]
        field = np.zeros((4, n))            # F[c, x], the mean field, which is diagonal in the components
        for b, phi in orbitals:
            rho = np.abs(phi)**2
            for c in range(4):
                field[c] += V.get((c, b, c, b), 0.0)*rho
        d1, d2 = np.zeros_like(x1), {b: np.zeros_like(x) for b, x in x2.items()}
        if j and self.rank == 1:
            return -1j*x1*field[a0], d2
        if not x2:
            return d1, d2

        def add(k, m, l, index, values):
            """Add w[k; m, l] c^dag_k c_l c_m to x_2, which has to be antisymmetrized."""
            if (k, m, l) in d2:
                d2[k, m, l][index] += values
            if (k, l, m) in d2:
                d2[k, l, m][index[0], index[2], index[1]] -= values

        # the two nucleons m and m' at one site, without a density
        row = s[:, None], s[None, :], s[None, :]        # k, x, x
        diagonal = {}
        for (k, m, l), x in x2.items():
            v = x[row]
            if m == a0 and l == k:                      # x_1[m] delta_{k m'} - x_1[m'] delta_{k m}
                v = v + np.diag(x1)
            if l == a0 and m == k:
                v = v - np.diag(x1)
            diagonal[k, m, l] = v
            if m != l:
                diagonal[k, l, m] = -v
        for (a, b, c, d), v in V.items():
            for k in range(4):
                if (k, c, d) in d2 and (k, a, b) in diagonal:
                    d2[k, c, d][row] += -0.5j*v*diagonal[k, a, b]
        if not orbitals:
            return d1, d2

        # the terms with three operators c, with one contraction with the density
        w = {b: np.zeros_like(x) for b, x in x2.items()}
        d2, exact = w, d2
        for (k, m, l), x in x2.items():
            w[k, m, l] += 1j*x*(field[k][:, None, None] - field[m][None, :, None] - field[l][None, None, :])
        xi = np.zeros((4, n), self.dtype)               # sum x_2[k; m, m'] rho[k, m']
        for i, (r, phi) in enumerate(orbitals):
            for k in range(4):
                for m in range(4):
                    x, sign = self._antisymmetric(x2, k, m, r)
                    if x is None:
                        continue
                    g = sign*(x @ phi.conj())           # sum_m' x_2[k; m, m'] phi[m']^*
                    if k == r:
                        xi[m] += phi @ g
                    for (a, b, c, d), v in V.items():
                        if b != r:
                            continue
                        if c == k:                      # c^dag_k in the interaction, c^dag_b with m'
                            add(a, m, d, (s[:, None], s[None, :], s[:, None]), -1j*v*phi[:, None]*g)
                        if a == m and (k, c, d) in d2:  # c_m in the interaction, c^dag_b with m'
                            d2[k, c, d][row] += 1j*v*g*phi[None, :]
            for m in range(4):
                for l in range(4):
                    x, sign = self._antisymmetric(x2, r, m, l)
                    if x is None:
                        continue
                    h = sign*np.tensordot(phi, x, axes=(0, 0))     # sum_k phi[k] x_2[k; m, m']
                    for (a, b, c, d), v in V.items():
                        if a == m and d == r:           # c_m in the interaction, c^dag_k with c_d
                            add(b, c, l, (s[:, None], s[:, None], s[None, :]), 1j*v*phi.conj()[:, None]*h)
        for (a, b, c, d), v in V.items():
            if (b, c, d) in d2:
                d2[b, c, d][s, s, s] += -1j*v*xi[a]
        for r, phi in orbitals:                         # the terms with two contractions
            x, sign = self._antisymmetric(w, r, a0, r)
            if x is not None:
                d1 -= 0.5*sign*(phi @ (x @ phi.conj()))
        for b in exact:
            exact[b] += w[b]
        return d1, exact

    def _rhs(self, y):
        orbitals, out = [], []
        for j, (x1, _) in enumerate(y):
            # the first two operators are exact at rank 2, and the first one at rank 1
            use = orbitals if self.field == "separate" and j >= self.rank else []
            out.append(self._derivative(j, y, use))
            orbitals = orbitals + [(self.kinds[j], x1/np.linalg.norm(x1))]
        return out

    @staticmethod
    def _sum(y, h, d):
        return [(a + h*b, {k: v + h*e[k] for k, v in c.items()}) for (a, c), (b, e) in zip(y, d)]

    def step(self, dt):
        """One step of the fourth order Runge-Kutta method in the interaction picture of the kinetic term."""
        u, y = self._propagator(dt/2), list(zip(self.x1, self.x2))
        k1 = self._free(self._rhs(y), u)
        y = self._free(y, u)
        k2 = self._rhs(self._sum(y, dt/2, k1))
        k3 = self._rhs(self._sum(y, dt/2, k2))
        k4 = self._rhs(self._free(self._sum(y, dt, k3), u))
        y = self._sum(self._sum(self._sum(y, dt/6, k1), dt/3, k2), dt/3, k3)
        y = self._sum(self._free(y, u), dt/6, k4)
        self.x1, self.x2 = [list(x) for x in zip(*y)]

    def vacuum_element(self, modes):
        """<0| X_1 X_2 ... X_A c^dag_{m_1} c^dag_{m_2} ... |0> for the modes m_1, m_2, ..."""
        A, n = len(self.modes), self.n
        if len(modes) != A:
            raise ValueError("the numbers of operators are different")
        # The variables are epsilon_1, ..., epsilon_A, eta_1, ..., eta_A in this order, and a product is a mask of 2 A bits.
        psi = {}
        for i, m in enumerate(modes):
            v = np.zeros(n, self.dtype)
            v[m//4] = 1
            psi[1 << (A + i)] = (m % 4, v)
        z = {0: 1 + 0j}
        for j in range(A - 1, -1, -1):
            a0, e = self.kinds[j], 1 << j
            g = {e | t: _sign(e, t)*(self.x1[j] @ v) for t, (s, v) in psi.items() if s == a0}
            new = {}
            if self.x2[j]:
                items = list(psi.items())
                for q, (t1, (s1, v1)) in enumerate(items):
                    applied = {}
                    for t2, (s2, v2) in items[q + 1:]:
                        if t1 & t2:
                            continue
                        for k in range(4):
                            x, sign = self._antisymmetric(self.x2[j], k, s1, s2)
                            if x is None:
                                continue
                            if (k, s2) not in applied:
                                hit = np.flatnonzero(v1)
                                applied[k, s2] = x[:, hit[0], :]*v1[hit[0]] if len(hit) == 1 else np.einsum("kml,m->kl", x, v1, optimize=True)
                            hit = np.flatnonzero(v2)
                            v = applied[k, s2][:, hit[0]]*v2[hit[0]] if len(hit) == 1 else applied[k, s2] @ v2
                            t = e | t1 | t2
                            v = sign*_sign(e, t1 | t2)*_sign(t1, t2)*v
                            new[t] = (k, new[t][1] + v if t in new else v)
            old = list(z.items())
            for t1, x in g.items():
                if x == 0:
                    continue
                for t2, w in old:
                    if not t1 & t2:
                        z[t1 | t2] = z.get(t1 | t2, 0) + _sign(t1, t2)*x*w
            psi.update(new)
        return complex(z.get((1 << 2*A) - 1, 0))


def _sign(a, b):
    """Sign of the product of the anticommuting variables in the masks a and b in increasing order."""
    n = 0
    a >>= 1
    while a:
        n += (a & b).bit_count()
        a >>= 1
    return -1 if n & 1 else 1


def correlator(p, source, sink, dt, n_steps, every=1, rank=2, field="separate", dtype=complex):
    """<0| O(t) O'^dag |0> at the times k every dt. The source O^dag has one product of c^dag, and the sink is a dictionary as in cubic.py."""
    (modes, x0), = source.items()
    X = SeparateOperators(p, modes[::-1], rank, field, dtype)
    out = []
    for i in range(n_steps + 1):
        if i % every == 0:
            out.append(sum(x0*s*X.vacuum_element(m) for m, s in sink.items()))
        if i < n_steps:
            X.step(dt)
    return np.array(out)
