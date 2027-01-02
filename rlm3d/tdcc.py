"""Time-dependent coupled cluster with singles and doubles for contact interactions on the cubic lattice (TDHF_TDCC_PLAN.md).

The state and its left partner are |Psi> = exp(T_1 + T_2) |Phi> and <Psi~| = <Phi| (1 + Lambda_1 + Lambda_2) exp(-T_1 - T_2). The amplitudes are functions of the sites, as in cluster_amplitudes.py, and A is the number of nucleons.

    R[i, x], L[i, x]     right and left occupied orbitals, where R contains T_1
    T[i, x, j, y]        T_2, which satisfies sum_x L[k, x] T[i, x, j, y] = 0 for equal components of i and k
    l1[i, x]             Lambda_1
    l2[i, x, j, y]       Lambda_2

The excited states are not expanded in orbitals. They are the functions in the range of Q = 1 - sum_i R_i L_i, which is applied to all residuals. Therefore, the orbitals can move without a change of the equations.
The energy E(R, L, T, l1, l2) = <Psi~| H |Psi> is a polynomial. The derivatives with respect to the left amplitudes are the residuals Omega_1 and Omega_2, and the derivatives with respect to R, L, T, and h are computed by reverse differentiation (Tape).
The derivative with respect to h is the one-body density. The equations of motion are i dT/dt = dE/dLambda and -i dLambda/dt = dE/dT, and the orbitals move with a one-body operator K that is subtracted from h in E,

    fixed        K = 0, and T_1 and Lambda_1 are evolved
    mean-field   K = h + Gamma of the determinant of the orbitals of TDHF, and T_1 and Lambda_1 are evolved
    adaptive     K = h + Gamma of R and L plus the part that mixes occupied and excited states, which is determined by the variational principle with T_1 = Lambda_1 = 0.

The three-body coupling is normal ordered with respect to R and L, and the remaining part with three excitation lines is omitted. The terms with h in K are applied exactly in the Runge-Kutta steps (integrating factor).
"""
from dataclasses import replace
from functools import partial

import numpy as np

from .collision_box import summary


class Var:
    __slots__ = ("v", "g")

    def __init__(self, v):
        self.v, self.g = v, None


class Tape:
    """Reverse differentiation of real or complex polynomials without complex conjugation. The operands are Var or constant arrays."""

    def __init__(self):
        self.steps = []

    def _add(self, v, back):
        out = Var(v)
        self.steps.append((out, back))
        return out

    def einsum(self, spec, *ops):
        """Every index of an operand has to occur in another operand or in the result."""
        left, right = spec.split("->")
        left = left.split(",")
        vals = [o.v if isinstance(o, Var) else o for o in ops]

        def back(g):
            for k, o in enumerate(ops):
                if isinstance(o, Var):
                    accumulate(o, _einsum(",".join([right] + left[:k] + left[k + 1:]) + "->" + left[k], g, *vals[:k], *vals[k + 1:]))
        return self._add(_einsum(spec, *vals), back)

    def sum(self, *terms):
        """Sum of pairs (factor, Var)."""
        v = terms[0][0]*terms[0][1].v
        for c, t in terms[1:]:
            v = v + c*t.v

        def back(g):
            for c, t in terms:
                accumulate(t, c*g)
        return self._add(v, back)

    def transpose(self, x, axes):
        inverse = np.argsort(axes)
        return self._add(x.v.transpose(axes), lambda g: accumulate(x, g.transpose(inverse)))

    def diagonal(self, x):
        """D[i, j, x] = T[i, x, j, x]."""
        n = np.arange(x.v.shape[1])

        def back(g):
            out = np.zeros(x.v.shape, complex)
            out[:, n, :, n] = g.transpose(2, 0, 1)
            accumulate(x, out)
        return self._add(x.v[:, n, :, n].transpose(1, 2, 0), back)

    def equal(self, x):
        """x[k, x, k, y] as an array [k, x, y]."""
        n = np.arange(x.v.shape[0])

        def back(g):
            out = np.zeros(x.v.shape, complex)
            out[n, :, n] = g
            accumulate(x, out)
        return self._add(x.v[n, :, n], back)

    def on_diagonal(self, d):
        """T[i, x, j, x] = d[i, j, x]."""
        A, _, N = d.v.shape
        n, v = np.arange(N), np.zeros((A, N, A, N), complex)
        v[:, n, :, n] = d.v.transpose(2, 0, 1)
        return self._add(v, lambda g: accumulate(d, g[:, n, :, n].transpose(1, 2, 0)))

    def matmul(self, x, y):
        """Product of matrices for equal leading indices."""
        def back(g):
            accumulate(x, g @ y.v.swapaxes(-1, -2))
            accumulate(y, x.v.swapaxes(-1, -2) @ g)
        return self._add(x.v @ y.v, back)

    def backward(self, out):
        out.g = np.ones(np.shape(out.v), complex)
        for v, back in reversed(self.steps):
            if v.g is not None:
                back(v.g)


def accumulate(x, g):
    x.g = g if x.g is None else x.g + g


_paths = {}


def _einsum(spec, *ops):
    key = spec, tuple(np.shape(o) for o in ops)
    if key not in _paths:
        _paths[key] = np.einsum_path(spec, *ops, optimize="optimal")[0] if len(ops) > 1 else False
    return np.einsum(spec, *ops, optimize=_paths[key])


class CoupledCluster:
    def __init__(self, box, components, dtype=complex):
        self.box, self.components, self.A = box, np.array(components), len(components)
        S, s = box.n_components, self.components
        self.same = (s[:, None] == s).astype(float)
        self.other = 1 - self.same
        self.off = (1 - np.eye(self.A))[:, None, :, None]
        self.one = (s[None] == np.arange(S)[:, None]).astype(float)
        self.g = np.array(box.g, float)
        i = np.ogrid[:S, :S, :S]
        self.three = box.d*((i[0] != i[1]) & (i[0] != i[2]) & (i[1] != i[2]))
        self.weight = np.where(self.same > 0, 0.25, 0.5)*(1 - np.eye(self.A))

    def energy(self, R, L, T, l1, l2, h, potential=None, gradient=True):
        """Dictionary with E, the residuals W1 and W2, the derivatives dR, dL, and dT, and the one-body density gamma[s, x, y] = <c^dag_{s y} c_{s x}>.

        h[s, x, y] is the one-body operator. potential is an additional one-body term [s, x] that is diagonal in the sites."""
        t, e = Tape(), None
        R, L, T0, h = Var(R), Var(L), Var(T), Var(h)
        es, C = t.einsum, self.same
        one, A, N = self.one, self.A, self.box.N

        def right_projected(x, both=True):
            """Q applied to the functions x[i, x, ...] from the left."""
            c = es("kn,inlz,ik->iklz", L, x, C)
            x = t.sum((1, x), (-1, es("kx,iklz->ixlz", R, c)))
            return x if not both else t.transpose(right_projected(t.transpose(x, (2, 3, 0, 1)), False), (2, 3, 0, 1))
        T = right_projected(T0)
        rho = es("si,ix,ix->sx", one, R, L)
        gs = es("st,tx->sx", self.g, rho)
        W = es("stu,ux->stx", self.three + 0.0, rho)                                  # two-body coupling from the three-body one
        Gam = t.sum((1, gs), (0.5, es("stx,tx->sx", W, rho)))
        full = Var(self.g[:, :, None]*np.ones(N)) if not self.box.d else t.sum((1, W), (1, Var(self.g[:, :, None]*np.ones(N))))
        G = es("si,tj,stx->ijx", one, one, full)
        hR = es("si,sxy,iy->ix", one, h, R)
        field = Gam if potential is None else t.sum((1, Gam), (1, Var(potential + 0j)))
        Fi = es("si,sx->ix", one, field)
        fR = t.sum((1, hR), (1, es("ix,ix->ix", Fi, R)))
        Lf = t.sum((1, es("si,syx,iy->ix", one, h, L)), (1, es("ix,ix->ix", Fi, L)))
        LL = es("kz,lz->klz", L, L)
        GL = es("klz,klz->klz", G, LL)
        D = t.diagonal(T)
        E = [(1, es("ix,ix->", L, hR)), (0.5, es("sx,sx->", gs, rho)), (0.5, es("klz,klz->", GL, D))]
        if potential is not None:
            E.append((1, es("sx,sx->", Var(potential + 0j), rho)))
        if self.box.d:
            E.append((1/6, es("stx,sx,tx->", W, rho, rho)))

        S1 = es("klz,kz,lz->klz", G, L, R)                                              # removes the nucleon k at the site of the nucleon l
        Z = t.sum((1, es("iz,jz->ijz", R, R)), (1, D))
        TG = es("ixkz,klz->ixlz", T, GL)
        # one-body operators in the excited and occupied states
        U = es("sk,kxy->sxy", one, t.equal(TG))
        ftilde = t.sum((1, es("kz,jz,kj->kj", L, fR, C)), (1, es("kz,jlz,jlz,kj->kj", L, t.einsum("jlz,lz->jlz", G, L), D, C)))
        H = [(1, es("si,sxz,izjy->ixjy", one, h, T)), (1, es("ix,ixjy->ixjy", Fi, T)), (-1, es("si,sxz,izjy->ixjy", one, U, T)), (-1, es("ki,kxjy->ixjy", ftilde, T))]
        # one occupied and one excited nucleon, and products of two amplitudes
        M = (A*N, A*N)
        ring = es("ixky,kjy->ixjy", T, S1)
        Y = t._add((TG.v.reshape(M) @ T.v.reshape(M)).reshape(T.v.shape), partial(_ring_back, TG, T, M))
        X = t.sum((1, ring), (0.5, Y))
        H.append((1, X))
        if (self.same - np.eye(A)).any():
            H.append((-1, es("iyjx,ij->ixjy", X, C)))
        S2 = es("ijy,ky,iy,ki,ij->kijy", G, L, R, C, self.other)
        H.append((-1, es("kijy,kxjy->ixjy", S2, T)))
        H.append((0.5, t.on_diagonal(es("ijx,ijx->ijx", G, Z))))
        w = es("klz,ijz,ijz,ki,lj->klij", LL, G, Z, C, C)
        H.append((0.5, es("klij,kxly->ixjy", w, T)))
        P = es("lxjz,lz,li->ijxz", T, L, C)
        PG = es("ijxz,ijz,ij->ijxz", P, G, self.other)
        H.append((0.5, t.transpose(t.matmul(PG, t.transpose(P, (1, 0, 3, 2))), (0, 2, 1, 3))))
        H = t.sum(*H)
        W2 = es("ixjy,ij->ixjy", t.sum((1, H), (1, t.transpose(H, (2, 3, 0, 1)))), 1 - np.eye(A))
        W2 = right_projected(W2)
        W1 = t.sum((1, fR), (1, es("kz,ixkz->ix", Lf, T)), (1, es("ikx,kx,ikx->ix", G, L, D)), (-1, es("kiz,lz,li,lxkz->ix", S1, L, C, T)))
        W1 = t.sum((1, W1), (-1, es("kx,kn,in,ik->ix", R, L, W1, C)))
        E = t.sum(*E, (1, es("ix,ix->", Var(l1), W1)), (1, es("ixjy,ixjy,ij->", Var(l2), W2, self.weight)))
        out = dict(E=complex(E.v), W1=W1.v, W2=W2.v)
        if gradient:
            t.backward(E)
            out.update(dR=R.g, dL=L.g, dT=self._tied(T0.g), gamma=h.g.transpose(0, 2, 1), field=Gam.v)
        return out

    def _tied(self, g):
        """The derivative with respect to independent amplitudes, divided by the weight of the scalar product."""
        g = (g + g.transpose(2, 3, 0, 1))/2
        swapped = (g - g.transpose(0, 3, 2, 1))/2
        same = self.same[:, None, :, None]
        g = same*swapped + (1 - same)*g
        w = np.where(self.weight > 0, 1/np.where(self.weight > 0, self.weight, 1), 0)
        return g*w[:, None, :, None]

    # projections of the functions of one and two nucleons

    def outside(self, x, R, L):
        """x[i, ...] without the part in the occupied orbitals R, for right functions. For left functions R and L are exchanged."""
        c = np.einsum("kn,in...,ik->ik...", L, x, self.same, optimize=True)
        return x - np.einsum("kx,ik...->ix...", R, c, optimize=True)

    def outside2(self, x, R, L):
        x = self.outside(x, R, L).transpose(2, 3, 0, 1)
        return self.outside(x, R, L).transpose(2, 3, 0, 1)

    def act(self, K, x):
        """Sum over the nucleons of the local operators K[i, x] on x[i, x] or x[i, x, j, y]."""
        return K*x if x.ndim == 2 else K[:, :, None, None]*x + K[None, None]*x

    # observables

    def half_variance(self, R, L, T, l1, l2, gamma):
        """Mean and variance of the number of nucleons in the first half of the box from <Psi~| O |Psi>.

        With N = N_0 + {N}, where N_0 is the value of the determinant, the product {N}{N} contains a constant, a one-body term, and a two-body term that is a product of two functions of one nucleon. The residuals of coupled cluster are written for this product."""
        th, C, A, d = self.box.half, self.same, self.A, 1 - self.same
        m0 = np.einsum("sxx,x->", gamma, th)
        r, l = R*th, L*th
        t0 = C*(L @ r.T)                                # theta[k, j] = L_k theta R_j
        N0 = np.trace(t0)
        constant = np.trace(C*(l @ r.T)) - np.sum(t0*t0.T)
        p = np.einsum("ixkz,lz,kl->iklx", T, l, C, optimize=True)      # p[i, k, l] = T[i, k] l_l
        m = np.einsum("ikkx->ix", p)
        lT = np.einsum("kx,lz,ixjz,ki,lj->klij", l, l, T, C, C, optimize=True)
        constant += np.einsum("ix,jy,ixjy->", l, l, T, optimize=True)
        # {N}^2 without the products that contain exchanges of equal nucleons; the exchange is subtracted below for equal components
        r2 = r + m
        X = 2*np.einsum("ix,jy->ixjy", r2, r2)           # r r, m r, r m, and m m
        X -= 2*np.einsum("iklx,jlky,kl->ixjy", p, p, C, optimize=True)
        W = X - C[:, None, :, None]*X.transpose(0, 3, 2, 1)
        W += 2*np.einsum("kily,ljkx,kj,li,ij->ixjy", p, p, C, C, d, optimize=True)
        W += 2*th[None, :, None, None]*T*th
        W += 2*np.einsum("ki,lj,kxly->ixjy", t0, t0, T, optimize=True)
        W += np.einsum("klij,kxly,ij->ixjy", lT, T, 1 + d, optimize=True)
        s = np.einsum("ki,kxjy->ixjy", t0, T, optimize=True)
        s = s + s.transpose(2, 3, 0, 1)                 # sum over theta_kj T_ik and theta_ki T_kj
        W -= 2*(s*th + th[None, :, None, None]*s)
        one = np.einsum("x,ixjy->ixjy", th**2, T) - 2*np.einsum("ixk,kz,izjy->ixjy", np.einsum("kx,ik->ixk", r2, C), l, T, optimize=True)
        ft = C*(l @ r.T) - 2*t0 @ t0 + 2*C*(l @ m.T)
        one -= np.einsum("ki,kxjy->ixjy", ft, T, optimize=True)
        W += one + one.transpose(2, 3, 0, 1)
        w1 = R*th**2 - 2*np.einsum("kx,ki->ix", r, t0)
        f = l*th - 2*t0 @ l
        w1 = w1 + np.einsum("kz,ixkz->ix", f, T, optimize=True) + 2*th*m - 2*np.einsum("li,lx->ix", t0, m)
        W, w1 = self.outside2(W*self.off, R, L), self.outside(w1, R, L)
        square = constant + np.sum(l1*w1) + np.einsum("ixjy,ixjy,ij->", l2, W, self.weight, optimize=True)
        return m0, square - (m0 - N0)**2

    def observables(self, y):
        """The observables of collision_box.summary from <Psi~| O |Psi>, without the distribution over the halves. The values are complex, and the imaginary part is an error of the truncation."""
        R, L, T, l1, l2 = self.functions(y)
        zero, H = np.zeros((self.box.n_components,) + (self.box.N,)*2, complex), np.array([self.box.h + 0j]*self.box.n_components)
        full = self.energy(R, L, T, l1, l2, H)
        kinetic = np.sum(full["gamma"].transpose(0, 2, 1)*H)
        contact = CoupledCluster(replace(self.box, g=tuple(tuple(float(i != j) for j in range(len(self.box.g))) for i in range(len(self.box.g))), d=0.0), self.components)
        pairs = contact.energy(R, L, T, l1, l2, zero, gradient=False)["E"]
        out = summary(self.box, full["gamma"], np.array([1.0]), pairs, full["E"] - kinetic)
        out["mean"], out["variance"] = self.half_variance(R, L, T, l1, l2, full["gamma"])
        out.pop("half")
        return out


class Evolution(CoupledCluster):
    """Evolution with one of the forms "fixed", "mean-field", and "adaptive".

    The state is a dictionary of arrays. phi are the occupied orbitals with R = phi + t and L = phi^* for the first two forms, and R and L are evolved for the third one. Lambda is stored without the occupied part of phi or R."""
    RIGHT, LEFT = ("phi", "t", "T", "R"), ("l1", "l2", "L")

    def __init__(self, box, components, form):
        super().__init__(box, components)
        if form not in ("fixed", "mean-field", "adaptive"):
            raise ValueError("unknown form of the orbitals")
        self.form = form

    def initial(self, R, L, T, l1=None, l2=None):
        """The state with T_1 = 0 for L = R^*. The form adaptive also accepts other biorthogonal orbitals and requires Lambda_1 = 0, and a given l1 is not used by it."""
        zero = np.zeros((self.A, self.box.N), complex)
        l1, l2 = zero if l1 is None else l1, np.zeros(T.shape, complex) if l2 is None else l2
        if self.form == "adaptive":
            return dict(R=R + 0j, L=L + 0j, T=T + 0j, l2=l2 + 0j)
        phi = L.conj()
        if np.abs((phi.conj() @ phi.T - np.eye(self.A))*self.same).max() > 1e-8:
            raise ValueError("the left orbitals have to be orthonormal")
        return dict(phi=phi + 0j, t=R - phi, T=T + 0j, l1=self.outside(l1, L, phi) + 0j, l2=self.outside2(l2, L, phi) + 0j)

    def functions(self, y):
        if self.form == "adaptive":
            return y["R"], y["L"], y["T"], np.zeros(y["R"].shape, complex), y["l2"]
        return y["phi"] + y["t"], y["phi"].conj(), y["T"], y["l1"], y["l2"]

    def field(self, R, L):
        rho = np.einsum("si,ix,ix->sx", self.one, R, L)
        return self.g @ rho + np.einsum("stu,tx,ux->sx", self.three, rho, rho, optimize=True)/2

    def rotation(self, out, R, L):
        """The functions q_i = K R_i and k_i = L_i K of the part of the one-body operator K that mixes occupied and excited states.

        With M[j, i] = <c^dag_j c_i> and the density D of the excited states, the conditions are sum_j M[j, i] k_j - k_i D = dE/dR_i and sum_j M[i, j] q_j - D q_i = dE/dL_i. They are solved for the eigenvectors of M."""
        GR, GL = self.outside(out["dR"], L, R), self.outside(out["dL"], R, L)
        q, k, gap = np.zeros(R.shape, complex), np.zeros(R.shape, complex), np.inf
        N = self.box.N
        for s in range(self.box.n_components):
            n = np.flatnonzero(self.components == s)
            r, l, g = R[n], L[n], out["gamma"][s]
            Q = np.eye(N) - r.T @ l
            D, M = Q @ g @ Q, (l @ g @ r.T).T
            m, V = np.linalg.eig(M.T)
            a = np.linalg.solve(V, GR[n])
            k[n] = V @ np.array([np.linalg.solve((m[j]*np.eye(N) - D).T, a[j]) for j in range(len(n))])
            m, V = np.linalg.eig(M)
            a = np.linalg.solve(V, GL[n])
            q[n] = V @ np.array([np.linalg.solve(m[j]*np.eye(N) - D, a[j]) for j in range(len(n))])
            gap = min(gap, np.linalg.svd(m[:, None, None]*np.eye(N) - D, compute_uv=False).min())
        self.gap = gap                                  # the smallest singular value of the equations
        return q, k

    def derivative(self, y):
        """Time derivatives without the terms of the hopping for the forms with moving orbitals."""
        R, L, T, l1, l2 = self.functions(y)
        zero = np.zeros((self.box.n_components,) + (self.box.N,)*2, complex)
        if self.form == "fixed":
            out = self.energy(R, L, T, l1, l2, zero + self.box.h)
            return dict(phi=0*y["phi"], t=-1j*out["W1"], T=-1j*out["W2"], l1=1j*self.outside(out["dR"], L, y["phi"]), l2=1j*self.outside2(out["dT"], L, y["phi"]))
        if self.form == "mean-field":
            phi = y["phi"]
            F = self.field(phi, phi.conj())
            out, V = self.energy(R, L, T, l1, l2, zero, -F), F[self.components]
            return dict(phi=-1j*V*phi, t=-1j*(V*y["t"] + out["W1"]), T=-1j*(self.act(V, T) + out["W2"]), l1=1j*(V*l1 + self.outside(out["dR"], L, phi)),
                        l2=1j*(self.act(V, l2) + self.outside2(out["dT"], L, phi)))
        F = self.field(R, L)
        out, V = self.energy(R, L, T, l1, l2, zero, -F), F[self.components]
        q, k = self.rotation(out, R, L)

        def mix(x, outer, inner):
            """sum_j outer_j (inner_j x) for both nucleons."""
            z = np.einsum("jx,jz,izky,ij->ixky", outer, inner, x, self.same, optimize=True)
            return z + z.transpose(2, 3, 0, 1)
        return dict(R=-1j*(V*R + q), L=1j*(V*L + k), T=-1j*(self.act(V, T) + mix(T, R, k) + out["W2"]), l2=1j*(self.act(V, l2) + mix(l2, L, q) + self.outside2(out["dT"], L, R)))

    def hop(self, y, U):
        """Apply the hopping U of one nucleon to the right functions and U^-1 to the left functions."""
        if self.form == "fixed":
            return y
        out = {}
        for name, x in y.items():
            V = U if name in self.RIGHT else U.conj()
            out[name] = x @ V if x.ndim == 2 else ((x @ V).transpose(2, 3, 0, 1) @ V).transpose(2, 3, 0, 1)
        return out

    def evolve(self, y, dt, n):
        """n Runge-Kutta steps of fourth order, where the hopping is applied exactly for the forms with moving orbitals."""
        U, half = self.box.hopping(dt), self.box.hopping(dt/2)
        add = lambda a, c, b: {k: a[k] + c*b[k] for k in a}
        for _ in range(n):
            a = self.derivative(y)
            middle = self.hop(y, half)
            b = self.derivative(self.hop(add(y, dt/2, a), half))
            c = self.derivative(add(middle, dt/2, b))
            d = self.derivative(add(self.hop(y, U), dt, self.hop(c, half)))
            y = add(add(self.hop(add(y, dt/6, a), U), dt/3, self.hop(add(b, 1, c), half)), dt/6, d)
        return y

    def record(self, y):
        """Numbers that do not require the exact state: the norms of T_1, T_2, Lambda_1, and Lambda_2, and the norm of R L, which is the square root of the number of nucleons for L = R^* without T_1."""
        R, L, T, l1, l2 = self.functions(y)
        norm = lambda x: np.sqrt(np.einsum("ixjy,ij->", np.abs(x)**2, self.weight))
        return dict(t1=np.linalg.norm(y["t"]) if "t" in y else np.linalg.norm(R - self._parallel(R, L)), t2=norm(T), l1=np.linalg.norm(l1), l2=norm(l2), orbitals=np.linalg.norm(R)*np.linalg.norm(L)/self.A)

    def _parallel(self, R, L):
        """The part of R in the space of the functions L^*."""
        out = np.zeros(R.shape, complex)
        for s in range(self.box.n_components):
            n = self.components == s
            u = np.linalg.qr(L[n].conj().T)[0]
            out[n] = (u @ (u.conj().T @ R[n].T)).T
        return out


def deuteron_amplitudes(M):
    """R, L, T, and l2 of one deuteron with the normalized matrix M[x, y] from the singular value decomposition. This is exact."""
    u, s, v = np.linalg.svd(M)
    R, N = np.array([u[:, 0], v[0]]), len(M)
    t = (u[:, 1:]*s[1:]) @ v[1:]/s[0]
    T = np.zeros((2, N, 2, N), complex)
    T[0, :, 1], T[1, :, 0] = t, t.T
    return R, R.conj(), T, T.conj()*s[0]**2


def _ring_back(x, y, M, g):
    g = g.reshape(M)
    accumulate(x, (g @ y.v.reshape(M).T).reshape(x.v.shape))
    accumulate(y, (x.v.reshape(M).T @ g).reshape(y.v.shape))
