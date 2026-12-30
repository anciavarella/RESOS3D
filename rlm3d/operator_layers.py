"""Expansion of the evolved probe in strings of operators that are transformed by several layers of rotations and phases (rlm3d/operator_split.py).

With R(K) = exp(i sum_{s,k,k'} K[k, k'] c^dag_ks c_k's) and D(tau) = exp(i tau V_n), where V_n = (1/2) sum_{x,y} V[x, y] (n_x n_y - delta_xy n_x), the operators are

    a_x = Q c_x Q^dag,   Q = R(K_1) D(tau_1) ... R(K_L) D(tau_L) R(K_L+1),

so that the coefficients of Theta(t) in their strings are those of Q^dag Theta(t) Q in the strings of c_x. For K_1 = K_L+1 = h t/(2 L), the other K_l = h t/L, and tau_l = t/L, Q is the symmetric Trotter formula with L steps for exp(i H t), and Q^dag Theta(t) Q differs from Theta by the error of
this formula. This choice is the reference for the optimized layers.

The sum of the magnitudes of the coefficients is minimized with respect to all K_l and tau_l. Its derivatives are obtained by applying the inverse transformations to the derivative with respect to the coefficients. The arrays are symmetric in the components, so that the derivative with respect to a rotation is C times
that of the rotation of the first component. The minimum is found from a small number of starts, and the number of strings is an upper bound of the smallest one.
"""
import numpy as np
from scipy.optimize import minimize

from .operator_split import MovingOperators, rotation

SMOOTH = 1e-12


class LayeredOperators(MovingOperators):
    """The parameters of a circuit are the list [K_1, ..., K_L+1] and the list [tau_1, ..., tau_L]."""

    def trotter(self, t, layers):
        h = self.X.box.h.astype(complex)
        return [h*t/layers*(0.5 if i in (0, layers) else 1.0) for i in range(layers + 1)], [t/layers]*layers

    def layer_elements(self, E, K, tau):
        """The elements of Q^dag O Q after each rotation and each phase, and the matrices of the rotations."""
        steps, W = [E], []
        for i, k in enumerate(K):
            W.append(rotation(self.X, k, 1.0))
            steps.append(self.X.transform(steps[-1], W[-1]))
            if i < len(tau):
                steps.append(steps[-1]*np.exp(-1j*tau[i]*self.difference))
        return steps, W

    def layer_coefficients(self, E, K, tau):
        c = self.X.transform(self.layer_elements(E, K, tau)[0][-1], self.forward)
        c[(0,)*self.X.C] = 0
        return c

    def undo(self, c, K, tau):
        """The elements of the operator with the coefficients c in the strings of the operators a_x."""
        Y = self.X.transform(c, self.M.T.tocsr())
        for i in range(len(K) - 1, -1, -1):
            if i < len(tau):
                Y = Y*np.exp(1j*tau[i]*self.difference)
            Y = self.X.transform(Y, rotation(self.X, K[i], 1.0).conj().T)
        return Y

    def pack_layers(self, K, tau):
        return np.concatenate([self.pack(k, 0.0)[:-1] for k in K] + [tau])

    def unpack_layers(self, p, layers):
        n = self.X.N**2
        return [self.unpack(np.append(p[i*n:(i + 1)*n], 0.0))[0] for i in range(layers + 1)], p[(layers + 1)*n:]

    def value(self, E, p, layers):
        """ln of the sum of the magnitudes and its derivatives with respect to the parameters p."""
        X, (K, tau) = self.X, self.unpack_layers(p, layers)
        steps, W = self.layer_elements(E, K, tau)
        c = X.transform(steps[-1], self.forward)
        c[(0,)*X.C] = 0
        size = np.sqrt(np.abs(c)**2 + SMOOTH)
        total, n = size.sum(), X.N**2
        g, out, place = X.transform(c/size, self.forward.T.tocsr()), np.zeros_like(p), len(steps) - 1
        for i in range(layers, -1, -1):
            if i < layers:
                out[(layers + 1)*n + i] = np.sum(g.conj()*(-1j*self.difference)*steps[place]).real
                g, place = g*np.exp(1j*tau[i]*self.difference), place - 1
            B = W[i].conj().T @ (steps[place].reshape(X.S.D, -1) @ g.reshape(X.S.D, -1).conj().T)
            q = p[i*n:(i + 1)*n]
            for j in range(n):
                step = np.zeros(n + 1)
                step[j] = 1e-5
                change = (rotation(X, self.unpack(np.append(q, 0) + step)[0], 1.0) - rotation(X, self.unpack(np.append(q, 0) - step)[0], 1.0))/2e-5
                out[i*n + j] = X.C*np.einsum("pq,qp->", change, B).real
            g, place = X.transform(g, W[i].conj().T), place - 1
        return np.log(total), out/total

    def optimize_layers(self, E, starts, steps=60):
        """The parameters with the smallest sum of the magnitudes from the starts, which have the same number of layers, and the value."""
        best, layers = None, len(starts[0][1])
        for K, tau in starts:
            fit = minimize(lambda p: self.value(E, p, layers), self.pack_layers(K, tau), jac=True, method="L-BFGS-B", options=dict(maxiter=steps))
            if best is None or fit.fun < best.fun:
                best = fit
        return *self.unpack_layers(best.x, layers), float(best.fun)


class LayeredEvolution:
    """Evolution of Theta(t) = Q Theta' Q^dag with at most size strings in Theta', without the use of the exact Theta(t).

    A step consists of one symmetric Trotter step of Theta(t), a change of the layers Q, and the truncation of Theta' to the strings with the largest magnitudes. The layers are determined from the truncated Theta(t) alone,

    none        Q = 1, which is the propagation of the strings of c_x with a truncation,
    fixed       Q is the Trotter formula with the given number of layers for the time min(t, layers*reach), and is not optimized,
    optimized   the parameters of Q are changed by at most steps iterations from those of the previous step, and at the first steps also from the Trotter formula, such that the sum of the magnitudes in Theta' is as small as possible.

    The Trotter step and the change of Q are applied without a further truncation. Without these truncations the norm is conserved, so that the lost weight is known without a reference.
    """

    def __init__(self, Y, dt, size, layers=0, kind="none", steps=15, reach=0.03):
        self.Y, self.dt, self.size, self.layers, self.kind, self.steps, self.reach = Y, dt, size, layers, kind, steps, reach
        h = Y.X.box.h.astype(complex)
        self.half = rotation(Y.X, h*dt/2, 1.0).conj().T                     # exp(i H_1 dt/2) O exp(-i H_1 dt/2)
        self.K, self.tau = ([], []) if kind == "none" else Y.trotter(0.0, layers)
        self.t = 0.0
        self.c = Y.coefficients(Y.X.elements(0.0))
        self.norm = np.sum(np.abs(self.c)**2)

    def operator(self):
        """The elements of the truncated Theta(t)."""
        return self.Y.undo(self.c, self.K, self.tau) if self.K else self.Y.elements(self.c)

    @property
    def lost(self):
        return float(1 - np.sum(np.abs(self.c)**2)/self.norm)

    def step(self):
        Y, X = self.Y, self.Y.X
        E = X.transform(self.operator(), self.half)*np.exp(1j*self.dt*Y.difference)
        E = X.transform(E, self.half)
        self.t += self.dt
        if self.kind == "fixed":
            self.K, self.tau = Y.trotter(min(self.t, self.layers*self.reach), self.layers)
        elif self.kind == "optimized":
            starts = [(self.K, self.tau)]
            if self.t < self.layers*self.reach + self.dt/2:
                starts.append(Y.trotter(self.t, self.layers))
            self.K, self.tau, _ = Y.optimize_layers(E, starts, self.steps)
        c = Y.layer_coefficients(E, self.K, self.tau) if self.K else Y.coefficients(E)
        if self.size < c.size:
            least = np.partition(np.abs(c).ravel(), c.size - self.size)[c.size - self.size]
            c = np.where(np.abs(c) >= least*(1 - 1e-10), c, 0)
        self.c = c
