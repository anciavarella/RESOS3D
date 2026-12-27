import time
import numpy as np
from scipy.optimize import nnls
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe, error_estimate, stopping_time
from rlm3d.alpha_cubic import averaged_response

W = np.arange(0, 80.1, 1.0)


def transform(t, c, eps):
    x = np.exp(1j*np.multiply.outer(W + 1j*eps, t))*c*(t[1] - t[0])
    s = np.concatenate([np.zeros((len(W), 1)), np.cumsum((x[:, 1:] + x[:, :-1])/2, axis=1)], axis=1)
    return s.real/np.pi


class Case:
    def __init__(self, shape, A, g=(20.0, -15.654), q=(0.0, 0.79, 0.79)):
        t0 = time.time()
        self.box = box = OpenBox(shape, 2.0, g)
        self.X = X = ExactNucleus(box, A//4)
        self.E, self.psi = X.ground_state()
        self.theta, self.right, self.J = box.probe(q)
        self.rho = X.density(self.psi)
        self.mean = 4*np.sum(self.right*self.rho)
        self.chi = X.act(X.one_body(self.right), self.psi) - self.mean*self.psi
        e, w = X.response(self.chi)
        self.e, self.w = e - self.E, w
        self.N, self.D = box.N, X.D
        self.mats = np.zeros((self.N, self.N, self.D, self.D))
        for (k, m), (i, j, s) in X.elements.items():
            self.mats[k, m, i, j] = s
        self.q = np.array(q)
        print(f"case {shape} A={A} E={self.E:.3f} dim={self.D**4} strength={w.sum():.4f} mean energy={np.sum(self.e*w)/w.sum():.2f} setup {time.time()-t0:.1f}s", flush=True)

    def S(self, eps):
        return averaged_response(self.e, self.w, W, eps)

    def reference(self, t):
        return np.exp(-1j*np.outer(t, self.e)) @ self.w

    def expectations(self):
        X, psi = self.X, self.psi
        v = [X.expectation(psi, self.chi), X.expectation(psi, X.act(X.one_body(self.J), psi))]
        pairs = X.expectation(psi, psi).two.real
        return v, pairs

    def one_body(self, A):
        return np.einsum("km,kmij->ij", A, self.mats)

    def bvecs(self):
        if not hasattr(self, "_b"):
            self._b = np.array([[self.X.act(self.mats[l, o], self.psi) for o in range(self.N)] for l in range(self.N)])
        return self._b

    def apply_dag(self, theta, Y):
        """Theta_trunc^dag |Psi> for the coefficients theta, Y of probe_cubic.py."""
        X, psi = self.X, self.psi
        th = theta.conj().T
        if Y is None:
            return X.act(self.one_body(th), psi.astype(complex))
        Yd = Y.conj().transpose(2, 3, 0, 1)
        out = X.act(self.one_body(th - 0.5*np.einsum("kllp->kp", Yd)), psi.astype(complex))
        b = self.bvecs()
        for l in range(self.N):
            for o in range(self.N):
                out += 0.5*X.act(self.one_body(Yd[:, l, :, o]), b[l, o])
        return out

    def parity(self, v):
        """Inversion of the box on a state (sites reversed in every direction)."""
        X = self.X
        perm = np.array([X.index[tuple(sorted(self.N - 1 - np.array(s)))] for s in X.sets])
        return v[np.ix_(perm, perm, perm, perm)]

    def reversed(self, a):
        """a(-s) from a(s) by time reversal and inversion."""
        c = (self.box.x.max(axis=0)*self.box.a) @ self.q
        return np.exp(1j*c)*self.parity(a).conj()


def errors(case, t, C, eps, T=None):
    """Error of S from C cut at each time, relative to the largest exact S: at T (if given), best, T_best."""
    S = case.S(eps)
    err = np.abs(transform(t, C, eps) - S[:, None]).max(axis=0)/S.max()
    k = None if T is None else int(round(T/(t[1] - t[0])))
    return (err[k] if k is not None else np.nan), err.min(), t[err.argmin()]


def pole_error(case, e, w, eps):
    S = case.S(eps)
    return np.abs(averaged_response(e, w, W, eps) - S).max()/S.max()


def positive_fit(t, C, eps, T, emax=200.0, de=1.0, extra=None):
    """Nonnegative strengths on a grid of energies fitted to C on [0, T]; returns S(W) of the fit with all times."""
    k = int(round(T/(t[1] - t[0]))) + 1
    grid = np.arange(0.0, emax + de/2, de)
    M = np.exp(-1j*np.outer(t[:k], grid))
    A = np.concatenate([M.real, M.imag])
    b = np.concatenate([C[:k].real, C[:k].imag])
    if extra is not None:        # rows of moments: (power, value, weight)
        for p, val, wt in extra:
            A = np.concatenate([A, wt*grid[None]**p])
            b = np.append(b, wt*val)
    x, _ = nnls(A, b, maxiter=20000)
    return averaged_response(grid, x, W, eps), grid, x
