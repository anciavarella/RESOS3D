"""Extension in time of correlators that are known up to a time t_max (Stage 15).

A correlator is y(t) = sum_k w_k exp(-i E_k t), where w_k is a number for one source and a symmetric matrix for
several sources. It is given on a uniform grid t = 0, d, ..., and the functions of this module return its values at
later points of the grid. All parameters are chosen from the given values. The arrays have the shape (n, s, s),
where s is the number of sources.

linear_prediction  y_n = sum_k a_k y_(n-k) with numbers a_k that are common to all sources. The roots of the
                   polynomial that are outside of the unit circle are moved onto the circle.
maximum_entropy    the same with matrices a_k from the Toeplitz matrix of all given values. This is the extension
                   with the largest entropy of the spectrum among those with a positive-semidefinite Toeplitz matrix.
positive_spectrum  y(t) = sum_j x_j exp(-i E_j t) with x_j >= 0 on a grid of energies.

The local interpolating operators have a large weight at energies up to 10^4 MeV, which cannot be resolved on the
grid. Therefore, the correlator is filtered before the extension (low_pass).
"""
import numpy as np
from scipy.optimize import nnls

WIDTH = 5.0                     # half of the range of the filter in units of its width in time


def _kernel(x):
    """Inverse Fourier transform of exp(-q) (1 + q + q^2/2 + q^3/6) with q = k^2/2, at the time x."""
    x2 = x*x
    h2, h4, h6 = x2 - 1, x2*x2 - 6*x2 + 3, x2**3 - 15*x2*x2 + 45*x2 - 15
    return np.exp(-x2/2)/np.sqrt(2*np.pi)*(1 - h2/2 + h4/8 - h6/48)


def low_pass(energies, width):
    """Factor of the weight at every energy after the average of y over times up to WIDTH width before and after t.

    The factor is one up to corrections of order (E width)^8 at small energies and vanishes at large energies. The average of
    y(t + s) uses y(-t) = y(t)^*, so that the filtered correlator is known up to t_max - WIDTH width.
    """
    x, g = np.polynomial.legendre.leggauss(60)
    s = (x + 1)*WIDTH/2
    k = g*WIDTH*_kernel(s)
    # the integral is a cosine transform. Beyond the given argument the oscillation is not resolved by the rule,
    # and the factor is below 1e-6 there up to the value at the end of the range of the average
    e = np.abs(np.asarray(energies, float))*width
    out = np.zeros(e.shape)
    ok = e < 15
    out[ok] = np.cos(np.multiply.outer(e[ok], s)) @ k/k.sum()
    return out


def _blocks(y):
    y = np.asarray(y, complex)
    return y[:, None, None] if y.ndim == 1 else y


def _predict(y, order, rcond):
    """Coefficients a_1, ..., a_order of the least squares fit for all elements of the matrices."""
    n, s, _ = y.shape
    i, j = np.triu_indices(s)
    z = y[:, i, j]
    index = np.arange(order, n)[:, None] - np.arange(1, order + 1)
    A = z[index].transpose(0, 2, 1).reshape(-1, order)
    return np.linalg.lstsq(A, z[order:].ravel(), rcond=rcond)[0]


def _exponentials(y, a, rcond, n_total):
    """y_n = sum_k c_k r_k^n with the roots r_k of the polynomial, of which none is outside of the unit circle.

    The coefficients c_k are fitted to the given values. The recursion with the coefficients of a new polynomial is
    not used, since these are not accurate at a large order and the recursion then grows without a bound.
    """
    r = np.roots(np.concatenate([[1], -a]))
    r = r/np.maximum(np.abs(r), 1)
    V = r**np.arange(n_total)[:, None]
    n = len(y)
    c = np.linalg.lstsq(V[:n], y.reshape(n, -1), rcond=rcond)[0]
    out = (V @ c).reshape((n_total,) + y.shape[1:])
    out[:n] = y
    return out


def _hold_out(y, candidates, extend):
    """The candidate with the smallest error on the last quarter of the values after a fit to the other values."""
    k = 3*len(y)//4
    best, value = None, np.inf
    for c in candidates:
        x = extend(y[:k], c, len(y))
        e = np.abs(x[k:] - y[k:]).max() if np.all(np.isfinite(x)) else np.inf
        if e < value:
            best, value = c, e
    return best


def linear_prediction(y, n_total, choice=None):
    """Values at the points 0, ..., n_total - 1, of which the first len(y) are y. choice is (order/len(y), rcond)."""
    def extend(x, c, total):
        return _exponentials(x, _predict(x, max(1, int(c[0]*len(x))), c[1]), c[1], total)

    y = _blocks(y)
    choice = choice or _hold_out(y, [(f, r) for f in (0.1, 0.2, 0.3, 0.45, 0.6) for r in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6)], extend)
    return extend(y, choice, n_total)


def maximum_entropy(y, n_total, ridge=None):
    """The same with matrices for the coefficients. ridge is added to the diagonal in units of the largest y(0)."""
    def extend(x, r, total):
        n, s, _ = x.shape
        m = n - 1
        lag = np.arange(m)[:, None] - np.arange(m)
        T = np.where((lag >= 0)[..., None, None], x[np.abs(lag)], x[np.abs(lag)].conj().transpose(0, 1, 3, 2))
        T = T.transpose(0, 2, 1, 3).reshape(m*s, m*s)       # y(i - j) for the equations y_n = sum_k y_(n-k) a_k
        T = (T + T.conj().T)/2
        low = np.linalg.eigvalsh(T)[0]
        T[np.diag_indices(m*s)] += r*np.abs(x[0]).max() + max(0.0, -low)
        a = np.linalg.solve(T, x[1:].reshape(m*s, s)).reshape(m, s, s)
        out = np.zeros((total, s, s), complex)
        out[:n] = x
        flat = a.reshape(m*s, s)
        for q in range(n, total):
            out[q] = out[q - 1:q - m - 1:-1].transpose(1, 0, 2).reshape(s, m*s) @ flat if q > m else 0
        return out

    y = _blocks(y)
    ridge = ridge if ridge is not None else _hold_out(y, 10.0**-np.arange(1, 8), extend)
    return extend(y, ridge, n_total)


def positive_spectrum(y, times, all_times, energies):
    """Fit with nonnegative weights at the given energies, evaluated at all_times.

    For several sources the fit is applied to the correlators of the sources i and of the sums i + j, for which the
    weights are nonnegative, and the element (i, j) is obtained from them. The sources are normalized by y(0).
    """
    y = _blocks(y)
    s = y.shape[1]
    A = np.exp(-1j*np.outer(times, energies))
    A = np.vstack([A.real, A.imag])
    B = np.exp(-1j*np.outer(all_times, energies))
    scale = np.sqrt(np.abs(np.einsum("ii->i", y[0])))
    y = y/np.outer(scale, scale)

    def fit(x):
        return B @ nnls(A, np.concatenate([x.real, x.imag]), maxiter=50*len(energies))[0]

    single = [fit(y[:, i, i]) for i in range(s)]
    out = np.zeros((len(all_times), s, s), complex)
    for i in range(s):
        out[:, i, i] = single[i]
        for j in range(i):
            total = fit(y[:, i, i] + y[:, j, j] + 2*(y[:, i, j] + y[:, j, i])/2)
            out[:, i, j] = out[:, j, i] = (total - single[i] - single[j])/2
    return out*np.outer(scale, scale)
