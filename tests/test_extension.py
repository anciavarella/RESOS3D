"""Tests of the extension of correlators in time."""
import numpy as np
import pytest

from rlm3d.extension import WIDTH, _kernel, linear_prediction, low_pass, maximum_entropy, positive_spectrum

D = 0.05


def correlator(energies, vectors, n):
    """Values at 0, D, ... for the weights v v^T, one column of vectors for each energy."""
    t = D*np.arange(n)
    return np.einsum("tk,ik,jk->tij", np.exp(-1j*np.outer(t, energies)), vectors, vectors)


E = np.array([-2.0, 1.0, 4.0, 9.0])
V = np.random.default_rng(3).normal(size=(3, 4))


@pytest.mark.parametrize("s", [1, 3])
def test_few_energies(s):
    """A few exponentials are extended without an error by linear prediction and by the positive spectrum."""
    exact = correlator(E, V[:s], 200)
    assert np.abs(linear_prediction(exact[:40], 200, (0.3, 1e-10)) - exact).max() < 1e-5
    grid = np.linspace(-5, 15, 41)              # contains the energies
    assert np.abs(positive_spectrum(exact[:40], D*np.arange(40), D*np.arange(200), grid) - exact).max() < 1e-5


@pytest.mark.parametrize("s", [1, 3])
def test_maximum_entropy(s):
    """An autoregressive process with fewer coefficients than given values is its own extension of maximal entropy."""
    rng = np.random.default_rng(1)
    A = rng.normal(size=(s, s)) + 1j*rng.normal(size=(s, s))
    A = (A + A.T)/2
    A *= 0.8/np.abs(np.linalg.eigvals(A)).max()
    # y(n) = y(n-1) A with y(0) = y(0)^dag and y(0) - A^dag y(0) A positive, which is a stationary process
    y0 = sum(np.linalg.matrix_power(A.conj().T, k) @ np.linalg.matrix_power(A, k) for k in range(400))
    exact = np.array([y0 @ np.linalg.matrix_power(A, n) for n in range(60)])
    assert np.abs(maximum_entropy(exact[:10], 60, 1e-13) - exact).max() < 1e-7*np.abs(y0).max()


def test_extensions_are_bounded_with_errors():
    rng = np.random.default_rng(2)
    exact = correlator(np.sort(rng.uniform(-2, 40, 200)), rng.normal(size=(2, 200))/14, 600)
    noise = 1e-2*(rng.normal(size=(40, 2, 2)) + 1j*rng.normal(size=(40, 2, 2)))
    y = exact[:40] + (noise + noise.transpose(0, 2, 1))/2
    t = D*np.arange(600)
    for x in (linear_prediction(y, 600), maximum_entropy(y, 600), positive_spectrum(y, t[:40], t, np.linspace(-5, 50, 111))):
        assert x.shape == exact.shape and np.abs(x).max() < 3*np.abs(exact[0]).max()


def test_low_pass():
    """The factor is that of the average of the correlator with the kernel."""
    width, e = 0.015, np.array([0.0, 20.0, 60.0, 200.0, 700.0, 1e4])
    f = low_pass(e, width)
    assert np.allclose(f[:3], 1, atol=2e-3) and abs(f[1] - 1) < 1e-4 and np.abs(f[3:]).max() < 0.4 and np.abs(f[4:]).max() < 1e-4
    s = np.linspace(-WIDTH, WIDTH, 200001)
    k = _kernel(s)
    for x, q in zip(e[:5], f):
        y = np.exp(-1j*x*(0.3 + width*s))       # y(t + s) at t = 0.3
        assert np.sum(k*y)/np.sum(k) == pytest.approx(q*np.exp(-0.3j*x), abs=1e-6)


def test_many_energies_and_a_large_order():
    """A large order with roots outside of the unit circle does not give an extension that grows in time."""
    rng = np.random.default_rng(4)
    exact = correlator(np.sort(rng.uniform(-2, 60, 400)), rng.normal(size=(1, 400))/20, 1500)
    y = exact[:200]
    for choice in ((0.45, 1e-1), (0.45, 1e-6), (0.6, 1e-3)):
        x = linear_prediction(y, 1500, choice)
        assert np.abs(x[:200] - y).max() == 0 and np.abs(x).max() < 3*np.abs(y[0]).max()
