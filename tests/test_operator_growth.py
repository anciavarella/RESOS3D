"""Expansion of the evolved probe in strings and its operator entanglement (rlm3d/operator_growth.py)."""
from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.operator_growth import ComponentStrings, OperatorGrowth, entropy, needed, schmidt, traceless

G = (20.0, -15.654)


def probe(shape, q):
    box = OpenBox(shape, 2.0, G)
    return box, np.diag(box.probe(q)[0])


def fock(modes):
    """The matrices c_m in the Fock space of the modes."""
    z, c = np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [0.0, 0.0]])
    out = []
    for m in range(modes):
        x = np.eye(1)
        for k in range(modes):
            x = np.kron(x, z if k < m else c if k == m else np.eye(2))
        out.append(x)
    return out


@pytest.mark.parametrize("f", [0.5, 0.2])
def test_strings_are_orthonormal_and_complete(f):
    for N in (1, 2, 3, 4):
        S = ComponentStrings(N)
        assert len(S.strings) == S.D
        M = S.matrix(f).toarray()
        assert np.allclose((M*S.weights(f)) @ M.T, np.eye(S.D))


@pytest.mark.parametrize("f", [0.5, 0.3])
def test_coefficients_agree_with_the_fock_space(f):
    """Theta(t) for two sites and two components from the matrices in the Fock space, with the coefficients from traces with rho_f."""
    box, theta = probe((2, 1, 1), (0.6, 0, 0))
    X, t = OperatorGrowth(box, 2, theta), 0.07
    c = fock(4)                                         # component s and site x are the mode 2 s + x
    n = [x.T @ x for x in c]
    site = [n[0] + n[2], n[1] + n[3]]
    H = sum(box.h[x, y]*c[2*s + x].T @ c[2*s + y] for s in range(2) for x in range(2) for y in range(2))
    H = H + sum(box.V[x, y]*(site[x] @ site[y] - (x == y)*site[x]) for x in range(2) for y in range(2))/2
    U = expm(-1j*H*t)
    O = U.conj().T @ (theta[0]*site[0] + theta[1]*site[1]) @ U
    one = np.eye(16)
    rho = one
    for m in range(4):
        rho = rho @ (f*n[m] + (1 - f)*(one - n[m]))
    got, k = X.coefficients(X.elements(t), f), 0
    for i, j in product(range(6), repeat=2):
        string = one
        for s, (create, remove, z) in enumerate((X.S.strings[i], X.S.strings[j])):
            for m in create:
                string = string @ c[2*s + m].T
            for m in remove:
                string = string @ c[2*s + m]
            for m in z:
                string = string @ (n[2*s + m] - f*one)
        norm = np.sqrt(np.trace(rho @ string.T @ string))
        assert np.isclose(got[i, j], np.trace(rho @ string.T @ O)/norm)
        k += abs(got[i, j])**2
    assert np.isclose(k, np.trace(rho @ O.conj().T @ O).real)


def test_correlator_agrees_with_the_exact_nucleus():
    """The functional of the coefficients gives the correlator of ExactNucleus for eight nucleons on three sites, and the norm does not depend on the time."""
    box, theta = probe((3, 1, 1), (0.79, 0, 0))
    X, f = OperatorGrowth(box, 4, theta), 0.4
    for A in (4, 8):
        v, (e, w), E = X.functional(A, f)
        Y = ExactNucleus(box, A//4)
        E_0, psi = Y.ground_state()
        chi = Y.act(Y.one_body(np.diag(theta.conj())), psi)
        y, u = Y.response(chi - np.sum(psi*chi)*psi)
        assert np.isclose(E, E_0)
        norm = []
        for t in (0.0, 0.05, 0.3):
            c = X.coefficients(X.elements(t), f)
            norm.append(np.sum(np.abs(c)**2))
            assert np.isclose(np.sum(c*v), np.sum(w*np.exp(-1j*e*t)), atol=1e-9)
            assert np.isclose(np.sum(c*v), np.sum(u*np.exp(-1j*(y - E_0)*t)), atol=1e-6)
        assert np.allclose(norm, norm[0])


def test_ranks():
    """Without the interaction Theta(t) has the rank 1, and with it the rank 2 starts with the second power of t."""
    box, theta = probe((3, 1, 1), (0.79, 0, 0))
    part = lambda X, t, r: np.sum(np.abs(X.coefficients(X.elements(t), 0.5))[X.rank >= r]**2)**0.5
    free = OperatorGrowth(box, 2, theta, 0.0)
    assert part(free, 0.3, 2) < 1e-10 < part(free, 0.3, 1)
    X = OperatorGrowth(box, 2, theta)
    assert abs(np.log2(part(X, 2e-3, 2)/part(X, 1e-3, 2)) - 2) < 0.05


def test_operator_entanglement():
    """The values at a cut agree with those of the matrix in the Fock space after the signs of the order are removed, and the terms reproduce the norm and the correlator."""
    box, theta = probe((4, 1, 1), (0.79, 0, 0))
    X, f, t = OperatorGrowth(box, 2, theta), 0.3, 0.2
    c = traceless(X.coefficients(X.elements(t), f))
    v = X.functional(4, f)[0]
    for cut in (X.blocks(sites=(0, 1)), X.blocks(sites=(0,)), X.blocks(components=1)):
        s, parts = schmidt(cut, c, v)
        assert np.allclose(s, schmidt(cut, c), atol=1e-12)
        assert np.isclose(s.sum(), np.sum(np.abs(c)**2)) and np.isclose(parts.sum(), np.sum(c*v))
    # a density operator is a sum of two products at every cut
    c = traceless(X.coefficients(X.elements(0.0), f))
    s = schmidt(X.blocks(sites=(0, 1)), c)
    assert np.sum(s > 1e-12*s[0]) == 2 and entropy(s) <= np.log(2) + 1e-12
    # Fock space with the modes in the order of the sites, for f = 1/2 and for two cuts
    modes = fock(8)
    index = lambda s, x: 2*x + s                        # the four modes of the sites 0 and 1 are the first ones
    n = [sum(modes[index(s, x)].T @ modes[index(s, x)] for s in range(2)) for x in range(4)]
    H = sum(box.h[x, y]*modes[index(s, x)].T @ modes[index(s, y)] for s in range(2) for x in range(4) for y in range(4) if box.h[x, y] != 0)
    H = H + sum(box.V[x, y]*(n[x] @ n[y] - (x == y)*n[x]) for x in range(4) for y in range(4))/2
    e, U = np.linalg.eigh(H)
    O = U.T @ sum(theta[x]*n[x] for x in range(4)) @ U
    O = U @ (np.exp(1j*np.subtract.outer(e, e)*t)*O) @ U.T
    O = O - np.trace(O)/256*np.eye(256)
    # the Jordan-Wigner sign of the left part is contained in the operators at the left, so that the values are those of the operators on 4 + 4 qubits
    for left in (4, 16, 64):
        M = O.reshape(left, 256//left, left, 256//left).transpose(0, 2, 1, 3).reshape(left**2, -1)/16
        want = np.sort(np.linalg.svd(M, compute_uv=False)**2)[::-1]
        got = schmidt(X.blocks(sites={4: (0,), 16: (0, 1), 64: (0, 1, 2)}[left]), traceless(X.coefficients(X.elements(t), 0.5)))
        size = min(len(got), len(want))
        assert np.allclose(got[:size], want[:size], atol=1e-10) and got[size:].sum() + want[size:].sum() < 1e-10


def test_single_precision():
    box, theta = probe((4, 1, 1), (0.79, 0, 0))
    X = OperatorGrowth(box, 2, theta)
    a, b = (traceless(X.coefficients(X.elements(0.2, d), 0.25)) for d in (complex, np.complex64))
    assert b.dtype == np.complex64 and np.abs(a - b).max() < 1e-5*np.abs(a).max()
    s, u = (schmidt(X.blocks(sites=(0, 1)), x) for x in (a, b))
    assert needed(s, 1e-4) == needed(u, 1e-4)


def test_needed():
    assert needed([0.5, 0.3, 0.2], 0.25) == 2 and needed([0.5, 0.3, 0.2], 0.0) == 3
