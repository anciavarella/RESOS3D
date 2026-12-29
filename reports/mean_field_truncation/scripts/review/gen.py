import sys, numpy as np
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe
shape = tuple(map(int, sys.argv[1:4])); A = int(sys.argv[4])
box = OpenBox(shape, 2.0, (20.0, -15.654)); X = ExactNucleus(box, A//4); N = box.N
E0, psi = X.ground_state(); rho = X.density(psi).real
G = X.expectation(psi, psi).two.real
h = box.h.astype(float)
def hop(theta, Y):
    dth = 1j*(h @ theta - theta @ h)
    if Y is None: return dth, None
    dY = 1j*(np.einsum("ak,alop->klop", h, Y) + np.einsum("bl,kbop->klop", h, Y) - np.einsum("klap,ao->klop", Y, h) - np.einsum("kloa,ap->klop", Y, h))
    return dth, dY
# check the sign of hop against Probe.free
P = Probe(h, box.V, rho, 2)
rng = np.random.default_rng(1)
th = rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N)); Y = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4); Y = Y + Y.transpose(1, 0, 3, 2)
tau = 1e-6; e, w = np.linalg.eigh(h); u = (w*np.exp(-1j*e*tau)) @ w.T
a, b = P.free(th, Y, u); c, d = hop(th, Y)
print("hop check", np.abs((a - th)/tau - c).max(), np.abs((b - Y)/tau - d).max())
def spectrum(name, P):
    if P.rank == 1:
        M = np.zeros((N*N, N*N), complex)
        for i in range(N*N):
            t = np.zeros(N*N, complex); t[i] = 1; t = t.reshape(N, N)
            M[:, i] = (P.derivative(t, None)[0] + hop(t, None)[0]).ravel()
    else:
        n1, n2 = N*N, N**4
        M = np.zeros((n1 + n2, n1 + n2), complex)
        for i in range(n1 + n2):
            v = np.zeros(n1 + n2, complex); v[i] = 1
            t, Y = v[:n1].reshape(N, N), v[n1:].reshape((N,)*4)
            Y = (Y + Y.transpose(1, 0, 3, 2))/2
            d1, d2 = P.derivative(t, Y); h1, h2 = hop(t, Y)
            asym = np.abs((d2 + h2) - (d2 + h2).transpose(1, 0, 3, 2)).max()
            assert asym < 1e-10, asym
            M[:n1, i] = (d1 + h1).ravel(); M[n1:, i] = (d2 + h2).ravel()
    ev = np.linalg.eigvals(M)
    g = np.sort(ev.real)[::-1]
    print(f"{name}: dim {len(M)}, max Re {g[0]:.4f}, top growth rates {np.round(g[:8], 3)}, number with Re>1e-6: {(g > 1e-6).sum()}, with Re>1: {(g>1).sum()}, min Re {g[-1]:.4f}, max|Im| {np.abs(ev.imag).max():.1f}", flush=True)
    return ev
spectrum("1:none", Probe(h, box.V, None, 1))
spectrum("1:field", Probe(h, box.V, rho, 1))
spectrum("2:none", Probe(h, box.V, None, 2))
spectrum("2:field", Probe(h, box.V, rho, 2))
spectrum("2:pairs", Probe(h, box.V, rho, 2, G))
