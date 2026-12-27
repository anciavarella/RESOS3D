import numpy as np, sys
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe
from direct import Direct, evolve_direct
box = OpenBox((2, 2, 3), 2.0, (20.0, -15.654)); N = box.N; rng = np.random.default_rng(0)
h = box.h.astype(float) + np.diag(rng.normal(size=N))
A = rng.normal(size=(N,N)); rho = A@A.T/N/N
Y = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4); Y = Y + Y.transpose(1,0,3,2); th = rng.normal(size=(N,N)) + 0j
P = Probe(h, box.V, rho, 2); a, b = P.derivative(th, Y)
a = a + 1j*(h @ th - th @ h)
b = b + 1j*(np.einsum("ka,alqp->klqp", h, Y) + np.einsum("la,kaqp->klqp", h, Y) - np.einsum("klap,aq->klqp", Y, h) - np.einsum("klqa,ap->klqp", Y, h))
F = Direct(h, box.V, rho); a2, b2 = F.total(th, Y, np.empty_like(Y))
print("total derivative", np.abs(a2-a).max(), np.abs(b2-b).max())
box = OpenBox((2, 2, 2), 2.0, (20.0, -15.654)); X = ExactNucleus(box, 1)
E, psi = X.ground_state(); theta, right, J = box.probe((0, 0, 1.12)); rho = X.density(psi)
ex = X.expectation(psi, X.act(X.one_body(right), psi) - 4*np.sum(right*rho)*psi)
P = Probe(box.h, box.V, rho, 2); ref = np.array([ex(*y) for y in P.evolve(theta, 0.0025, 240)])
for s in ("rk4", "ck45"):
    C = np.array([ex(*y) for y in evolve_direct(box.h, box.V, rho, theta, 0.01, 60, scheme=s)])
    print(s, "dt 0.01 error", np.abs(C - ref[::4]).max()/abs(ref[0]))
