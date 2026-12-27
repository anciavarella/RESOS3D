"""Divided form C(t) = <Psi| Theta(t/2) Theta^dag(-t/2) |Psi> with the truncated operators applied to the exact state. Writes only to stdout."""
import sys, time
import numpy as np
from rlm3d.alpha_cubic import averaged_response
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe

W = np.arange(0, 80.1, 1.0)
def transform(t, c, eps):
    x = np.exp(1j*np.multiply.outer(W + 1j*eps, t))*c*(t[1] - t[0])
    s = np.concatenate([np.zeros((len(W), 1)), np.cumsum((x[:, 1:] + x[:, :-1])/2, axis=1)], axis=1)
    return s.real/np.pi

shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
g = (20.0, -15.654); q = (0.0, 0.79, 0.79); dt = 0.005; smax = 0.5
box = OpenBox(shape, 2.0, g); N = box.N
X = ExactNucleus(box, A//4)
E, psi = X.ground_state()
theta0, right, J = box.probe(q)
rho = X.density(psi)
mean = 4*np.sum(right*rho)
chi = X.act(X.one_body(right), psi) - mean*psi
e, w = X.response(chi); e = e - E
value = X.expectation(psi, chi)
pairs = X.expectation(psi, psi).two.real
mats = {(k, m): X._matrix((k, m)) if (k, m) in X.elements else None for k in range(N) for m in range(N)}

def apply(theta, Y):
    """(sum theta E + (1/2) sum Y c^dag c^dag c c) psi."""
    one = theta if Y is None else theta - np.einsum("kmml->kl", Y)/2
    out = X.act(X.one_body(one), psi)
    if Y is not None:
        for (k, m), M in mats.items():
            if M is None:
                continue
            inner = X.act(X.one_body(Y[k, :, m, :]), psi)
            out = out + X.act(M, inner)/2
    return out

steps = round(smax/dt)
t = 2*dt*np.arange(steps + 1)
ref = np.exp(-1j*np.outer(t, e)) @ w
for form in sys.argv[5:]:
    rank = int(form[0])
    P = Probe(box.h, box.V, None if form.endswith("none") else rho, rank, pairs if form == "2:pairs" else None)
    C, Cs = [], []
    start = time.time()
    for th, Y in P.evolve(theta0, dt, steps):
        C.append(value(th, Y))
        a = apply(th, Y)
        u = apply(th.conj().T, None if Y is None else Y.conj().transpose(2, 3, 0, 1))
        a = a - psi*np.sum(psi*a); u = u - psi*np.sum(psi*u)
        Cs.append(np.vdot(u, a.conj()))
    C, Cs = np.array(C), np.array(Cs)
    # the usual form on the same grid of t uses the evolution to t, which is taken from exp1 where it exists
    err = np.abs(Cs - ref)/w.sum()
    late = np.flatnonzero(err > 0.05)
    out = [f"A={A} {form} divided: C(0) {Cs[0].real:.4f} (exact {w.sum():.4f}) t05={t[max(late[0]-1,0)] if len(late) else np.nan:.3f}"]
    for eps in (5, 10, 20):
        S = averaged_response(e, w, W, eps)
        error = np.abs(transform(t, Cs, eps) - S[:, None]).max(axis=0)/S.max()
        fixed = " ".join(f"{100*error[round(T/(2*dt))]:.1f}" for T in (0.2, 0.3, 0.5, 0.75, 1.0))
        out.append(f"| eps={eps}: best {100*error.min():.1f} at T={t[error.argmin()]:.2f}; T=.2,.3,.5,.75,1: {fixed}")
    print(*out, f"{time.time()-start:.0f}s", flush=True)
    print("   |dC|/C0 at t=.05,.1,.2,.4,.6,1.0:", " ".join(f"{err[round(T/(2*dt))]:.3f}" for T in (0.05, 0.1, 0.2, 0.4, 0.6, 1.0)), flush=True)
