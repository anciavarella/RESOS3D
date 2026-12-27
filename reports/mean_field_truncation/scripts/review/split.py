"""Reviewer's own split evolution C(t) = <a(t/2)|a(-t/2)>, a(s) = Theta_trunc(s)^dag |Psi>, a(-s) from an evolution with -dt (no symmetry used)."""
import sys, time, numpy as np
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe, error_estimate, stopping_time
shape = tuple(map(int, sys.argv[1:4])); A = int(sys.argv[4]); form = sys.argv[5]; smax = float(sys.argv[6])
W = np.arange(0, 80.1, 1.0)
box = OpenBox(shape, 2.0, (20.0, -15.654)); X = ExactNucleus(box, A//4); N = box.N
E0, psi = X.ground_state(); rho = X.density(psi)
theta, right, J = box.probe((0.0, 0.79, 0.79))
mean = 4*np.sum(right*rho)
chi = X.act(X.one_body(right), psi) - mean*psi
e, w = X.response(chi); e = e - E0
G = X.expectation(psi, psi).two.real if form == "2:pairs" else None
P = Probe(box.h, box.V, rho, int(form[0]), G)
def ob(Amat):
    return X.one_body(Amat)
unit = lambda l, m: ob(np.eye(N)[:, [l]] @ np.eye(N)[[m], :]).real
b = {(lp, l): X.act(unit(lp, l), psi) for lp in range(N) for l in range(N)}
def adag(th, Y):
    out = X.act(ob(th.conj().T), psi.astype(complex))
    if Y is not None:
        Yc = Y.conj()
        out -= 0.5*X.act(ob(np.einsum("klpk->pl", Yc)), psi.astype(complex))       # - delta(k, l') E_{k' l}
        for lp in range(N):
            for l in range(N):
                out += 0.5*X.act(ob(Yc[:, l, :, lp].T), b[lp, l].astype(complex))   # E_{k' k} E_{l' l}
    return out - np.vdot(psi, out)*psi
dt = 0.005; ns = round(smax/dt)
t0 = time.time()
plus = [adag(*x).ravel() for x in P.evolve(theta, dt, ns)]
minus = [adag(*x).ravel() for x in P.evolve(theta, -dt, ns)]
print("check a(0) = chi:", np.abs(plus[0] - chi.ravel()).max(), f"vectors {time.time()-t0:.0f} s", flush=True)
t = 2*dt*np.arange(ns + 1)
Csp = np.array([np.vdot(p, m) for p, m in zip(plus, minus)])
# standard form on the same grid t: <a(t)|chi>
tt = dt*np.arange(ns + 1)
Cstd_short = np.array([np.vdot(p, chi.ravel()) for p in plus])
ref = np.exp(-1j*np.outer(t, e)) @ w
print("|Csp-ref|/C0 at t=0.1,0.2,0.3,0.4:", *[f"{abs(Csp[round(x/0.01)]-ref[round(x/0.01)])/w.sum():.4f}" for x in (0.1, 0.2, 0.3, 0.4) if x <= t[-1]])
refs = np.exp(-1j*np.outer(tt, e)) @ w
print("|Cstd-ref|/C0 at t=0.1,0.2:", *[f"{abs(Cstd_short[round(x/dt)]-refs[round(x/dt)])/w.sum():.4f}" for x in (0.1, 0.2) if x <= tt[-1]])
def transform(t, c, eps):
    x = np.exp(1j*np.multiply.outer(W + 1j*eps, t))*c*(t[1] - t[0])
    s = np.concatenate([np.zeros((len(W), 1)), np.cumsum((x[:, 1:] + x[:, :-1])/2, axis=1)], axis=1)
    return s.real/np.pi
for eps in (5, 10, 20):
    S = np.array([np.sum(w*eps/np.pi/((x - e)**2 + eps**2)) for x in W])
    err = np.abs(transform(t, Csp, eps) - S[:, None]).max(axis=0)/S.max()
    cut = np.abs(transform(t, ref, eps) - S[:, None]).max(axis=0)/S.max()
    pick = [x for x in (0.18, 0.28, 0.4, 0.5) if x <= t[-1] + 1e-9]
    print(f"eps={eps}: split error% at T=" + ", ".join(f"{x}: {100*err[round(x/0.01)]:.1f} (exact cut {100*cut[round(x/0.01)]:.1f})" for x in pick) + f"; best {100*err.min():.1f} at T={t[err.argmin()]:.2f}", flush=True)
np.savez(f"split_{A}_{form.replace(':','_')}.npz", t=t, Csp=Csp, ref=ref)
