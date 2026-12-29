"""Standard evolution, J-integrated form, split evolution, positive fit. python exp1.py NX NY NZ A [smax]"""
import sys, time
import numpy as np
from common import *

shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
smax = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
g = (float(sys.argv[6]), float(sys.argv[7])) if len(sys.argv) > 7 else (20.0, -15.654)
c = Case(shape, A, g)
values, pairs = c.expectations()
dt, every = 0.005, 2
ds = dt*every
tmax = 2*smax
steps = round(tmax/dt)
t = ds*np.arange(steps//every + 1)
ref = c.reference(t)
norm = c.w.sum()
out = {}
for form in ("1:field", "2:field", "2:pairs"):
    rank = int(form[0])
    P = Probe(c.box.h, c.box.V, c.rho, rank, pairs if form == "2:pairs" else None)
    t0 = time.time()
    Cs, vecs = [], []
    ns = round(smax/ds)
    for i, (th, Y) in enumerate(P.evolve(c.theta, dt, steps, every)):
        Cs.append([x(th, Y) for x in values])
        if i <= ns:
            a = c.apply_dag(th, Y)
            a = a - np.vdot(c.psi, a)*c.psi
            if i == 3:      # checks: standard form from the vector, and the symmetry for a(-s)
                chk = np.vdot(a, c.chi)
                print(form, "check vector vs Expectation", abs(chk - Cs[-1][0])/abs(chk))
            vecs.append(a.astype(np.complex64).ravel())
    Cs = np.array(Cs)
    C, CJ = Cs[:, 0], Cs[:, 1]
    est = error_estimate(t, C, CJ)
    Ct = C + est                                # C(0) - i int <Theta(s) J>
    vecs = np.array(vecs)
    if form == "2:field":
        # direct check of a(-s) at one time
        gen = P.evolve(c.theta, -dt, 3*every, every)
        for i, (th, Y) in enumerate(gen):
            pass
        am = c.apply_dag(th, Y); am = am - np.vdot(c.psi, am)*c.psi
        ar = c.reversed(vecs[3].reshape(c.psi.shape).astype(complex))
        print("check a(-s) by symmetry:", np.abs(am - ar).max()/np.abs(am).max())
    rev = np.array([c.reversed(v.reshape(c.psi.shape)).ravel() for v in vecs])
    G2 = vecs.conj() @ rev.T                    # <a(s_i)| a(-s_j)> = C(s_i + s_j)
    G1 = vecs.conj() @ vecs.T                   # <a(s_i)| a(s_j)> = C(s_i - s_j)
    Csp = np.zeros(2*ns + 1, complex); spread = np.zeros(2*ns + 1)
    Cav = np.zeros(2*ns + 1, complex)
    for k in range(2*ns + 1):
        i = k//2
        Csp[k] = G2[i, k - i] if k % 2 == 0 else (G2[i, k - i] + G2[k - i, i])/2
        diag = np.array([G2[i, k - i] for i in range(max(0, k - ns), min(k, ns) + 1)])
        spread[k] = np.abs(diag - Csp[k]).max()
        Cav[k] = diag.mean()
    normdev = np.abs(np.diag(G1).real/G1[0, 0].real - 1)
    print(f"{form}: evolution+vectors {time.time()-t0:.0f}s; norm <a(s)|a(s)>/C(0)-1 at s=0.1,0.2,0.3,0.4,0.5:", *[f"{normdev[min(round(x/ds), ns)]:.3f}" for x in (0.1, 0.2, 0.3, 0.4, 0.5)])
    errC = lambda Z: np.abs(Z - ref[:len(Z)])/norm
    def t05(Z):
        late = np.flatnonzero(errC(Z) > 0.05)
        return t[max(late[0] - 1, 0)] if len(late) else t[len(Z) - 1]
    print(f"   t05: standard {t05(C):.3f}  J-form {t05(Ct):.3f}  split {t05(Csp):.3f}")
    print("   |C-ref|/C(0) at t=0.1,0.2,0.4,0.6,0.8,1.0: ")
    for name, Z in (("standard", C), ("J-form", Ct), ("split", Csp)):
        print(f"      {name:9s}", *[f"{errC(Z)[min(round(x/ds), len(Z)-1)]:.4f}" for x in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)])
    print("      split spread over the antidiagonal /C(0):", *[f"{spread[min(round(x/ds), 2*ns)]/norm:.4f}" for x in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)])
    for eps in (5, 10, 20):
        T, total = stopping_time(t, C, est, W, eps)
        e_std = errors(c, t, C, eps, T)
        e_J = errors(c, t, Ct, eps, T)
        e_sp = errors(c, t, Csp, eps, min(T, tmax))
        e_cut = errors(c, t, ref, eps, T)
        # rule for the split form: spread as the estimate of the error
        Tsp, tot_sp = stopping_time(t, Csp, spread.astype(complex), W, eps)
        e_sp2 = errors(c, t, Csp, eps, Tsp)
        # positive fits at T of the rule
        S = c.S(eps)
        fit = lambda Z, TT: np.abs(positive_fit(t, Z, eps, TT)[0] - S).max()/S.max()
        print(f"   eps={eps:2d} T_rule={T:.2f} est={total[round(T/ds)]/S.max():.3f} | standard: at T {e_std[0]:.3f} best {e_std[1]:.3f}@{e_std[2]:.2f} | J-form: at T {e_J[0]:.3f} best {e_J[1]:.3f}@{e_J[2]:.2f} | "
              f"split: at T {e_sp[0]:.3f} best {e_sp[1]:.3f}@{e_sp[2]:.2f}, own rule T={Tsp:.2f} err {e_sp2[0]:.3f} est {tot_sp[round(Tsp/ds)]/S.max():.3f} | exact cut at T {e_cut[0]:.3f}")
        print(f"          positive fit on [0,T_rule]: standard {fit(C, T):.3f}  J-form {fit(Ct, T):.3f}  split(T={Tsp:.2f}) {fit(Csp, Tsp):.3f}  exact C {fit(ref, T):.3f}", flush=True)
    out[form] = dict(C=C, CJ=CJ, Csp=Csp, spread=spread)
np.savez(f"exp1_{'x'.join(map(str, shape))}_A{A}_g{g[0]:g}.npz", t=t, ref=ref, e=c.e, w=c.w, **{f"{k}_{n}": v for k, d in out.items() for n, v in d.items()})
