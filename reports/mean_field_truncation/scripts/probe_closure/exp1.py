"""Moment forms of the correlator: C^(m)(t) from <Theta_trunc(s) (H-E)^m Theta^dag>, integrated m times. Writes only to stdout."""
import sys, time
import numpy as np
from rlm3d.alpha_cubic import averaged_response
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe, error_estimate, stopping_time

W = np.arange(0, 80.1, 1.0)
def transform(t, c, eps):
    x = np.exp(1j*np.multiply.outer(W + 1j*eps, t))*c*(t[1] - t[0])
    s = np.concatenate([np.zeros((len(W), 1)), np.cumsum((x[:, 1:] + x[:, :-1])/2, axis=1)], axis=1)
    return s.real/np.pi
def integral(t, f, exact_slope=None):
    dt = t[1]-t[0]
    step = (f[1:]+f[:-1])/2*dt
    slope = np.gradient(f, t, edge_order=2)
    step = step - (slope[1:]-slope[:-1])*dt**2/12
    return np.concatenate([[0], np.cumsum(step)])

shape, A = tuple(map(int, sys.argv[1:4])), int(sys.argv[4])
g = (20.0, -15.654); q = (0.0, 0.79, 0.79); dt = 0.005; tmax = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
M = 3
start = time.time()
box = OpenBox(shape, 2.0, g)
X = ExactNucleus(box, A//4)
E, psi = X.ground_state()
theta, right, J = box.probe(q)
rho = X.density(psi)
mean = 4*np.sum(right*rho)
chi = X.act(X.one_body(right), psi) - mean*psi
e, w = X.response(chi); e = e - E
chis = [chi]
for k in range(M):
    chis.append(X.apply(chis[-1]) - E*chis[-1])
values = [X.expectation(psi, c) for c in chis]
pairs = X.expectation(psi, psi).two.real
steps = round(tmax/dt); t = dt*np.arange(steps+1)
ref = [np.exp(-1j*np.outer(t, e)) @ (w*e**k) for k in range(M+1)]
print(f"box {shape} A={A} E={E:.3f} setup {time.time()-start:.0f}s moments", [float(np.sum(w*e**k)) for k in range(M+1)], flush=True)
for form in ("2:field", "2:pairs"):
    P = Probe(box.h, box.V, rho, 2, pairs if form == "2:pairs" else None)
    C = np.array([[x(*y) for x in values] for y in P.evolve(theta, dt, steps)])
    np.save(f"C_{'x'.join(map(str,shape))}_{A}_{form[2:]}.npy", C)
    # check of the moments at t = 0
    print(form, "moments at t=0", np.round(C[0].real, 4), flush=True)
    forms = {0: C[:, 0]}
    # C^(1) = C(0) - i int c_1
    forms[1] = C[0, 0] - 1j*integral(t, C[:, 1])
    # C^(2) = C(0) - i t c_1(0) - int int c_2
    forms[2] = C[0, 0] - 1j*t*C[0, 1] - integral(t, integral(t, C[:, 2]))
    forms[3] = C[0, 0] - 1j*t*C[0, 1] - t**2/2*C[0, 2] + 1j*integral(t, integral(t, integral(t, C[:, 3])))
    for m, c in forms.items():
        err = np.abs(c - ref[0])/w.sum()
        late = np.flatnonzero(err > 0.05)
        t05 = t[max(late[0]-1, 0)] if len(late) else np.nan
        out = [f"{form} m={m} t05={t05:.3f}"]
        for eps in (5, 10, 20):
            S = averaged_response(e, w, W, eps)
            error = np.abs(transform(t, c, eps) - S[:, None]).max(axis=0)/S.max()
            cut = np.abs(transform(t, ref[0], eps) - S[:, None]).max(axis=0)/S.max()
            fixed = " ".join(f"{100*error[round(T/dt)]:.1f}" for T in (0.2, 0.3, 0.5, 0.75, 1.0) if T <= tmax)
            out.append(f"| eps={eps}: best {100*error.min():.1f} at T={t[error.argmin()]:.2f} (cut {100*cut[error.argmin()]:.1f}); T=.2,.3,.5,.75,1: {fixed}")
            if m == 0:
                T, total = stopping_time(t, C[:, 0], error_estimate(t, C[:, 0], C[:, 1]), W, eps)
                out.append(f"rule T={T:.2f} err {100*error[round(T/dt)]:.1f}")
        print(*out, flush=True)
    # size of the errors of c_k themselves
    for k in range(M+1):
        d = np.abs(C[:, k]-ref[k])
        print(f"   |c_{k} err| at t=.02,.05,.1,.2,.4:", " ".join(f"{d[round(T/dt)]:.3g}" for T in (0.02, 0.05, 0.1, 0.2, 0.4)), "scale", f"{abs(ref[k][0]):.3g}")
