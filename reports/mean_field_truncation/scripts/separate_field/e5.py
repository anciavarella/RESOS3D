"""E5: one operator c(t) of rank 2 on a static eigenstate of n nucleons (target), G(t) = <Psi| c_m(t) c_m^dag |Psi>, L = 2.

usage: e5.py a n_target T dt fields     fields: vacuum, rho, rho+lam, rho@k (field scaled by k), rho+lam@k
"""
import sys
import time

import numpy as np
from scipy.sparse.linalg import expm_multiply

from common import *
from rlm3d.cubic import N_DOWN, N_UP, P_UP, P_DOWN

a, n, T, dt = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
fields = sys.argv[5].split(",")
p = params(a, 2)
S = Sectors(hamiltonian_terms(p), p.n_modes, n + 1)
D = Double(S)
kinds = [P_UP, N_UP, N_DOWN][:n]
new = N_DOWN if n == 2 else P_DOWN
# ground state of the target in the sector of the components kinds
sector = [i for i, s in enumerate(S.sets[n]) if sorted(m % 4 for m in s) == sorted(kinds)]
h = S.h[n][np.ix_(sector, sector)].toarray()
E, U = np.linalg.eigh(h)
psi = np.zeros(S.dim[n], complex)
psi[sector] = U[:, 0]
print(f"a={a} target n={n} E0={E[0]:.3f} E1={E[1]:.3f} hopping={p.hopping:.3f} V={(p.c_s + p.c_t)/p.a**3:.2f}", flush=True)
rho = S.density(psi, n)
lam = gamma2(S, psi, n) - gamma2_det(rho)
print("trace rho", np.trace(rho).real, "max |lam|", np.abs(lam).max(), "rho[0,0..]", np.round(rho[kinds[0], kinds[0]].real, 4))
mode = p.mode((0, 0, 0), new)
x0 = cluster(S, (mode,), 2)
v0 = S.multiply(1, psi, n, x0)
n_steps = round(T/dt)
ref = np.exp(1j*E[0]*dt*np.arange(n_steps + 1))[:, None]*expm_multiply(-1j*S.h[n + 1], v0, start=0, stop=T, num=n_steps + 1)
cref = ref @ v0.conj()


def make_rhs(field):
    name, _, k = field.partition("@")
    k = float(k) if k else 1.0

    def rhs(y):
        d = full_derivative(S, y[0], 3)
        d[3] = k*d[3]
        if name == "vacuum":
            d = closure(S, D, d, 2, None)
        elif name == "rho":
            d = closure(S, D, d, 2, rho)
        elif name == "rho+lam":
            d = closure(S, D, d, 2, rho, lam)
        elif name == "exact":
            return [d]
        return [d]
    return rhs


res = {}
for field in fields:
    t0 = time.time()
    y = [dict(x0)] if field != "exact" else [cluster(S, (mode,), 3)]
    err = [0.0]
    rhs = make_rhs(field)
    for i in range(n_steps):
        y = rk4(y, rhs, dt)
        v = S.multiply(1, psi, n, y[0])
        err.append(abs(v @ v0.conj() - cref[i + 1]))
    res[field] = np.array(err)
    print(field, "time", round(time.time() - t0, 1), flush=True)
t = dt*np.arange(n_steps + 1)
np.savez(f"e5_a{a}_n{n}.npz", t=t, cref=cref, **res)
print("t      |C|   " + "  ".join(f"{f:>10s}" for f in fields))
for i in range(0, n_steps + 1, max(1, n_steps//20)):
    print(f"{t[i]:.4f} {abs(cref[i]):.3f} " + "  ".join(f"{res[f][i]:10.2e}" for f in fields))
for f in fields:
    bad = np.flatnonzero(res[f] > 0.01)
    print(f"{f}: t(0.01)={t[bad[0]] if len(bad) else np.inf:.4f}")
