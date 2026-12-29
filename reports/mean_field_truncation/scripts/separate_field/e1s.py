"""E1/E2: error versus time of the separate operators at rank 2 for A = 3 (and 4), L = 2, with different fields.

fields: vacuum, state, separate, state+lam (cumulant of the exact bra of the preceding nucleons), sep+lam (gamma_1 from the orbitals, cumulant of the exact bra)
"""
import sys
import time

import numpy as np
from scipy.sparse.linalg import expm_multiply

from common import *

a, A, fv, fk, T, dt = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
fields = sys.argv[7].split(",")
p = params(a, 2, fv, fk)
V = (p.c_s + p.c_t)/p.a**3
print(f"a={a} A={A} hopping={p.hopping:.3f} V3S1={V:.2f} V1S0={(p.c_s - 3*p.c_t)/p.a**3:.2f}", flush=True)
modes = next(iter(product_source(p, [((0, 0, 0), 0), ((0, 0, 1), 1), ((0, 1, 0), 1), ((1, 0, 0), 2)][:A], False)))[::-1]
t0 = time.time()
S = Sectors(hamiltonian_terms(p), p.n_modes, A)
D = Double(S)
print("sectors", time.time() - t0, flush=True)
n_steps = round(T/dt)
y0 = [cluster(S, (m,), min(2, j + 1)) for j, m in enumerate(modes)]
psi0 = bras(S, y0)[-1]
ref = expm_multiply(-1j*S.h[A], psi0, start=0, stop=T, num=n_steps + 1)
cref = ref @ psi0


def make_rhs(field):
    def rhs(y):
        psi = bras(S, y)
        out = []
        for j, x in enumerate(y):
            top = min(3, j + 1)
            rank = min(2, j + 1)
            d = full_derivative(S, x, top)
            if top > rank:
                rho_state = S.density(psi[j], j)
                rho_sep = sum(S.density(np.asarray(y[i][1]).ravel(), 1) for i in range(j))
                if field == "vacuum":
                    d = closure(S, D, d, rank, None)
                elif field == "state":
                    d = closure(S, D, d, rank, rho_state)
                elif field == "separate":
                    d = closure(S, D, d, rank, rho_sep)
                elif field.startswith("separate@"):
                    d[3] = float(field.split("@")[1])*d[3]
                    d = closure(S, D, d, rank, rho_sep)
                elif field == "source":
                    r = np.zeros_like(rho_sep)
                    for m in modes[:j]:
                        r[m, m] = 1
                    d = closure(S, D, d, rank, r)
                elif field == "transition":
                    Phi = np.array([np.asarray(y[i][1]).ravel() for i in range(j)]).T          # columns phi_i
                    E = np.zeros_like(Phi)
                    for i, m in enumerate(modes[:j]):
                        E[m, i] = 1
                    d = closure(S, D, d, rank, Phi @ np.linalg.solve(E.T @ Phi, E.T))
                elif field == "state+lam":
                    d = closure(S, D, d, rank, rho_state, gamma2(S, psi[j], j) - gamma2_det(rho_state))
                elif field == "sep+lam":
                    d = closure(S, D, d, rank, rho_sep, gamma2(S, psi[j], j) - gamma2_det(rho_sep))
            out.append(d)
        return out
    return rhs


res = {}
for field in fields:
    t0 = time.time()
    y, err, nerr = y0, [0.0], [0.0]
    rhs = make_rhs(field)
    for i in range(n_steps):
        y = rk4(y, rhs, dt)
        psi = bras(S, y)[-1]
        err.append(abs(psi @ psi0 - cref[i + 1]))
        nerr.append(np.linalg.norm(psi - ref[i + 1]))
    res[field] = (np.array(err), np.array(nerr))
    print(field, "time", round(time.time() - t0, 1), flush=True)
t = dt*np.arange(n_steps + 1)
np.savez(f"e1s_a{a}_A{A}_fv{fv}_fk{fk}_{len(fields)}.npz", t=t, cref=cref, **{f.replace("@", "_"): res[f][0] for f in fields})
print("t      |C|   " + "  ".join(f"{f:>10s}" for f in fields) + "   (norm errors)")
for i in range(0, n_steps + 1, max(1, n_steps//16)):
    print(f"{t[i]:.4f} {abs(cref[i]):.3f} " + "  ".join(f"{res[f][0][i]:10.2e}" for f in fields) + " | " + "  ".join(f"{res[f][1][i]:10.2e}" for f in fields))
for f in fields:
    e = res[f][0]
    bad = np.flatnonzero(e > 0.01)
    t01 = t[bad[0]] if len(bad) else np.inf
    # local power between t/2 and t at two points
    i1, i2 = n_steps//8, n_steps//4
    print(f"{f}: t(0.01)={t01:.4f}  power early={np.log(e[i2]/e[i1])/np.log(2):.2f}  V*t01={abs(V)*t01:.2f}")
