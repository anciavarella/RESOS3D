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
modes = next(iter(product_source(p, point_nucleons(A), False)))[::-1]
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



def vector(source):
    v = np.zeros(S.dim[A])
    for k, x in source.items():
        v[S.index[A][tuple(sorted(k))]] = x
    return v


shifted = [((x[0], x[1], (x[2] + 1) % 2), s) for x, s in point_nucleons(A)]
sinks = {"same": psi0.real, "P=0": vector(product_source(p, point_nucleons(A), True)), "shift": vector(product_source(p, shifted, False))}
print("overlap of the P=0 sink with the source", sinks["P=0"] @ psi0.real, flush=True)
t = dt*np.arange(n_steps + 1)
out = {}
for field in fields:
    t0 = time.time()
    y, psis = y0, [psi0]
    rhs = make_rhs(field)
    for i in range(n_steps):
        y = rk4(y, rhs, dt)
        psis.append(bras(S, y)[-1])
    psis = np.array(psis)
    out[field] = psis
    print(field, "time", round(time.time() - t0, 1), flush=True)
np.savez(f"e1c_a{a}_A{A}.npz", t=t, ref=ref, **{f.replace("@", "_"): v for f, v in out.items()})
for name, v in sinks.items():
    print("sink", name)
    print("t      |C|   " + "  ".join(f"{f:>10s}" for f in fields))
    c = ref @ v
    for i in range(0, n_steps + 1, max(1, n_steps//16)):
        print(f"{t[i]:.4f} {abs(c[i]):.4f} " + "  ".join(f"{abs(out[f][i] @ v - c[i]):10.2e}" for f in fields))
print("norm of the error of the state")
for i in range(0, n_steps + 1, max(1, n_steps//16)):
    print(f"{t[i]:.4f} " + "  ".join(f"{np.linalg.norm(out[f][i] - ref[i]):10.2e}" for f in fields))
