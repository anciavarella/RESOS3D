"""Check of two formulas of DD_SCATTERING_PLAN.md that are new in the project (2026-12-29).

    python reports/dd_inelastic/packet_check.py

packet  S(E) from the correlator of an incoming and an outgoing S-wave packet for two coupled channels on a radial lattice with a wall, with eta_c(E) = sqrt(rho_c(E)) G_c(q). The result is compared with the exact S matrix of the same
        radial lattice, which is obtained from the solution of the difference equation. The units are hbar = 1 and the mass 1.
rank    the factors (-1)^(n+1) for the rank R + 1 and (-1)^n (n - 1) for the rank R + 2 in z - exp(-C) (1 - P_R) exp(C) z for sets of n contractions.
"""
from math import factorial

import numpy as np
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import expm_multiply

a, N = 0.25, 480
r = a*np.arange(1, N + 1)
mu, Q = np.array([1.0, 0.75]), 0.4                      # the second channel is open at E = -Q
well = 1.0*(r < 2)
V = [[-0.8*well, 0.5*well], [0.5*well, -0.3*well - Q]]
T = [diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(N, N))/(2*m*a**2) for m in mu]
H = bmat([[T[0] + diags(V[0][0]), diags(V[0][1])], [diags(V[1][0]), T[1] + diags(V[1][1])]]).tocsr()


def momentum(E, c):
    return 2/a*np.arcsin(a*np.sqrt(mu[c]*(E + (Q if c else 0))/2))


def velocity(E, c):
    return np.sin(a*momentum(E, c))/(a*mu[c])


def exact(E):
    """The S matrix from the regular solutions u(n + 1) = 2 u(n) - u(n - 1) + 2 mu a^2 (V - E) u(n)."""
    old, u = np.zeros((2, 2)), np.eye(2)
    for n in range(40):
        W = np.array([[V[i][j][n] for j in range(2)] for i in range(2)]) - E*np.eye(2)
        old, u = u, 2*u - old + 2*a**2*mu[:, None]*(W @ u)
    x, k = a*np.array([40, 41]), np.array([momentum(E, c) for c in range(2)])       # old and u are at these two points
    A, B = np.zeros((2, 2), complex), np.zeros((2, 2), complex)
    for c in range(2):          # u = A exp(-i k r) - B exp(i k r)
        m = np.array([np.exp(-1j*k[c]*x), -np.exp(1j*k[c]*x)]).T
        A[c], B[c] = np.linalg.solve(m, np.array([old[c], u[c]]))
    v = np.sqrt([velocity(E, c) for c in range(2)])
    return (v[:, None]*B) @ np.linalg.inv(v[:, None]*A)


def eta(u, E, c):
    """sqrt(rho) G with G = 4 pi int r dr sin(q r)/q u(r) and rho = q^2/(2 pi^2 dE/dq)."""
    q = momentum(E, c)
    return np.sqrt(q**2/(2*np.pi**2*velocity(E, c)))*4*np.pi*a*np.sum(np.sin(q*r)/q*u)


E0, r0, width = 0.8, 22.0, 3.0
shape = np.exp(-(r - r0)**2/(2*width**2))
k = [momentum(E0, c) for c in range(2)]
incoming = np.concatenate([shape*np.exp(-1j*k[0]*r), np.zeros(N)])
final = [np.concatenate([shape*np.exp(1j*k[0]*r), np.zeros(N)]), np.concatenate([np.zeros(N), shape*np.exp(1j*k[1]*r)])]
t = np.linspace(0, 80, 1601)
psi = expm_multiply(-1j*H, incoming, start=0, stop=t[-1], num=len(t), endpoint=True)
# the correlator of the states u/(sqrt(4 pi) r) has the measure 4 pi r^2 dr, so that <f|i> = 4 pi a sum u_f^* u_i for the functions u/r
C = np.array([4*np.pi*a*psi @ f.conj() for f in final])
for E in (0.7, 0.8, 0.9):
    S = exact(E)
    out = [np.trapezoid(np.exp(1j*E*t)*C[c], t)/(2*np.pi*np.conj(eta(final[c][c*N:(c + 1)*N], E, c))*eta(incoming[:N], E, 0)) for c in range(2)]
    print(f"packet E={E}: S_11 {out[0]:.5f} exact {S[0, 0]:.5f}  S_21 {out[1]:.5f} exact {S[1, 0]:.5f}  unitarity {np.sum(np.abs(S[:, 0])**2):.6f} packet {np.sum(np.abs(out)**2):.6f}")

for drop in (1, 2):         # z has the rank R + drop, and C^n lowers the rank by n. x[n] is the coefficient of C^n z
    size = 7
    up = np.array([1/factorial(n) for n in range(size)])*(np.arange(size) < drop)            # (1 - P_R) exp(C) z
    x = np.convolve([(-1)**n/factorial(n) for n in range(size)], up)[:size]
    x = np.eye(size)[0] - x
    print(f"rank R + {drop}: factors for each set of n contractions", [round(x[n]*factorial(n)) for n in range(size)])
