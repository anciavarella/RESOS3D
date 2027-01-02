"""Largest weight of one determinant in the exact state during a collision of two deuterons with S = 2 in the periodic box with 4^3 sites.

Run from the root of the repository: python reports/tdhf_tdcc/determinant_weight.py A W Q DT T
A is the spacing and W the width of the packets in fm, Q the momentum of every nucleon along z in fm^-1, DT the step, and T the last time in MeV^-1. The centers of the packets have the distance 2 A. The weight is found by an alternating maximization from several starting points, so that it is a lower bound.
The packets contain only the bound states of the box for every total momentum. isolated is the product of the largest weights of a product state for the two deuterons without the other one. bound is the part of the wavefunction at momentum zero, multiplied by exp(i Q z) for each nucleon, that is in the bound states.
"""
import sys

import numpy as np
from scipy.optimize import brentq

sys.path[:0] = [".", "reports/tdhf_tdcc"]
from mean_field_check import box, exact_pair  # noqa: E402
from rlm3d.basis import HBARC, M_N  # noqa: E402
from rlm3d.dd_channels import scattering_params  # noqa: E402
from rlm3d.sources import CHANNELS  # noqa: E402

a, W, q, dt, T = map(float, sys.argv[1:6])
L = 4
shape, N, p = (L,)*3, L**3, scattering_params(a, L, 2)
t, g = p.hopping, CHANNELS["3S1"].coupling(p)/a**3
x, d = box(shape)
relative = exact_pair(shape, t, g)[1].ravel()[np.ravel_multi_index((d % np.array(shape)).transpose(2, 0, 1), shape)]


def bound_part(M):
    """Projection of the coefficients M[proton, neutron] onto the bound states with all total momenta."""
    k = 2*np.pi*x/np.array(shape)
    F = np.exp(-1j*k @ x.T)/np.sqrt(N)
    e = 2*t*(1 - np.cos(k)).sum(axis=1)
    K, out = F @ M @ F.T, np.zeros((N, N), complex)
    for P in range(N):
        other = np.ravel_multi_index(((x[P] - x) % np.array(shape)).T, shape)
        pair = e + e[other]
        low = pair.min()
        E = low - brentq(lambda b: g*np.mean(1/(low - b - pair)) - 1, 1e-9, 2*abs(g))
        h = 1/(pair - E)
        h /= np.linalg.norm(h)
        out[np.arange(N), other] = h*(h @ K[np.arange(N), other])
    return F.conj().T @ out @ F.conj()


def packet(z0, k):
    """Coefficients [proton, neutron] of a deuteron near z0. Each nucleon has the factor exp(-r^2/(4 W^2) + i k z)."""
    y = ((x - np.array([0, 0, z0]) + L//2) % L - L//2)*a
    f = np.exp(-(y**2).sum(axis=1)/(4*W*W) + 1j*k*y[:, 2])
    M = relative*np.outer(f, f)
    M = M/np.linalg.norm(M)
    D = bound_part(M)
    print(f"bound {np.linalg.norm(D)**2:.3f}")
    return D/np.linalg.norm(D)


def hopping(dt):
    """exp(-i h dt) for one nucleon."""
    h = np.zeros((N, N))
    for i, s in enumerate(shape):
        for r in (1, -1):
            e = np.zeros(3, int)
            e[i] = r
            np.add.at(h, (np.arange(N), np.ravel_multi_index(((x + e) % np.array(shape)).T, shape)), -t)
    w, v = np.linalg.eigh(h + 6*t*np.eye(N))
    return ((v*np.exp(-1j*w*dt)) @ v.T).astype(np.complex64)


def move(U, psi):
    for _ in range(4):
        psi = np.tensordot(psi, U, axes=(0, 1))
    return psi


def pair(M):
    """The normalized antisymmetric product of two orbitals with the largest overlap with M, and the overlap."""
    u = np.linalg.svd(M)[0][:, 0]
    v = u.conj() @ M
    s = np.linalg.norm(v)
    return (np.outer(u, v) - np.outer(v, u))/(np.sqrt(2)*s), np.sqrt(2)*s


def weight(psi, n):
    old = 0
    for _ in range(60):
        p = pair(np.tensordot(psi, n.conj(), axes=([2, 3], [0, 1])))[0]
        n, s = pair(np.tensordot(p.conj(), psi, axes=([0, 1], [0, 1])))
        if abs(s - old) < 1e-5:
            break
        old = s
    return s**2, n


A, B = packet(1, q), packet(3, -q)
psi = np.einsum("ac,bd->abcd", A, B) + np.einsum("ac,bd->abcd", B, A)
psi = psi - psi.transpose(1, 0, 2, 3)
psi = psi - psi.transpose(0, 1, 3, 2)
psi = (psi/np.linalg.norm(psi)).astype(np.complex64)
same = np.eye(N)
pairs = same[:, None, :, None] + same[:, None, None, :] + same[None, :, :, None] + same[None, :, None, :]
one = np.exp(-1j*g*dt*same)
V, full, half = np.exp(-1j*g*dt*pairs).astype(np.complex64), hopping(dt), hopping(dt/2)
rng, best, block = np.random.default_rng(1), None, round(0.1/dt)
print(f"g = {g:.3f} MeV, kinetic energy of the motion 4 q^2/(2 m) = {4*(HBARC*q)**2/(2*M_N):.2f} MeV")
for n in range(round(T/0.1) + 1):
    if n:
        psi = move(half, psi)
        for i in range(block):
            psi = move(full if i < block - 1 else half, psi*V)
        for i in range(block):
            A, B = (half @ ((half @ M @ half.T)*one) @ half.T for M in (A, B))
    starts = [m - m.T for m in rng.normal(size=(4, N, N)) + 1j*rng.normal(size=(4, N, N))] + ([best] if best is not None else [])
    w, best = max((weight(psi, s) for s in starts), key=lambda y: y[0])
    r = np.abs(psi)**2
    density = 2*r.sum(axis=(1, 2, 3)).reshape(shape).sum(axis=(0, 1))
    print(f"a={a} W={W} q={q} dt={dt} t={n*0.1:.1f} weight={w:.3f} isolated={np.prod([np.linalg.svd(M, compute_uv=False)[0]**2 for M in (A, B)]):.3f} pairs at one site={np.sum(r*pairs):.3f} norm={r.sum():.5f} protons along z={[round(float(v), 2) for v in density]}", flush=True)
