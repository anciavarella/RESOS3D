"""Test H: cutoff delta in an angular DVR for l_max = 1 (four tetrahedral directions at every radius), with the setup and the metric of basis_sparsity.py.

The four functions f_q = sqrt(pi) sum_lm conj(Y_lm(Omega_q)) |l m> are orthonormal, since the tetrahedron integrates polynomials of degree 2 exactly. The Hamiltonian is the
one of the |l m> basis, only the basis of the cutoff is changed. Also printed: the number of nonzero amplitudes of the exact state in this basis.
"""
import sys, time, json
from dataclasses import replace
import numpy as np
from scipy.special import sph_harm_y
sys.path.insert(0, "/home/user/RESOS3D")
from rlm3d.basis import Params
from rlm3d.angular import orbitals
from rlm3d.factorized import FourNucleons
from rlm3d.tuning import scattering_couplings
from basis_sparsity import rot, unrot, transform

a, n_r, source = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
deltas = [float(v) for v in sys.argv[4].split(",")]
l_max, dt, T, eps = 1, 0.01, 1.0, 4.0
p = scattering_couplings(Params(a=a, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
Q = FourNucleons(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t))
x = Q.source(0.2, 4.0)
if source == "low":
    e, u = Q.spectrum((0, 1))
    f = np.exp(-(e - e[0])/5.0)
    for pair in ((0, 1), (2, 3)):
        z = np.moveaxis(x, pair, (0, 1)); sh = z.shape
        z = (u*f) @ (u.T @ z.reshape(len(e), -1))
        x = np.moveaxis(z.reshape(sh), (0, 1), pair)
    x = x/np.linalg.norm(x)
v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])/np.sqrt(3)
theta, phi = np.arccos(v[:, 2]), np.arctan2(v[:, 1], v[:, 0])
o = orbitals(l_max)
M = np.sqrt(np.pi)*np.array([[np.conj(sph_harm_y(l, m, th, ph)) for th, ph in zip(theta, phi)] for l, m in o])     # index (lm, q)
print("unitarity", np.abs(M.conj().T @ M - np.eye(4)).max())
X = np.kron(np.eye(n_r), M)
yA = Q.antisymmetrize(x); scale = np.linalg.norm(yA); sink = 4*yA; norm = np.sum(sink*x)
n = round(T/dt); full = (0, 1, 2, 3)
y = yA.astype(complex)
exact, disc, nz_ref, nz_dvr = [np.sum(sink*y)/norm], [2*np.sum(x*x)/norm], 0, 0
for k in range(n):
    y = Q.evolve(y, full, dt)
    exact.append(np.sum(sink*y)/norm)
    t = (k + 1)*dt
    disc.append(2*np.sum(x*Q.evolve(Q.evolve(x.astype(complex), (0, 1), t), (2, 3), t))/norm)
    nz_ref = max(nz_ref, np.count_nonzero(np.abs(y) > 1e-12*scale)//4)
    nz_dvr = max(nz_dvr, np.count_nonzero(np.abs(rot(y, X, X)) > 1e-12*scale)//4)
exact, disc = np.array(exact), np.array(disc)
conn = exact - disc
size, size_E = np.abs(conn).max(), abs(transform(conn, dt, eps))
print(f"a={a} n_r={n_r} source={source} allowed(lattice lm)={nz_ref} nonzero in DVR={nz_dvr} all antisymmetric={(Q.dim*(Q.dim - 1)//2)**2}", flush=True)
for delta in deltas:
    y = yA.astype(complex); got, kept = [np.sum(sink*y)/norm], []
    for k in range(n + 1):
        z = rot(y, X, X)
        z = np.where(np.abs(z) < delta*scale/2, 0, z)
        kept.append(np.count_nonzero(z)//4)
        y = unrot(z, X, X)
        if k: got.append(np.sum(sink*y)/norm)
        if k < n: y = Q.evolve(y, full, dt)
    err = np.array(got) - exact
    print(dict(basis="dvr", delta=delta, kept_max=max(kept)/nz_ref, kept_mean=float(np.mean(kept))/nz_ref, err_t=float(np.abs(err).max()/size), err_E=float(abs(transform(err, dt, eps))/size_E)), flush=True)
