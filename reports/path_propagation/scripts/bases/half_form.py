"""Test G: the correlator from <0|O(t/2) times its transpose with the cutoff delta on the amplitudes (bases lattice, free, natural of basis_sparsity.py).

C(2 k dt) = 4 sum y_k^2 / norm and C((2k + 1) dt) = 4 sum y_k y_(k+1) / norm, where y_k is the truncated state after k steps. The state is evolved only to T/2.
The metric is that of basis_sparsity.py (Fourier transform of the connected correlator at the threshold, eps = 4 MeV, T = 1 MeV^-1).
"""
import sys, time, json
from dataclasses import replace
import numpy as np
sys.path.insert(0, "/home/user/RESOS3D")
from rlm3d.basis import Params
from rlm3d.factorized import FourNucleons
from rlm3d.tuning import E_DEUTERON, scattering_couplings
from basis_sparsity import rot, unrot, free_basis, natural_basis, transform

def main(a, n_r, l_max, source, dt, T, eps, deltas, bases, e_filter=5.0):
    p = scattering_couplings(Params(a=a, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
    Q = FourNucleons(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t))
    x = Q.source(0.2, 4.0)
    if source == "low":
        e, u = Q.spectrum((0, 1))
        f = np.exp(-(e - e[0])/e_filter)
        for pair in ((0, 1), (2, 3)):
            z = np.moveaxis(x, pair, (0, 1)); sh = z.shape
            z = (u*f) @ (u.T @ z.reshape(len(e), -1))
            x = np.moveaxis(z.reshape(sh), (0, 1), pair)
        x = x/np.linalg.norm(x)
    yA = Q.antisymmetrize(x)
    scale = np.linalg.norm(yA)
    sink = 4*yA
    norm = np.sum(sink*x)
    n = round(T/dt)
    full = (0, 1, 2, 3)
    y = yA.astype(complex)
    exact, disc = [np.sum(sink*y)/norm], [2*np.sum(x*x)/norm]
    nz_ref = 0
    for k in range(n):
        y = Q.evolve(y, full, dt)
        exact.append(np.sum(sink*y)/norm)
        t = (k + 1)*dt
        disc.append(2*np.sum(x*Q.evolve(Q.evolve(x.astype(complex), (0, 1), t), (2, 3), t))/norm)
        nz_ref = max(nz_ref, np.count_nonzero(np.abs(y) > 1e-12*scale)//4)
    exact, disc = np.array(exact), np.array(disc)
    conn = exact - disc
    size, size_E = np.abs(conn).max(), abs(transform(conn, dt, eps))
    print(f"a={a} n_r={n_r} l_max={l_max} source={source} allowed={nz_ref} conn max={size:.4f} FT={size_E:.4e}", flush=True)
    Xfree = free_basis(Q)
    rows = []
    for basis in bases:
        for delta in deltas:
            start = time.perf_counter()
            y = yA.astype(complex)
            got, kept = [], []
            Xp = Xn = np.eye(Q.dim)
            prev = None
            for k in range(n//2 + 1):
                if basis == "free":
                    Xp = Xn = Xfree
                elif basis == "natural":
                    Xp, Xn = natural_basis(Q, y, (0, 2)), natural_basis(Q, y, (1, 3))
                z = rot(y, Xp, Xn) if basis != "lattice" else y
                z = np.where(np.abs(z) < delta*scale/2, 0, z)
                kept.append(np.count_nonzero(z)//4)
                y = unrot(z, Xp, Xn) if basis != "lattice" else z
                if prev is not None:
                    got.append(4*np.sum(prev*y)/norm)
                got.append(4*np.sum(y*y)/norm)
                prev = y
                if k < n//2:
                    y = Q.evolve(y, full, dt)
            err = np.array(got) - exact
            row = dict(a=a, n_r=n_r, l_max=l_max, source=source, basis=basis, delta=delta, allowed=int(nz_ref), kept_max=max(kept)/nz_ref, kept_mean=float(np.mean(kept))/nz_ref,
                       err_t=float(np.abs(err).max()/size), err_E=float(abs(transform(err, dt, eps))/size_E), seconds=round(time.perf_counter() - start, 1))
            rows.append(row)
            print(row, flush=True)
    return rows

if __name__ == "__main__":
    a, n_r, l_max, source = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    bases = sys.argv[5].split(",")
    deltas = [float(v) for v in sys.argv[6].split(",")]
    rows = main(a, n_r, l_max, source, 0.01, 1.0, 4.0, deltas, bases)
    json.dump(rows, open(f"half_a{a:g}_l{l_max}_Nr{n_r}_{source}_{'-'.join(bases)}.json", "w"))
