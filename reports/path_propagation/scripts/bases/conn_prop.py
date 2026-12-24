"""Test E: direct propagation of the connected amplitude T(t) = Psi(t) - A[U_12 U_34 x] with a source term, and the cutoff applied to T only.

    T(t + dt) = cut[ U(dt) T(t) + s ],   s = U(dt) Psi_disc(t) - Psi_disc(t + dt)

Psi_disc is the antisymmetrized product of two separately evolved pairs (exact two-nucleon evolutions). In a real implementation s = -i dt V_inter Psi_disc + O(dt^2) is
nonzero only where nucleons of different pairs are at the same radius; here it is computed with the exact evolution of all amplitudes (a test of the accuracy, not of the cost).
The metric and the normalization of delta are those of basis_sparsity.py, so that the rows are comparable with the cutoff on the full amplitude.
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
    y, xd = yA.astype(complex), x.astype(complex)
    exact, disc, Tex, srcs = [np.sum(sink*y)/norm], [2*np.sum(x*x)/norm], [0j], []
    nz_ref = nzT = 0
    normT = [0.0]
    for k in range(n):
        Pd = Q.antisymmetrize(xd)
        xd = Q.evolve(Q.evolve(xd, (0, 1), dt), (2, 3), dt)
        Pd1 = Q.antisymmetrize(xd)
        srcs.append(Q.evolve(Pd, full, dt) - Pd1)
        y = Q.evolve(y, full, dt)
        exact.append(np.sum(sink*y)/norm)
        disc.append(2*np.sum(x*xd)/norm)
        Tk = y - Pd1
        Tex.append(np.sum(sink*Tk)/norm)
        normT.append(np.linalg.norm(Tk)/scale)
        nz_ref = max(nz_ref, np.count_nonzero(np.abs(y) > 1e-12*scale)//4)
        nzT = max(nzT, np.count_nonzero(np.abs(Tk) > 1e-12*scale)//4)
    exact, disc, Tex = np.array(exact), np.array(disc), np.array(Tex)
    conn = exact - disc
    size, size_E = np.abs(conn).max(), abs(transform(conn, dt, eps))
    print(f"a={a} n_r={n_r} l_max={l_max} source={source} allowed={nz_ref} nonzero(T)={nzT} conn max={size:.4f} FT={size_E:.4e} max norm(T)/norm(Psi)={max(normT):.3f} "
          f"|FT(full)|/|FT(conn)|={abs(transform(exact, dt, eps))/size_E:.2f} |FT(<sink|T>)|/|FT(conn)|={abs(transform(Tex, dt, eps))/size_E:.2f}", flush=True)
    Xfree = free_basis(Q)
    rows = []
    for basis in bases:
        for delta in deltas:
            start = time.perf_counter()
            Tt = np.zeros_like(y)
            got, kept, removed = [0j], [0], 0.0
            for k in range(n):
                Tt = Q.evolve(Tt, full, dt) + srcs[k]
                if basis == "free":
                    Xp = Xn = Xfree
                elif basis == "natural":
                    Xp, Xn = natural_basis(Q, Tt, (0, 2)), natural_basis(Q, Tt, (1, 3))
                z = rot(Tt, Xp, Xn) if basis != "lattice" else Tt
                small = np.abs(z) < delta*scale/2
                removed += np.sum(np.abs(z[small])**2)/scale**2
                z = np.where(small, 0, z)
                kept.append(np.count_nonzero(z)//4)
                Tt = unrot(z, Xp, Xn) if basis != "lattice" else z
                got.append(np.sum(sink*Tt)/norm)
            err = np.array(got) - Tex
            row = dict(a=a, n_r=n_r, l_max=l_max, source=source, basis=basis, delta=delta, allowed=int(nz_ref), kept_max=max(kept)/nz_ref, kept_mean=float(np.mean(kept))/nz_ref,
                       weight=float(removed), err_t=float(np.abs(err).max()/size), err_E=float(abs(transform(err, dt, eps))/size_E), seconds=round(time.perf_counter() - start, 1))
            rows.append(row)
            print(row, flush=True)
    return rows

if __name__ == "__main__":
    a, n_r, l_max, source = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    bases = sys.argv[5].split(",")
    deltas = [float(v) for v in sys.argv[6].split(",")]
    rows = main(a, n_r, l_max, source, 0.01, 1.0, 4.0, deltas, bases)
    json.dump(rows, open(f"conn_a{a:g}_l{l_max}_Nr{n_r}_{source}_{'-'.join(bases)}.json", "w"))
