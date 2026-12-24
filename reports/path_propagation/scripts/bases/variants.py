"""Test F: two further cutoffs on the amplitudes of <0| c c c c (t), with the setup and the metric of basis_sparsity.py.

shell   lattice basis; all amplitudes of one shell configuration (n_1 l_1, n_2 l_2, n_3 l_3, n_4 l_4), i.e. all values of m, are removed together if their
        rms magnitude is below delta. This cutoff commutes with rotations.
ecut    eigenbasis of H_1; a fixed set of strings is kept, those with the sum of the four single-particle energies below E_cut (the argument in place of delta).
        This is the evolution with the projected Hamiltonian P H P up to O(dt), and it is unitary inside of the kept set.
"""
import sys, time, json
from dataclasses import replace
import numpy as np
sys.path.insert(0, "/home/user/RESOS3D")
from rlm3d.basis import Params
from rlm3d.angular import orbitals
from rlm3d.factorized import FourNucleons
from rlm3d.tuning import E_DEUTERON, scattering_couplings
from basis_sparsity import rot, unrot, radial_blocks, transform

def main(a, n_r, l_max, source, dt, T, eps, kind, values, e_filter=5.0):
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
    D = Q.dim
    o = orbitals(p.l_max); d = len(o)
    shell = np.array([(j//d)*(p.l_max + 1) + o[j % d][0] for j in range(D)])
    S = shell.max() + 1
    combo = (shell[:, None, None, None]*S**3 + shell[None, :, None, None]*S**2 + shell[None, None, :, None]*S + shell[None, None, None, :]).ravel()
    # free basis and energies
    X = np.zeros((D, D)); en = np.zeros(D)
    for l, idx in radial_blocks(p).items():
        e, u = np.linalg.eigh(Q.h[np.ix_(idx[0], idx[0])])
        for i in idx:
            X[np.ix_(i, i)] = u; en[i] = e
    Etot = en[:, None, None, None] + en[None, :, None, None] + en[None, None, :, None] + en[None, None, None, :]
    print("single-particle energies", np.unique(en.round(2)), flush=True)
    rows = []
    for v in values:
        start = time.perf_counter()
        y = yA.astype(complex)
        got, kept, blocks = [np.sum(sink*y)/norm], [], []
        for k in range(n + 1):
            if kind == "shell":
                a2 = np.abs(y.ravel())**2
                w = np.bincount(combo, a2, S**4); c = np.bincount(combo, a2 > (1e-12*scale)**2, S**4)
                rms = np.sqrt(w/np.maximum(c, 1))
                small = (rms < v*scale/2)[combo].reshape(y.shape)
                y = np.where(small, 0, y)
                kept.append(np.count_nonzero(np.abs(y) > 1e-12*scale)//4)
                blocks.append(np.count_nonzero((rms >= v*scale/2) & (c > 0)))
            else:
                z = rot(y, X, X)
                z = np.where(Etot > v, 0, z)
                kept.append(np.count_nonzero(np.abs(z) > 1e-12*scale)//4)
                y = unrot(z, X, X)
            if k:
                got.append(np.sum(sink*y)/norm)
            if k < n:
                y = Q.evolve(y, full, dt)
        err = np.array(got) - exact
        row = dict(a=a, n_r=n_r, l_max=l_max, source=source, kind=kind, value=v, allowed=int(nz_ref), kept_max=max(kept)/nz_ref, kept_mean=float(np.mean(kept))/nz_ref,
                   blocks_max=int(max(blocks)) if blocks else None, err_t=float(np.abs(err).max()/size), err_E=float(abs(transform(err, dt, eps))/size_E),
                   C0=float(abs(got[0])), seconds=round(time.perf_counter() - start, 1))
        rows.append(row)
        print(row, flush=True)
    return rows

if __name__ == "__main__":
    a, n_r, l_max, source, kind = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    values = [float(v) for v in sys.argv[6].split(",")]
    rows = main(a, n_r, l_max, source, 0.01, 1.0, 4.0, kind, values)
    json.dump(rows, open(f"variants_a{a:g}_l{l_max}_Nr{n_r}_{source}_{kind}.json", "w"))
