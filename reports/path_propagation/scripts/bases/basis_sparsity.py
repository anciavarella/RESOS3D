"""Test B: coefficient cutoff on the amplitudes of <0| c c c c (t) (two deuterons, S = 2, omega = 0) in different single-particle bases.

The state is evolved exactly (Chebyshev, continuous time) over dt in the lattice basis |n l m>; after every dt it is rotated into the basis X, the unique
antisymmetric amplitudes below delta (relative to the norm of the source) are removed, and it is rotated back (cut = "step" of scripts/measure_dd.py).
Bases:  lattice   X = 1
        free      eigenvectors of the one-body H_1 (radial eigenmodes for each l); the magnitudes are those of the interaction picture
        natural   natural orbitals of the current (truncated) state, radial rotation for each l, recomputed at every step
Sources: point    FourNucleons.source (two pairs at a point each), as in the repository
         low      the same source filtered with exp(-(H_pair - E_0)/E_f) on each pair, which removes the high energies of the relative motion of each pair
Metric: error of the Fourier transform of the connected correlator at the threshold 2 E_d with eps and T, divided by its exact magnitude, and the largest/mean
fraction of nonzero unique amplitudes relative to the number of nonzero amplitudes of the lattice basis without cutoff.
"""
import sys, time, json
from dataclasses import replace
import numpy as np
sys.path.insert(0, "/home/user/RESOS3D")
from rlm3d.basis import Params
from rlm3d.angular import orbitals
from rlm3d.factorized import FourNucleons
from rlm3d.tuning import E_DEUTERON, scattering_couplings

def rot(y, Xp, Xn):
    """Amplitudes in the new basis: y'[a',b',c',d'] = sum conj(X)[a,a'] ... y[a,b,c,d] (protons on axes 0, 2 and neutrons on 1, 3)."""
    for ax, X in ((0, Xp), (1, Xn), (2, Xp), (3, Xn)):
        y = np.moveaxis(np.tensordot(X.conj().T, y, (1, ax)), 0, ax)
    return y

def unrot(y, Xp, Xn):
    for ax, X in ((0, Xp), (1, Xn), (2, Xp), (3, Xn)):
        y = np.moveaxis(np.tensordot(X, y, (1, ax)), 0, ax)
    return y

def radial_blocks(p):
    o = orbitals(p.l_max)
    d = len(o)
    return {l: [np.arange(p.n_r)*d + k for k, (ll, m) in enumerate(o) if ll == l] for l in range(p.l_max + 1)}

def free_basis(Q):
    p = Q.p
    X = np.zeros((Q.dim, Q.dim))
    for l, idx in radial_blocks(p).items():
        e, u = np.linalg.eigh(Q.h[np.ix_(idx[0], idx[0])])
        for i in idx:
            X[np.ix_(i, i)] = u
    return X

def natural_basis(Q, y, axes):
    """Radial natural orbitals for each l from the one-body density matrix of one species, averaged over m."""
    p = Q.p
    rho = 0
    for ax in axes:
        z = np.moveaxis(y, ax, 0).reshape(Q.dim, -1)
        rho = rho + z @ z.conj().T
    X = np.zeros((Q.dim, Q.dim), complex)
    for l, idx in radial_blocks(p).items():
        block = sum(rho[np.ix_(i, i)] for i in idx)/len(idx)
        w, u = np.linalg.eigh((block + block.conj().T)/2)
        u = u[:, ::-1]
        for i in idx:
            X[np.ix_(i, i)] = u
    return X

def transform(x, dt, eps):
    t = np.arange(len(x))*dt
    w = np.full(len(x), dt); w[[0, -1]] /= 2
    return np.exp((1j*2*E_DEUTERON - eps)*t) @ (w*x)

def main(a, n_r, l_max, source, dt, T, eps, deltas, bases, e_filter=5.0):
    p = scattering_couplings(Params(a=a, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
    Q = FourNucleons(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t))
    x = Q.source(0.2, 4.0)
    if source == "low":
        e, u = Q.spectrum((0, 1))
        f = np.exp(-(e - e[0])/e_filter)
        for pair in ((0, 1), (2, 3)):
            z = np.moveaxis(x, pair, (0, 1))
            sh = z.shape
            z = (u*f) @ (u.T @ z.reshape(len(e), -1))
            x = np.moveaxis(z.reshape(sh), (0, 1), pair)
        x = x/np.linalg.norm(x)
        print("lowest pair energies", e[:4].round(3), flush=True)
    yA = Q.antisymmetrize(x)
    scale = np.linalg.norm(yA)          # unique amplitudes are 2 y / scale
    sink = 4*yA
    norm = np.sum(sink*x)
    n = round(T/dt)
    full, pairs = (0, 1, 2, 3), ((0, 1), (2, 3))
    # exact
    y = yA.astype(complex)
    exact, disc = [np.sum(sink*y)/norm], [2*np.sum(x*x)/norm]
    nz_ref = 0
    states = [y]
    for k in range(n):
        y = Q.evolve(y, full, dt)
        exact.append(np.sum(sink*y)/norm)
        t = (k + 1)*dt
        disc.append(2*np.sum(x*Q.evolve(Q.evolve(x.astype(complex), (0, 1), t), (2, 3), t))/norm)
        nz_ref = max(nz_ref, np.count_nonzero(np.abs(y) > 1e-12*scale)//4)
    exact, disc = np.array(exact), np.array(disc)
    conn = exact - disc
    size, size_E = np.abs(conn).max(), abs(transform(conn, dt, eps))
    print(f"a={a} n_r={n_r} l_max={l_max} source={source} dim^4={Q.dim**4} allowed(lattice nonzero)={nz_ref} conn max={size:.4f} FT={size_E:.4e} C(T)={abs(exact[-1]):.3f}", flush=True)
    Xfree = free_basis(Q)
    rows = []
    for basis in bases:
        for delta in deltas:
            start = time.perf_counter()
            y = yA.astype(complex)
            got, kept = [np.sum(sink*y)/norm], []
            Xp = Xn = np.eye(Q.dim)
            removed = 0.0
            for k in range(n + 1):
                if basis == "free":
                    Xp = Xn = Xfree
                elif basis == "natural":
                    Xp, Xn = natural_basis(Q, y, (0, 2)), natural_basis(Q, y, (1, 3))
                z = rot(y, Xp, Xn) if basis != "lattice" else y
                small = np.abs(z) < delta*scale/2
                removed += np.sum(np.abs(z[small])**2)/scale**2
                z = np.where(small, 0, z)
                kept.append(np.count_nonzero(z)//4)
                y = unrot(z, Xp, Xn) if basis != "lattice" else z
                if k:
                    got.append(np.sum(sink*y)/norm)
                if k < n:
                    y = Q.evolve(y, full, dt)
            err = np.array(got) - exact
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
    json.dump(rows, open(f"sparsity_a{a:g}_l{l_max}_Nr{n_r}_{source}_{'-'.join(bases)}.json", "w"))
