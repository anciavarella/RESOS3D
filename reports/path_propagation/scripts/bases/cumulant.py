"""Test C: cumulant (exterior-algebra logarithm) truncation of the N-pair state versus the rank-truncated product B(t)^N.

Psi_N(t) = U_N(t) [S_1(0)^N] exactly.  With exp_wedge(sum_k lambda^k T_k(t)) = sum_N lambda^N Psi_N(t)/N!:
  T_1 = Psi_1,  T_2 = (Psi_2 - T_1^2)/2,  T_3 = Psi_3/6 - T_1^3/6 - T_1 T_2
  order 2:  Psi_3 ~ T_1^3 + 6 T_1 T_2,            Psi_4 ~ T_1^4 + 12 T_1^2 T_2 + 12 T_2^2
  order 3:  Psi_4 ~ order 2 + 24 T_1 T_3
The correlator is the 'half' form of scripts/measure_pair_powers.py: C(t) = sum Psi(t/2)^2 / sum Psi(0)^2.
Nothing is written into the repository.
"""
import sys, time, json
from dataclasses import replace
from math import comb
import numpy as np
sys.path.insert(0, "/home/user/RESOS3D")
from rlm3d.basis import Params
from rlm3d.pair_powers import PairPowers
from rlm3d.tuning import E_DEUTERON, scattering_couplings

def fourier(x, dt, energy, eps):
    n = round(4/eps/dt)
    w = np.full(n + 1, dt); w[[0, -1]] /= 2
    return np.sum(w*np.exp((1j*energy - eps)*np.arange(n + 1)*dt)*x[:n + 1])

class Ext:
    def __init__(self, B):
        self.B, self.D = B, B.D
    def shape(self, deg):
        return (comb(self.D, deg[0]), comb(self.D, deg[1]))
    def wedge(self, x, dx, y, dy):
        B = self.B
        (ip, i_n), (jp, jn) = dx, dy
        x = x.reshape(self.shape(dx)); y = y.reshape(self.shape(dy))
        t = np.einsum('ab,cd->acbd', x, y).reshape(x.shape[0]*y.shape[0], x.shape[1]*y.shape[1])
        Sp, Sn = B.split(ip, ip + jp), B.split(i_n, i_n + jn)
        z = (Sn.T @ (Sp.T @ t).T).T
        return (-1)**(i_n*jp)*z, (ip + jp, i_n + jn)

def run(a, n_r, l_max, pairs, t_max, dt, eps_list, tag):
    p = scattering_couplings(Params(a=a, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
    B = PairPowers(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t), max(pairs))
    E = Ext(B)
    D = B.D
    S0 = B.B.reshape(D, D).astype(complex)
    # wedge powers of the source
    src = {1: S0}
    cur, deg = S0, (1, 1)
    for N in range(2, max(pairs) + 1):
        cur, deg = E.wedge(cur, deg, S0, (1, 1))
        src[N] = cur
    # compare with the repository convention
    for N in range(2, max(pairs) + 1):
        ref = B.source(N)
        r = np.vdot(ref.ravel(), src[N].ravel())/np.vdot(ref.ravel(), ref.ravel())
        print("source", N, "ratio wedge/B.source", r, "residual", np.linalg.norm(src[N] - r*ref)/np.linalg.norm(src[N]), flush=True)
    n = round(t_max/dt)
    times = np.arange(n + 1)*dt
    Nmax = max(pairs)
    y = {N: src[N].ravel().copy() for N in range(1, Nmax + 1)}
    C = {(N, k): [] for N in pairs for k in ("exact", "c1", "c2", "c3")}
    norms = {N: [] for N in range(1, Nmax + 1)}
    tnorm = {k: [] for k in (2, 3)}
    start = time.perf_counter()
    for k in range(n + 1):
        Psi = {N: y[N].reshape(E.shape((N, N))) for N in y}
        T1 = Psi[1]
        T1sq, d2 = E.wedge(T1, (1, 1), T1, (1, 1))
        T2 = (Psi[2] - T1sq)/2
        T1cu, d3 = E.wedge(T1sq, d2, T1, (1, 1))
        T1T2, _ = E.wedge(T1, (1, 1), T2, (2, 2))
        approx = {}
        if Nmax >= 3:
            approx[3, "c1"] = T1cu
            approx[3, "c2"] = T1cu + 6*T1T2
            T3 = Psi[3]/6 - T1cu/6 - T1T2
            tnorm[3].append(np.linalg.norm(T3)/np.linalg.norm(Psi[3]))
        tnorm[2].append(np.linalg.norm(T2)/np.linalg.norm(Psi[2]))
        if Nmax >= 4:
            T1q, _ = E.wedge(T1cu, d3, T1, (1, 1))
            T1sqT2, _ = E.wedge(T1sq, d2, T2, (2, 2))
            T2sq, _ = E.wedge(T2, (2, 2), T2, (2, 2))
            T1T3, _ = E.wedge(T1, (1, 1), T3, (3, 3))
            approx[4, "c1"] = T1q
            approx[4, "c2"] = T1q + 12*T1sqT2 + 12*T2sq
            approx[4, "c3"] = approx[4, "c2"] + 24*T1T3
        for N in pairs:
            x0 = src[N]
            den = np.sum(x0*x0)
            C[N, "exact"].append(np.sum(Psi[N]*Psi[N])/den)
            for key in ("c1", "c2", "c3"):
                if (N, key) in approx:
                    z = approx[N, key]
                    C[N, key].append(np.sum(z*z)/den)
        if k < n:
            for N in y:
                y[N] = B.evolve(y[N], (N, N), dt/2)
        if k % 10 == 0:
            print("step", k, round(time.perf_counter() - start, 1), "s", flush=True)
    out = {"times": times.tolist(), "tnorm2": tnorm[2], "tnorm3": tnorm[3]}
    rows = []
    for N in pairs:
        ex = np.array(C[N, "exact"])
        for key in ("c1", "c2", "c3"):
            if not C[N, key]:
                continue
            z = np.array(C[N, key])
            err = np.abs(z - ex)
            first = [float(times[err > e][0]) if (err > e).any() else None for e in (0.01, 0.1)]
            ratios = [float(abs(fourier(z - ex, dt, N*E_DEUTERON, e))/abs(fourier(ex, dt, N*E_DEUTERON, e))) for e in eps_list]
            row = dict(a=a, n_r=n_r, l_max=l_max, pairs=N, form=key, t_1=first[0], t_10=first[1], max_err=float(err.max()),
                       late_C=float(np.abs(ex[n//2:]).max()), **{f"eps{e:g}": r for e, r in zip(eps_list, ratios)})
            rows.append(row)
            print(row, flush=True)
        out[f"exact_{N}"] = [[c.real, c.imag] for c in ex]
        for key in ("c1", "c2", "c3"):
            if C[N, key]:
                out[f"{key}_{N}"] = [[c.real, c.imag] for c in C[N, key]]
    out["rows"] = rows
    json.dump(out, open(f"cumulant_{tag}.json", "w"))
    np.savez(f"cumulant_{tag}.npz", times=times, **{f"{k}_{N}": np.array(v) for (N, k), v in C.items() if v})

if __name__ == "__main__":
    a, n_r, l_max = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    pairs = [int(x) for x in sys.argv[4].split(",")]
    t_max, dt = float(sys.argv[5]), float(sys.argv[6])
    run(a, n_r, l_max, pairs, t_max, dt, [8.0, 4.0, 2.0, 1.0], f"a{a:g}_l{l_max}_Nr{n_r}")
