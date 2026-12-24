"""Reviewer's test of the extension of a correlator in time (literature item 2.6).

The exact correlator x(t) is known up to T. Only t <= t_max is given to the method, which extends it to T = 4/eps. The Fourier transform
int_0^(4/eps) exp(i (E + i eps) t) x(t) of the extension is compared with that of the exact correlator. Baselines: the data set to zero beyond t_max
('zero'), and the transform at the larger eps' = 4/t_max which needs no extension ('eps4/tmax', shows how different the two transforms are).
Methods: ESPRIT (sum of complex exponentials from the SVD of the Hankel matrix) and linear prediction (least squares, forward).
For every method the result is given for the best order (chosen with the knowledge of the exact answer, an optimistic limit) and for the order chosen
from the data alone (smallest residual on the last quarter of the given window when fitted on the first three quarters).
"""
import sys
import numpy as np

def fourier(x, dt, energy, eps, n=None):
    n = round(4/eps/dt) if n is None else n
    w = np.full(n + 1, dt); w[[0, -1]] /= 2
    return np.sum(w*np.exp((1j*energy - eps)*np.arange(n + 1)*dt)*x[:n + 1])

def esprit(x, order, n_total):
    n = len(x); L = n//2
    H = np.array([x[i:i + L] for i in range(n - L + 1)])
    u, s, vh = np.linalg.svd(H, full_matrices=False)
    order = min(order, len(s) - 1)
    v = vh[:order].conj().T
    z = np.linalg.eigvals(np.linalg.pinv(v[:-1]) @ v[1:])
    V = z[None, :]**np.arange(n)[:, None]
    c = np.linalg.lstsq(V, x, rcond=None)[0]
    return (z[None, :]**np.arange(n_total)[:, None]) @ c

def linpred(x, order, n_total):
    n = len(x)
    A = np.array([x[i:i + order][::-1] for i in range(n - order)])
    a = np.linalg.lstsq(A, x[order:], rcond=1e-10)[0]
    y = list(x)
    for _ in range(n_total - n):
        y.append(np.dot(a, y[-1:-order - 1:-1]))
    return np.array(y)

def study(name, t, x, energies, eps_list, tmaxs, noise=(0.0, 1e-3), stride=1, seed=1):
    dt = t[1] - t[0]
    rng = np.random.default_rng(seed)
    for eps in eps_list:
        nT = round(4/eps/dt)
        if nT >= len(x):
            continue
        exact = np.array([fourier(x, dt, E, eps) for E in energies])
        for tmax in tmaxs:
            m = round(tmax/dt)
            if m >= nT:
                continue
            for sig in noise:
                given = x[:m + 1] + sig*(rng.normal(size=m + 1) + 1j*rng.normal(size=m + 1))/np.sqrt(2)
                zero = np.concatenate([given, np.zeros(nT - m)])
                rel = lambda y: np.max(np.abs(np.array([fourier(y, dt, E, eps) for E in energies]) - exact)/np.abs(exact))
                big = np.max(np.abs(np.array([fourier(x, dt, E, 4/tmax) for E in energies]) - exact)/np.abs(exact))
                line = f"{name} eps {eps} t_max {tmax} noise {sig:g}: zero {rel(zero):.3f} | eps'=4/t_max {big:.3f}"
                sub = given[::stride]            # the methods use every stride-th point
                ns = len(sub); nt_sub = nT//stride + 1
                for label, method, orders in (("esprit", esprit, range(1, ns//2)), ("linpred", linpred, range(1, 2*ns//3))):
                    res, val = {}, {}
                    k = 3*ns//4
                    for order in orders:
                        try:
                            y = method(sub, order, nt_sub)
                            yv = method(sub[:k], min(order, k//2 - 1) if label == "esprit" else min(order, 2*k//3 - 1), ns)
                        except Exception:
                            continue
                        if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e6:
                            continue
                        # back to the full grid by the transform on the coarse grid
                        dts = dt*stride
                        ex_s = np.array([fourier(x[::stride], dts, E, eps, nT//stride) for E in energies])
                        got = np.array([fourier(y, dts, E, eps, nT//stride) for E in energies])
                        res[order] = np.max(np.abs(got - ex_s)/np.abs(ex_s))
                        val[order] = np.abs(yv[k:ns] - sub[k:]).max() if np.all(np.isfinite(yv)) else np.inf
                    if res:
                        best = min(res, key=res.get); chosen = min(val, key=val.get)
                        tail = np.abs(method(sub, chosen, nt_sub)[ns:] - x[::stride][ns:nt_sub]).max()
                        line += f" | {label}: best {res[best]:.3f} (order {best}), chosen {res[chosen]:.3f} (order {chosen}, largest error of the extension {tail:.2g})"
                print(line, flush=True)

if __name__ == "__main__":
    D = "/home/user/RESOS3D/data/"
    E_D = -2.2246
    which = sys.argv[1]
    if which == "pairs":
        for f, N in (("explore_pair_powers_a2_l0_Nr12_dt0.05_T4_N2_r3.npz", 2), ("explore_pair_powers_a2_l0_Nr12_dt0.05_T4_N3_r4.npz", 3), ("explore_pair_powers_a2_l0_Nr12_dt0.05_T4_N4_r4.npz", 4)):
            d = np.load(D + f)
            print(f"-- {N} pairs, exact correlator, a=2 l_max=0 N_r=12, threshold of {N} deuterons; rank-4 product error for reference:",
                  [round(abs(fourier(d['product'] - d['exact'], 0.05, N*E_D, e))/abs(fourier(d['exact'], 0.05, N*E_D, e)), 3) for e in (4.0, 2.0, 1.0)], "(eps 4, 2, 1)")
            study(f"N={N}", d["t"], d["exact"], [N*E_D], [2.0, 1.0], [0.5, 1.0, 2.0])
            if N > 2:
                print(f"-- {N} pairs, the rank-4 product itself as the given data (its own error included)")
                x = d["exact"]; dt = 0.05
                for eps in (2.0, 1.0):
                    nT = round(4/eps/dt); ex = fourier(x, dt, N*E_D, eps)
                    for tmax in (0.5, 1.0):
                        m = round(tmax/dt); g = d["product"][:m + 1]
                        out = []
                        for label, method, orders in (("esprit", esprit, range(1, (m + 1)//2)), ("linpred", linpred, range(1, 2*(m + 1)//3))):
                            r = {}
                            for o in orders:
                                y = method(g, o, nT + 1)
                                if np.all(np.isfinite(y)) and np.abs(y).max() < 1e6:
                                    r[o] = abs(fourier(y, dt, N*E_D, eps) - ex)/abs(ex)
                            b = min(r, key=r.get)
                            out.append(f"{label} best {r[b]:.3f} (order {b}), median over orders {np.median(list(r.values())):.3f}")
                        print(f"N={N} eps {eps} t_max {tmax}: " + " | ".join(out))
    else:
        for f in ("correlator_3S1_a1_l2_Nr10_om4_dt0.0025_T2_fast.npz", "correlator_3S1_a2_l2_Nr5_om4_dt0.0025_T2_fast.npz"):
            d = np.load(D + f)
            x = d["correlator"][:, 0]/d["correlator"][0, 0]
            print("--", f, "two nucleons, energies relative to 3 omega/2 = 6 MeV: -5, 0, 2, 5, 10 MeV")
            study("NN", d["times"], x, [6.0 + e for e in (-5, 0, 2, 5, 10)], [2.0], [0.25, 0.5, 1.0], stride=8)
