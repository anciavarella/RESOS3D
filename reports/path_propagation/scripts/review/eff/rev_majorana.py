"""Reviewer's tests of the Majorana propagation with the prototype kernel (copy with a cap on the unpaired count u and on the length at creation).

mode trotter : second order (dt) against the fourth-order product (5 dt) at an equal number of rotations, with the cutoff delta
mode ucap    : cutoff delta alone against delta with a cap on the number of singly occupied modes, and against a length cap
Errors: against the exact continuous-time evolution (err_exact) and against the same circuit without truncation in the pair sector (err_circ).
"""
import sys, time
import numpy as np
from scipy.linalg import eigh
from common import setup
from rlm3d.trotter import trotter_step, trotter_terms
from rlm3d.prop_numba import NucleonBasis, propagate as nb_propagate
from rlm3d import prop_dict
from rlm3d.prop_dict import initial_operator, Readout
import fastmaj_u as fm

def pair_reference(p, source):
    B = NucleonBasis(p, next(iter(source)))
    v = B.vector(source)
    e, u = eigh(B.hamiltonian().toarray()); w = u.T @ v
    def unitary(dt):
        compiled, cols = B.compile(trotter_terms(p, dt)), []
        for i in range(B.dim):
            nb_propagate(compiled, np.eye(1, B.dim, i)[0], 1, after_step=lambda k, y, record: cols.append(y.copy()))
        return np.array(cols).T
    def exact(times):
        return (np.exp(-1j*np.outer(times, e))*w) @ w
    def circuit(U, n):
        out, y = [v @ v], v.astype(complex)
        for _ in range(n):
            y = U @ y; out.append(v @ y)
        return np.array(out)
    return B, unitary, exact, circuit

def run(p, source, taus, n_steps, delta, cut="rotation", ucap=None, kcap=None, ucap_step=None, maxs=400):
    """taus: times of the second-order stages of one step. Truncation by delta after every rotation or at the end of a step."""
    factors = []
    for tau in taus:
        factors += prop_dict.compile_step(trotter_step(p, tau))
    C = fm.Compiled(factors, p.n_modes)
    op = fm.Operator(initial_operator(source), C.W)
    if ucap is not None: op.ucap = ucap
    if kcap is not None: op.kcap = kcap
    read = Readout(source, p.n_modes)
    out = [read(op.to_dict())]; rows = []; peak = 0
    t0 = time.perf_counter()
    for k in range(n_steps):
        op.ensure(8)
        if cut == "step":
            op.step(C, 0.0, 0, True)
            peak = max(peak, op.rows)
            op.stats[7] = fm.truncate_all(op.coef, op.alive, op.n, delta, op.stats)
        else:
            op.step(C, delta, 0, True)
            peak = max(peak, int(op.stats[6]))
            if k == 0:
                op.stats[7] = fm.truncate_all(op.coef, op.alive, op.n, delta, op.stats)
        if ucap_step is not None:
            K = op.keys[:op.n]
            x = (K ^ (K >> np.uint64(1))) & np.uint64(0x5555555555555555)
            u = np.zeros(op.n, np.int64)
            for w in range(K.shape[1]):
                col = x[:, w].copy()
                while col.any():
                    u += (col & np.uint64(1)).astype(np.int64); col >>= np.uint64(1)
            kill = op.alive[:op.n] & (u > ucap_step)
            op.alive[:op.n][kill] = False; op.coef[:op.n][kill] = 0
            op.stats[7] = int(op.alive[:op.n].sum())
        out.append(read(op.to_dict())); rows.append(op.rows)
        if time.perf_counter() - t0 > maxs:
            break
    return np.array(out), np.array(rows), peak, op, time.perf_counter() - t0

mode, l_max, n_r, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
p, ch, source = setup(l_max, n_r)
B, unitary, exact, circuit = pair_reference(p, source)
s4 = 1/(4 - 4**(1/3))
if mode == "trotter":
    dt2 = float(sys.argv[5]); deltas = [float(x) for x in sys.argv[6].split(",")]; cuts = sys.argv[7].split(",")
    dt4 = 5*dt2
    n2, n4 = round(T/dt2), round(T/dt4)
    U2 = unitary(dt2); A, Bm = unitary(s4*dt4), unitary((1 - 4*s4)*dt4); U4 = A @ A @ Bm @ A @ A
    ex2, ex4 = exact(np.arange(n2 + 1)*dt2), exact(np.arange(n4 + 1)*dt4)
    c2, c4 = circuit(U2, n2), circuit(U4, n4)
    print(f"l_max {l_max} n_r {n_r} T {T}: Trotter error without truncation: S2(dt={dt2}) {np.abs(c2-ex2).max():.3e}, S4(dt={dt4}) {np.abs(c4-ex4).max():.3e}", flush=True)
    for delta in deltas:
        for cut in cuts:
            for name, taus, n, ex, cc in (("S2", [dt2], n2, ex2, c2), ("S4", [s4*dt4, s4*dt4, (1 - 4*s4)*dt4, s4*dt4, s4*dt4], n4, ex4, c4)):
                out, rows, peak, op, sec = run(p, source, taus, n, delta, cut)
                m = len(out)
                print(f"  delta {delta:g} cut {cut:8s} {name}: steps {m-1}/{n} err_exact {np.abs(out-ex[:m]).max():.3e} err_circ {np.abs(out-cc[:m]).max():.3e} rows mean {rows.mean():.0f} end {rows[-1]} peak {peak} time {sec:.1f}s", flush=True)
else:
    dt = float(sys.argv[5]); n = round(T/dt)
    U2 = unitary(dt); cc = circuit(U2, n)
    for spec in sys.argv[6:]:
        kv = dict(x.split("=") for x in spec.split(","))
        delta = float(kv.get("delta", 0)); ucap = int(kv["u"]) if "u" in kv else None; kcap = int(kv["k"]) if "k" in kv else None
        cut = kv.get("cut", "rotation")
        out, rows, peak, op, sec = run(p, source, [dt], n, delta, cut, ucap, kcap, int(kv["us"]) if "us" in kv else None, maxs=float(kv.get("maxs", 400)))
        m = len(out)
        e = np.abs(out - cc[:m])
        marks = " ".join(f"t={tt}:{e[:round(tt/dt)+1].max():.2e}" for tt in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0) if round(tt/dt) < m)
        print(f"l_max {l_max} n_r {n_r} dt {dt} {spec:28s}: steps {m-1}/{n} max_err {e.max():.3e} [{marks}] rows mean {rows.mean():.0f} end {rows[-1]} peak {peak} capped {int(op.stats[14])} time {sec:.1f}s", flush=True)
