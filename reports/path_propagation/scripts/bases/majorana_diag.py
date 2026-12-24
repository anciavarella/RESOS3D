"""Test A: structure of the Majorana expansion of O(t) without truncation at l_max = 0, N_r = 2 (8 modes, 3S1, dt = 0.005, omega = 4 MeV).

For every stored monomial: the number s of singly occupied modes and the number d of doubly occupied modes. Reported at several times:
 - the Hilbert-Schmidt weight sum |o|^2 by s, and the weight of the monomials that enter the readout (s = 2 and a nonzero source amplitude)
 - the readout sum over monomials: |sum o v| against sum |o v| (cancellation), and the number of monomials per nonzero pair amplitude
 - the weight of the vacuum sector: sum over pair states |<0|O(t)|pair>|^2 / (2^(N-2) * HS norm)  [derived: equal to 2^-(N-2) at all times]
 - the same readout after the removal of |o| < delta
"""
import sys, time
import numpy as np
sys.path.insert(0, "/home/user/RESOS3D")
from rlm3d.basis import Params
from rlm3d.prop_dict import compile_step, normalized_source, propagate, Readout, to_tuple
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.trotter import trotter_step
from rlm3d.tuning import wigner_couplings
from rlm3d.majorana import vacuum_state_value

l_max, n_r = 0, int(sys.argv[1]) if len(sys.argv) > 1 else 2
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
p = wigner_couplings(Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=0, c_t=0))
ch = CHANNELS["3S1"]
source = normalized_source(pair_source(p, ch, weight=ch.coupling(p)))[0]
N = p.n_modes
f = compile_step(trotter_step(p, 0.005))
even = sum(1 << 2*j for j in range(N))
R = Readout(source, N)
show = {1, 2, 4, 10, 20, 40, 100, 200}

def analyse(k, op, rec):
    if k not in show:
        return
    keys = np.array(list(op.keys()), dtype=object)
    vals = np.array([op[a] for a in keys])
    w = np.abs(vals)**2
    s = np.array([int(((a ^ (a >> 1)) & even)).bit_count() for a in keys])
    dbl = np.array([int((a & (a >> 1)) & even).bit_count() for a in keys])
    tot = w.sum()
    # readout contributions
    contrib = []
    for a, x in zip(keys, vals):
        sm = R.singles(a)
        if sm.bit_count() != 2:
            contrib.append(0j); continue
        pair = a & (sm | sm << 1)
        v = R.values.get(pair)
        if v is None:
            v = R.values[pair] = R._value(pair)
        contrib.append((-v*x if (a.bit_count() - 2) & 2 else v*x) if v else 0j)
    contrib = np.array(contrib)
    nzc = contrib != 0
    line = f"t={k*0.005:.3f} rows={len(keys)} HS={tot:.4f} weight by singles: " + " ".join(f"s={q}:{w[s == q].sum()/tot:.3f}" for q in sorted(set(s)))
    print(line)
    print(f"   readout: C={contrib.sum():.5f} |C|={abs(contrib.sum()):.4f}  sum|terms|={np.abs(contrib).sum():.3f}  monomials in readout={nzc.sum()}  their HS weight fraction={w[nzc].sum()/tot:.4f}")
    print("   weight of readout monomials by number of doubly occupied modes: " + " ".join(f"d={q}:{w[nzc & (dbl == q)].sum()/tot:.4f}({(nzc & (dbl == q)).sum()})" for q in sorted(set(dbl[nzc]))))
    for delta in (1e-3, 1e-4, 1e-5):
        keep = np.abs(vals) >= delta
        print(f"   one-shot cut delta={delta:g}: kept {keep.sum()} rows, removed weight {w[~keep].sum()/tot:.2e}, readout {abs(contrib[keep].sum()):.4f} (error {abs(contrib[keep].sum() - contrib.sum()):.4f})")
    sys.stdout.flush()

start = time.perf_counter()
out, rec = propagate(f, source, N, steps, after_step=analyse, cut="rotation")
print("wall", round(time.perf_counter() - start, 1), "peak rows", rec.peak_rows)
print("pair states with nonzero source amplitude", len(source), "modes", N, "2^-(N-2) =", 2.0**-(N - 2))
