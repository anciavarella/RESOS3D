"""c_a(t) with the cutoff of the rank applied when a product is created, compared with evolve_annihilator (cutoff after every factor)."""
import sys, time
import numpy as np
from common import setup
from rlm3d.trotter import trotter_terms
from rlm3d.prop_opbasis import compile_step
from rlm3d.factorized import evolve_annihilator

def apply_term_ranked(op, action, n_modes, low, r_max):
    support, table = action
    changed = [k for k in op if k & support and k & support in table]
    taken = [(k, op.pop(k)) for k in changed]
    for k, x in taken:
        inside = k & support
        outside = k ^ inside
        odd = outside ^ outside >> n_modes
        for new, mask, y in table[inside]:
            key = outside | new
            if (key & low).bit_count() > r_max:
                continue
            y = -x*y if (odd & mask).bit_count() & 1 else x*y
            if key in op:
                op[key] += y
            else:
                op[key] = y
    return len(changed)

def evolve_ranked(factors, a, n_modes, n_steps, r_max):
    op, low = {1 << a: 1.0 + 0j}, (1 << n_modes) - 1
    visits = 0
    for _ in range(n_steps):
        for factor in factors:
            for action in factor:
                visits += len(op)
                apply_term_ranked(op, action, n_modes, low, r_max)
    return op, visits

for l_max, n_r, r_max, steps in ((0, 3, 2, 3), (0, 5, 2, 3), (0, 5, 3, 1), (1, 2, 2, 1)):
    p, ch, source = setup(l_max, n_r)
    factors = compile_step(trotter_terms(p, 0.005), p.n_modes)
    t0 = time.perf_counter(); ref = evolve_annihilator(factors, 0, p.n_modes, steps, r_max); t1 = time.perf_counter()
    op, visits = evolve_ranked(factors, 0, p.n_modes, steps, r_max); t2 = time.perf_counter()
    diff = max(abs(ref.get(k, 0) - op.get(k, 0)) for k in ref.keys() | op.keys())
    print(f"l_max {l_max} n_r {n_r} modes {p.n_modes} r_max {r_max} steps {steps}: products {len(ref)} vs {len(op)} max diff {diff:.1e} | evolve_annihilator {t1-t0:.2f}s, cutoff at creation {t2-t1:.2f}s, ratio {(t1-t0)/(t2-t1):.1f}", flush=True)
