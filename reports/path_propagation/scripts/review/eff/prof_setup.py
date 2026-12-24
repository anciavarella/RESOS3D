"""Where the preparation time of the fast engine goes (l_max, n_r, A, ope)."""
import sys, time, cProfile, pstats, io
import numpy as np
from rlm3d.basis import Params
from rlm3d.hamiltonian import hamiltonian_terms, one_body_terms, two_body_terms, contact_matrix, penalty_matrix, same_radius_terms, different_radii_terms
from rlm3d.trotter import trotter_terms, two_body_groups, symmetric_order
from rlm3d.prop_numba import NucleonBasis
from rlm3d import prop_numba

l_max, n_r, A, ope = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
p = Params(a=2.0, n_r=n_r, l_max=l_max, omega=4.0, c_s=-100.0, c_t=-10.0, n_nucleons=A, r_0=1.2 if ope else None)
# warm up numba
q = Params(a=2.0, n_r=2, l_max=0, omega=4.0, c_s=-100.0, c_t=-10.0, n_nucleons=2)
_B = NucleonBasis(q, (0, 1)); prop_numba.propagate(_B.step(0.01), _B.vector({(0, 1): 1.0}), 2)
T = {}
t = time.perf_counter()
one = one_body_terms(p); T['one_body_terms'] = time.perf_counter() - t
t = time.perf_counter()
two = two_body_terms(p); T['two_body_terms'] = time.perf_counter() - t
t = time.perf_counter()
groups = two_body_groups(two); T['two_body_groups'] = time.perf_counter() - t
t = time.perf_counter()
factors = symmetric_order([[x] for x in one], groups, 0.005); T['symmetric_order'] = time.perf_counter() - t
modes = {2: (0, 3), 3: (0, 1, 3), 4: (0, 1, 2, 3)}[A]
t = time.perf_counter()
B = NucleonBasis(p, modes); T['basis'] = time.perf_counter() - t
pr = cProfile.Profile(); pr.enable()
t = time.perf_counter()
C = B.compile(factors); T['compile'] = time.perf_counter() - t
pr.disable()
print(f"l_max {l_max} n_r {n_r} A {A} ope {ope}: modes {p.n_modes} states {B.dim} terms one {len(one)} two {len(two)} groups {len(groups)} rotations {C.rotations} memory {C.memory/1e6:.1f} MB")
print({k: round(v, 3) for k, v in T.items()})
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('cumulative').print_stats(14); print('\n'.join(s.getvalue().splitlines()[:40]))
# step time
x = B.vector({tuple(B.states[0]): 1.0})
t = time.perf_counter(); prop_numba.propagate(C, x, 3); t3 = (time.perf_counter() - t)/3
print(f"step time {t3:.4g} s, rotations/s {C.rotations/t3:.3e}")
print("sizes: kind", C.kind.shape, "phases", C.phases.shape, C.phases.nbytes/1e6, "MB; I,J", C.I.nbytes/1e6, C.J.nbytes/1e6, "MB; start", C.start.nbytes/1e6)
