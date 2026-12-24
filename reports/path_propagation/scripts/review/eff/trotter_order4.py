"""Fourth-order product S4(dt) = S2(s dt)^2 S2((1 - 4 s) dt) S2(s dt)^2 of the Trotter step of the code against the step itself, at equal numbers of S2 stages per unit time."""
import sys
import numpy as np
from scipy.linalg import eigh
from rlm3d.basis import Params
from rlm3d.prop_numba import NucleonBasis, propagate
from rlm3d.prop_dict import normalized_source
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.trotter import trotter_terms
from rlm3d.tuning import wigner_couplings
a, n_r, l_max, T, name = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
p = wigner_couplings(Params(a=a, n_r=n_r, l_max=l_max, omega=4.0, c_s=0, c_t=0))
ch = CHANNELS[name]
source, _ = normalized_source(pair_source(p, ch, weight=ch.coupling(p)))
B = NucleonBasis(p, next(iter(source)))
v = B.vector(source)
e, u = eigh(B.hamiltonian().toarray()); w = u.T @ v
def unitary(dt):
    compiled, cols = B.compile(trotter_terms(p, dt)), []
    for i in range(B.dim):
        propagate(compiled, np.eye(1, B.dim, i)[0], 1, after_step=lambda k, y, record: cols.append(y.copy()))
    return np.array(cols).T
def err(U, dt):
    n = round(T/dt)
    exact = (np.exp(-1j*np.outer(np.arange(n + 1)*dt, e))*w) @ w
    out, y = [v @ v], v.astype(complex)
    for _ in range(n):
        y = U @ y; out.append(v @ y)
    return np.abs(np.array(out) - exact).max()
s = 1/(4 - 4**(1/3))
print(f"a {a} n_r {n_r} l_max {l_max} {name} dim {B.dim}")
print("stages per MeV^-1 | S2: dt, error | S4: dt, error")
for dt4 in [float(x) for x in sys.argv[6].split(",")]:
    A, Bm = unitary(s*dt4), unitary((1 - 4*s)*dt4)
    U4 = A @ A @ Bm @ A @ A
    dt2 = dt4/5
    print(f"{5/dt4:8.0f}  | {dt2:.4f} {err(unitary(dt2), dt2):.3e} | {dt4:.4f} {err(U4, dt4):.3e}")
