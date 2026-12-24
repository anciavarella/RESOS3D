"""Parts of the Trotter error for two nucleons: the step of the code, the same step with exact exp(-i H_1 dt/2),
and exp(-i H_1 dt/2) exp(-i H_2 dt) exp(-i H_1 dt/2) with both exponentials exact. The error is the largest error of the correlator up to T,
compared with the exact evolution in continuous time (source with C(0) = 1)."""
import sys
import numpy as np
from scipy.linalg import expm, eigh
from rlm3d.basis import Params
from rlm3d.hamiltonian import one_body_terms, two_body_terms
from rlm3d.prop_numba import NucleonBasis, propagate
from rlm3d.prop_dict import normalized_source
from rlm3d.sources import CHANNELS, pair_source
from rlm3d.trotter import symmetric_order, two_body_groups, trotter_terms
from rlm3d.tuning import wigner_couplings

a, n_r, l_max, T, name = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
p = wigner_couplings(Params(a=a, n_r=n_r, l_max=l_max, omega=4.0, c_s=0, c_t=0))
ch = CHANNELS[name]
source, _ = normalized_source(pair_source(p, ch, weight=ch.coupling(p)))
B = NucleonBasis(p, next(iter(source)))
v = B.vector(source)
one, two = one_body_terms(p), two_body_terms(p)
H1, H2 = B.hamiltonian(one).toarray(), B.hamiltonian(two).toarray()
e, u = eigh(H1 + H2)
w = u.T @ v
def unitary(compiled):
    cols = []
    for i in range(B.dim):
        propagate(compiled, np.eye(1, B.dim, i)[0], 1, after_step=lambda k, y, record: cols.append(y.copy()))
    return np.array(cols).T
def correlator(U, n):
    out, y = [v @ v], v.astype(complex)
    for _ in range(n):
        y = U @ y
        out.append(v @ y)
    return np.array(out)
print(f"a {a} n_r {n_r} l_max {l_max} {name} dim {B.dim} |H1| {np.abs(np.linalg.eigvalsh(H1)).max():.1f} |H2| {np.abs(np.linalg.eigvalsh(H2)).max():.1f} MeV")
print("dt      code_step   exactH1_trotH2   exactH1_exactH2   | H1 only (H2=0): code vs exact")
for dt in [float(x) for x in sys.argv[6].split(",")]:
    n = round(T/dt)
    exact = (np.exp(-1j*np.outer(np.arange(n + 1)*dt, e))*w) @ w
    Ua = unitary(B.compile(trotter_terms(p, dt)))
    E1 = expm(-0.5j*dt*H1)
    U2 = unitary(B.compile(symmetric_order([], two_body_groups(two), dt)))
    Ub = E1 @ U2 @ E1
    Uc = E1 @ expm(-1j*dt*H2) @ E1
    # the one-body part alone
    U1 = unitary(B.compile(symmetric_order([[t] for t in one], [], dt)))
    d1 = np.abs(U1 - expm(-1j*dt*H1)).max()
    errs = [np.abs(correlator(U, n) - exact).max() for U in (Ua, Ub, Uc)]
    print(f"{dt:<7g} {errs[0]:.3e}   {errs[1]:.3e}        {errs[2]:.3e}         | max |U1 - exp| per step {d1:.2e}")
