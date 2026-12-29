import time
import numpy as np
from common import *

p = params(4.0, 2)
modes = next(iter(product_source(p, point_nucleons(3), False)))[::-1]
t0 = time.time(); S = Sectors(hamiltonian_terms(p), p.n_modes, 3); print("sectors", time.time() - t0, flush=True)
t0 = time.time(); D = Double(S); print("double init", time.time() - t0, flush=True)
y0 = [cluster(S, (m,), min(2, j + 1)) for j, m in enumerate(modes)]
t0 = time.time(); d = full_derivative(S, y0[2], 3); print("full derivative", time.time() - t0, flush=True)
t0 = time.time(); d = full_derivative(S, y0[2], 3); print("full derivative again", time.time() - t0, flush=True)
psi = bras(S, y0)
rho = S.density(psi[2], 2)
t0 = time.time(); z2 = S.contract(1, d[3], 3, rho); print("contract", time.time() - t0, flush=True)
t0 = time.time(); G = gamma2(S, psi[2], 2); print("gamma2", time.time() - t0, flush=True)
t0 = time.time(); w = D(d[3], G); print("double", time.time() - t0, flush=True)
rng = np.random.default_rng(1); d[3] = rng.normal(size=d[3].shape) + 1j*rng.normal(size=d[3].shape); rho = rng.normal(size=rho.shape); rho = rho + rho.T; z2 = S.contract(1, d[3], 3, rho)
t0 = time.time(); w = D(d[3], G); print("double", time.time() - t0, flush=True)
# check: the double contraction with the determinant part equals C^2 z/2
z1 = S.contract(1, z2, 2, rho)/2
print("check det", np.abs(D(d[3], gamma2_det(rho)) - z1).max(), np.abs(z1).max())
