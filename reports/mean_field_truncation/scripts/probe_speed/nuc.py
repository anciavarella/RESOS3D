import sys, time
import numpy as np
from rlm3d.alpha_cubic import Alpha, fit_potential
from rlm3d.cubic import CubicParams
from rlm3d.probe_cubic import NucleusResponse
t = time.time()
L = int(sys.argv[1]); q = [0, 1, 1]
g = fit_potential(CubicParams(2.0, 4, 0.0, 0.0), workers=2)
print("fit", g, time.time()-t, flush=True)
X = Alpha(CubicParams(2.0, L, 0.0, 0.0), g, 2)
E, f = X.ground_state()
print("E", E, time.time()-t, flush=True)
e, w = X.response(f, q)
R = NucleusResponse(X, f, q, 2.0)
print("setup", time.time()-t, flush=True)
np.savez(f"nuc_L{L}.npz", h=R.h, V=X.V, rho=R.rho, theta=R.theta, one=R.values["exact"][0].one, two=R.values["exact"][0].two, oneJ=R.values["exact"][1].one, twoJ=R.values["exact"][1].two, e=e-E, w=w, g=np.array(g))
