import sys, time
import numpy as np
import direct
from direct2 import Direct2
direct.Direct = Direct2
d = np.load("nuc_L4.npz")
h, V, rho, theta, one, two = d["h"], d["V"], d["rho"], d["theta"], d["one"], d["two"]
h = np.where(np.abs(h) > 1e-9, h, 0.0)
scheme, dt = sys.argv[1], float(sys.argv[2]); steps = round(float(sys.argv[3])/dt)
t0 = time.time()
C = np.array([np.sum(th*one) + np.dot(Y.ravel(), two.ravel())/2 for th, Y in direct.evolve_direct(h, V, rho, theta, dt, steps, scheme=scheme)])
print(scheme, "dt", dt, "seconds per step", (time.time()-t0)/steps, flush=True)
np.save(f"C_L4_direct2_{scheme}_{dt}.npy", C)
