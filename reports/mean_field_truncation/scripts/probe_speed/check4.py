import numpy as np
from rlm3d.exact_box import OpenBox
from direct import Direct
from direct2 import Direct2
box = OpenBox((2, 2, 3), 2.0, (20.0, -15.654)); N = box.N; rng = np.random.default_rng(0)
h = box.h.astype(float) + np.diag(rng.normal(size=N))
A = rng.normal(size=(N,N)); rho = A@A.T/N/N
Y = rng.normal(size=(N,)*4) + 1j*rng.normal(size=(N,)*4); Y = Y + Y.transpose(1,0,3,2); th = rng.normal(size=(N,N)) + 0j
a, b = Direct(h, box.V, rho).total(th, Y, np.empty_like(Y)); a2, b2 = Direct2(h, box.V, rho).total(th, Y, np.empty_like(Y))
print("difference of the two forms", np.abs(a2-a).max(), np.abs(b2-b).max())
