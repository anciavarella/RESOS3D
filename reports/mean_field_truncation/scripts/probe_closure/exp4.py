"""Rayleigh-Ritz response in {O |Psi'>} for an approximate state Psi' (determinant times pair functions), A = 4. Reference: exact response of the exact state."""
import sys
import numpy as np
from rlm3d.alpha_cubic import averaged_response
from rlm3d.exact_box import ExactNucleus, OpenBox
W = np.arange(0, 80.1, 1.0)
shape = tuple(map(int, sys.argv[1:4])); g = (20.0, -15.654); q = (0.0, 0.79, 0.79)
box = OpenBox(shape, 2.0, g); N = box.N
X = ExactNucleus(box, 1)
E, psi = X.ground_state()
theta, right, J = box.probe(q)
def reference(state):
    m = 4*np.sum(right*X.density(state))
    return X.act(X.one_body(right), state) - m*state
e, w = X.response(reference(psi)); e = e - E
Ec, psic, _, _ = X.correlated_state(np.linalg.eigh(box.h)[1][:, :1])
print(f"box {shape} E={E:.3f} E_c={Ec:.3f} overlap {abs(np.sum(psi*psic)):.5f}")
for name, state, E0 in (("exact", psi, E), ("correlated", psic, Ec)):
    chi = reference(state)
    hops = [(k, m) for k in range(N) for m in range(N)]
    mats = {}
    for (k, m) in hops:
        a = np.zeros((N, N)); a[k, m] = 1
        mats[(k, m)] = X.one_body(a).real
    Ev = [X.act(mats[km], state) for km in hops]
    sets = {"0+E": [state] + Ev, "0+E+En": [state] + Ev + [X.act(mats[(x, x)], v) for v in Ev for x in range(N)]}
    for label, vs in sets.items():
        B = np.array([v.ravel() for v in vs])
        s, U = np.linalg.eigh(B @ B.T)
        for cut in (1e-9, 1e-4):
            keep = s > cut*s.max()
            Q = (U[:, keep]/np.sqrt(s[keep])).T @ B
            Hs = Q @ np.array([X.apply(v.reshape(state.shape)).ravel() for v in Q]).T
            ev, u = np.linalg.eigh((Hs + Hs.T)/2)
            amp = u.T @ (Q @ chi.ravel())
            ee, ww = ev - E0, np.abs(amp)**2
            out = [f"{name} {label} cut {cut:g}: rank {keep.sum()}, strength {ww.sum():.4f} (exact {w.sum():.4f}), lowest {ee.min():.2f}"]
            for eps in (5, 10, 20):
                S = averaged_response(e, w, W, eps)
                out.append(f"eps={eps}: {100*np.abs(averaged_response(ee, ww, W, eps) - S).max()/S.max():.1f}")
            print(*out, flush=True)
