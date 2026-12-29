"""Reviewer's independent projection at rank 1.  usage: proj.py NX NY NZ A [exact|correlated] [direct]"""
import sys, time
import numpy as np
from scipy.linalg import eigh
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import hartree_fock

shape = tuple(map(int, sys.argv[1:4])); A = int(sys.argv[4]); kind = sys.argv[5] if len(sys.argv) > 5 else "exact"
direct = "direct" in sys.argv
W = np.arange(0, 80.1, 1.0)
lor = lambda e, w, eps: np.array([np.sum(w*eps/np.pi/((x - e)**2 + eps**2)) for x in W])
t0 = time.time()
box = OpenBox(shape, 2.0, (20.0, -15.654)); n = A//4
X = ExactNucleus(box, n); N, D = box.N, X.D
E0, psi0 = X.ground_state()
print(f"box {shape} A={A} D^4={D**4} E0={E0:.4f} ({time.time()-t0:.0f} s)", flush=True)
q = (0.0, 0.79, 0.79)
ph = np.exp(1j*box.a*(box.x @ np.array(q)))          # Theta^dag = sum_l ph_l E_ll
# exact reference exactly as in measure_nucleon_number.py
rho0 = X.density(psi0); mean0 = 4*np.sum(ph*np.diag(rho0))
chi0 = X.act(X.one_body(np.diag(ph)), psi0) - mean0*psi0
e_ex, w_ex = X.response(chi0); e_ex = e_ex - E0
if kind == "exact":
    psi, Eref = psi0, E0
else:
    rng, starts = np.random.default_rng(0), [rho0]
    for i in range(6):
        u = np.linalg.eigh(box.h + (20*np.diag(rng.normal(size=N)) if i else 0))[1][:, :n]
        starts.append(u @ u.T)
    phi, E_HF = min((hartree_fock(box.h, box.V, n, s) for s in starts), key=lambda x: x[1])
    Eref, psi, _, _ = min((X.correlated_state(y) for y in (phi, np.linalg.eigh(box.h)[1][:, :n])), key=lambda x: x[0])
    print(f"correlated E={Eref:.4f} overlap {abs(np.sum(psi*psi0)):.5f} <H>={np.sum(psi*X.apply(psi)):.4f}", flush=True)

def unit(l, m):
    a = np.zeros((N, N)); a[l, m] = 1.0
    return X.one_body(a).real

def contract(left, chi):
    """<left| E_{k k'} |chi> for all k, k', summed over the four component axes (own code)."""
    out = np.zeros((N, N))
    for ax in range(4):
        L = np.moveaxis(left, ax, 0).reshape(D, -1); C = np.moveaxis(chi, ax, 0).reshape(D, -1)
        R = L @ C.T
        for (k, m), (i, j, s) in X.elements.items():
            out[k, m] += np.sum(s*R[i, j])
    return out

pairs = [(l, m) for l in range(N) for m in range(N)]
M = len(pairs)
S = np.zeros((M, M)); K = np.zeros((M, M))
if direct:
    vec = np.array([X.act(unit(l, m), psi).ravel() for l, m in pairs])
    Hv = np.array([X.apply(v.reshape(psi.shape)).ravel() for v in vec])
    S = vec @ vec.T; K = vec @ Hv.T - Eref*S
else:
    for j, (l, m) in enumerate(pairs):
        v = X.act(unit(l, m), psi)
        S[:, j] = contract(psi, v).T.ravel()                 # <Psi|E_{l' l}|v> stored at index (l, l')
        K[:, j] = contract(psi, X.apply(v)).T.ravel() - Eref*S[:, j]
print(f"S asym {np.abs(S-S.T).max():.2e} K asym {np.abs(K-K.T).max():.2e}  ({time.time()-t0:.0f} s)", flush=True)
S = (S + S.T)/2; K = (K + K.T)/2
np.savez(f"proj_{'x'.join(map(str,shape))}_{A}_{kind}.npz", S=S, K=K, e_ex=e_ex, w_ex=w_ex, E0=E0, Eref=Eref)
# chi in the basis: Theta^dag psi - mean psi, psi = (1/A) sum_l E_ll psi
c = np.zeros(M, complex)
dens = np.array([S[pairs.index((l, l))] @ np.eye(M)[:, 0]*0 for l in range(N)])  # placeholder unused
diag = [pairs.index((l, l)) for l in range(N)]
one = np.zeros(M); one[diag] = 1.0/A                      # coefficient vector of psi
norm = one @ S @ one
thd = np.zeros(M, complex); thd[diag] = ph
mean = (one @ S @ thd)/norm
c = thd - mean*one
print(f"<psi|psi> from S {norm:.10f}; mean {mean:.6f} (ref {mean0:.6f}); m0 proj {np.real(c.conj()@S@c):.8f} exact {w_ex.sum():.8f}")
s, U = np.linalg.eigh(S)
print("eigenvalues of S: max %.3e, counts above rel cut:" % s[-1], {f"{x:g}": int(np.sum(s > x*s[-1])) for x in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2)})
mom_ex = [np.sum(w_ex*e_ex**k) for k in range(6)]
for cut in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2):
    keep = s > cut*s[-1]
    B = U[:, keep]/np.sqrt(s[keep])
    w, V = np.linalg.eigh(B.T @ K @ B)
    amp = V.conj().T @ (B.T @ (S @ c))
    f = np.abs(amp)**2
    errs = [np.abs(lor(w, f, eps) - lor(e_ex, w_ex, eps)).max()/lor(e_ex, w_ex, eps).max()*100 for eps in (5, 10, 20)]
    mom = [np.sum(f*w**k) for k in range(6)]
    print(f"cut {cut:g} rank {keep.sum()} errors% eps5/10/20: " + "/".join(f"{x:.2f}" for x in errs) + f"  w_min {w.min():.3f} strength in w<0: {f[w<-1e-6].sum():.2e}  moments ratio proj/exact: " + " ".join(f"{a/b:.6f}" for a, b in zip(mom, mom_ex)), flush=True)
print(f"exact: {np.sum(w_ex > 1e-8*w_ex.sum())} Lanczos levels, mean energy {mom_ex[1]/mom_ex[0]:.2f}; total {time.time()-t0:.0f} s")
