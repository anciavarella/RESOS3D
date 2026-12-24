"""Number of nonzero matrix elements per row of the contact interaction of one proton-neutron pair in the lattice basis and in the eigenbasis of H_1."""
import sys
from dataclasses import replace
import numpy as np
sys.path.insert(0, "/home/user/RESOS3D")
from rlm3d.basis import Params
from rlm3d.factorized import FourNucleons
from rlm3d.tuning import scattering_couplings
from basis_sparsity import free_basis
for a, n_r, l_max in [(2.0, 4, 1), (2.0, 6, 1), (2.0, 8, 1), (2.0, 4, 2)]:
    p = scattering_couplings(Params(a=a, n_r=n_r, l_max=l_max, omega=0.0, c_s=0, c_t=0, n_nucleons=3))
    Q = FourNucleons(replace(p, n_nucleons=4), np.add(p.c_s, p.c_t))
    D, d = Q.dim, Q.d
    V = np.zeros((D, D, D, D))
    for k in range(n_r):
        s = slice(k*d, (k + 1)*d)
        V[s, s, s, s] = ((Q.pair*Q.v[k]) @ Q.pair.T).reshape(d, d, d, d)
    X = free_basis(Q)
    W = np.einsum('abcd,ai,bj,ck,dl->ijkl', V, X, X, X, X, optimize=True)
    tol = 1e-10*np.abs(V).max()
    nl = np.count_nonzero(np.abs(V.reshape(D*D, D*D)) > tol, axis=1)
    nf = np.count_nonzero(np.abs(W.reshape(D*D, D*D)) > tol, axis=1)
    print(f"a={a} n_r={n_r} l_max={l_max}: pair states {D*D}; nonzero per row lattice mean {nl.mean():.1f} (rows at equal radii {nl[nl > 0].mean():.1f}), free basis mean {nf.mean():.1f}; total nonzero ratio {nf.sum()/nl.sum():.1f}")
