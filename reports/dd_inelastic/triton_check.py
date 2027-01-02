"""Energy of the triton and the three-body coupling D on the periodic cubic lattice.

    PYTHONPATH=. python reports/dd_inelastic/triton_check.py

This is the check for DD_SCATTERING_PLAN.md (2026-12-29) and not a part of the package. The couplings are fitted to the energy -2.2246 MeV of the deuteron and to a_s = -23.7 fm on the infinite lattice. The state with S = T = 1/2 and
the total momentum K is stored relative to the proton as two functions of the positions of the neutrons (section "Triton" of the plan). The first part compares the energy with the Hamiltonian of rlm3d/cubic.py in the
space of three nucleons, with and without D. The second part determines D for the energy -8.48 MeV and the kinetic mass from the lowest momentum of the box.
"""
import numpy as np
import scipy.fft as fft
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh

from rlm3d.basis import HBARC
from rlm3d.cubic import N_DOWN, N_UP, P_UP, hamiltonian_terms, lattice_params, quantum_number_codes
from rlm3d.dd_cubic import coupling_for_binding, deuteron_energy
from rlm3d.prop_numba import NucleonBasis
from rlm3d.sources import CHANNELS

E_T = -8.48


def triton_energy(p, d, K=0):
    """Lowest energy in MeV for d = D/a^6 and the total momentum (K, 0, 0) in units of 2 pi/(L a)."""
    L, N = p.L, p.n_sites
    g_1, g_0 = (CHANNELS[c].coupling(p)/p.a**3 for c in ("3S1", "1S0"))
    e = 2*p.hopping*(1 - np.cos(2*np.pi*np.arange(L)/L))
    k = np.ogrid[tuple(slice(L) for _ in range(6))]
    T = sum(e[q] for q in k) + sum(e[((K if i == 0 else 0) - k[i] - k[i + 3]) % L] for i in range(3))
    kinetic = lambda x: fft.ifftn(T*fft.fftn(x.reshape((L,)*6))).reshape(N, N)
    zero = 1.0*(np.arange(N) == 0)
    V_a = g_1*zero[:, None] + (g_1 + g_0)/2*zero[None, :] + g_0*np.eye(N) + d*np.outer(zero, zero)
    V_b = (g_1 + g_0)/2*(zero[:, None] + zero[None, :])
    off = (g_1 - g_0)/2

    def apply(v):
        a, b = v.reshape(2, N, N)
        b = (b - b.T)/2
        x, y = kinetic(a) + V_a*a, kinetic(b) + V_b*b
        x[:, 0] += off*np.sqrt(2)*b[:, 0]
        y[:, 0] += off/np.sqrt(2)*a[:, 0]
        y[0, :] -= off/np.sqrt(2)*a[:, 0]
        return np.concatenate([x.ravel(), y.ravel()])
    start = np.concatenate([np.exp(zero[:, None] + zero[None, :]).ravel(), np.zeros(N*N)]).astype(complex)
    return float(eigsh(LinearOperator((2*N*N,)*2, matvec=apply, dtype=complex), k=1, which="SA", v0=start, tol=1e-8)[0][0])


def fock_energy(p):
    """The lowest energy of all states with the quantum numbers of p up, n up, n down."""
    H = NucleonBasis(p, sorted(p.mode((0, 0, 0), s) for s in (P_UP, N_UP, N_DOWN)), codes=quantum_number_codes(p)).hamiltonian(hamiltonian_terms(p))
    return float(eigsh(H, k=1, which="SA")[0][0])


if __name__ == "__main__":
    for L, d in ((2, 0.0), (2, 17.0), (3, 17.0)):
        p = lattice_params(3.0, L, d_3=d*3.0**6)
        print(f"check a=3 L={L} D/a^6={d:g}: {triton_energy(p, d):.8f} {fock_energy(p):.8f} MeV", flush=True)
    for a in (4.0, 3.0, 2.5, 2.0):
        a_t = coupling_for_binding(a, 2.2246)
        for L in (4, 5):
            p = lattice_params(a, L, a_3s1=a_t)
            d = brentq(lambda x: triton_energy(p, x) - E_T, -10, 120, xtol=1e-4)
            step = triton_energy(p, d, 1) - triton_energy(p, d)
            mass = HBARC**2*(2*np.pi/(a*L))**2/(2*step)/(3*p.m_n)
            print(f"a={a:g} L={L} a_t={a_t:.4f} fm E_d(L)={deuteron_energy(p):.3f} E_t(D=0)={triton_energy(p, 0.0):.3f} D/a^6={d:.3f} MeV mass/(3m)={mass:.2f}", flush=True)
