"""S(E) of two deuterons without an interaction from packets in the shells of the box, for the window in time and the size of the box that DD_SCATTERING_PLAN.md requires (2026-12-29).

    PYTHONPATH=. python reports/dd_inelastic/free_packet_check.py

The exact result is S = 1. The energies of the deuterons with the momenta of the box are those of the lattice, and G_c(q) is evaluated at |q|. The times are in MeV^-1.
"""
import itertools

import numpy as np

from rlm3d.basis import HBARC
from rlm3d.cubic import lattice_params
from rlm3d.dd_cubic import coupling_for_binding, deuteron_energy, deuteron_mass

r = np.linspace(1e-3, 80, 8001)


def G(q, r_0, width, k, sign):
    u = np.exp(-(r - r_0)**2/(2*width**2) + 1j*sign*k*r)
    return 4*np.pi*np.trapezoid(np.sinc(q*r/np.pi)*r*u, r)


# Directions and weights of the average of the dispersion over the angles, which is exact for polynomials of degree 7
DIRECTIONS = [(np.array(x)/np.sqrt(sum(np.array(x)**2)), w) for x, w in (((1, 0, 0), 6/21), ((1, 1, 0), 12*4/105), ((1, 1, 1), 8*9/280))]


def dispersion(p, q):
    """Energy of two deuterons with the relative momentum q in fm^-1, averaged over the angles."""
    return 2*sum(w*(deuteron_energy(p, q*p.a*n) - deuteron_energy(p, L=48)) for n, w in DIRECTIONS)


for a, L, r_0, width, k in ((4.0, 6, 8.0, 2.5, 0.3), (3.0, 6, 5.5, 1.7, 0.5), (2.0, 6, 3.5, 1.2, 0.8), (4.0, 12, 14.0, 4.0, 0.3), (3.0, 16, 14.0, 4.0, 0.4), (2.0, 24, 14.0, 4.0, 0.5)):
    p = lattice_params(a, L, a_3s1=coupling_for_binding(a, 2.2246))
    stars, count = np.unique([sorted(min(x, L - x) for x in q) for q in itertools.product(range(L), repeat=3)], axis=0, return_counts=True)
    E = np.array([deuteron_energy(p, 2*np.pi*s/L, 48) for s in stars])           # with the energy of the infinite lattice, so that only the packets depend on the box
    E = 2*(E - E[0])
    q = 2*np.pi/(L*a)*np.sqrt((stars**2).sum(axis=1))
    g = [np.sqrt(count)*np.array([G(x, r_0, width, k, s) for x in q])/(L*a)**1.5 for s in (-1, 1)]
    w, slope = dispersion(p, k), (dispersion(p, k + 0.01) - dispersion(p, k - 0.01))/0.02
    rho, unit = k**2/(2*np.pi**2*slope), r_0/slope
    out = []
    for n in (1, 2, 2.5, 3, 3.5, 4):
        t = np.linspace(0, n*unit, 3001)
        C = np.exp(-1j*np.outer(t, E)) @ (g[1].conj()*g[0])
        S = np.trapezoid(np.exp(1j*w*t)*C, t)/(2*np.pi*rho*G(k, r_0, width, k, 1).conjugate()*G(k, r_0, width, k, -1))
        out.append(f"{n*unit:.2f}: {S:.2f}")
    print(f"a={a:g} L={L} r_0={r_0:g} width={width:g} k={k:g} E={w:.2f} MeV M/(2m)={deuteron_mass(p)/2/p.m_n:.2f} v={slope:.1f} fm MeV  " + "  ".join(out), flush=True)
