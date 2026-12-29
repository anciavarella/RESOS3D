"""Channels of two deuterons on the periodic cubic lattice for inelastic scattering (DD_SCATTERING_PLAN.md).

Status (2026-12-29). The functions that raise NotImplementedError are not written. Their equations are in the sections of the plan that are named in the docstrings, and their tests are in tests/test_dd_inelastic.py.

channel  S    clusters                       open
dd       2    two deuterons with spin up     at the threshold
dpn      2    deuteron, proton, neutron      above the binding energy of the deuteron
dd0      0    two deuterons                  at the threshold
tp       0    triton and proton, minus 3He and neutron, divided by sqrt(2) (isospin 0)    at the threshold, with about 4.0 MeV released

All states have the total momentum zero and the full symmetry of the cube, and their functions are real. A shell is the set of the momenta q that are related by the symmetries of the cube, and the state of a channel and a shell has the norm 1
without the exchange of nucleons between the clusters.
"""
from dataclasses import dataclass

import numpy as np

CHANNELS = {"dd": 2, "dpn": 2, "dd0": 0, "tp": 0}           # total spin
# Coefficients of D^dag_m D^dag_m' for two deuterons with the spin components m and m'
SPIN_COUPLING = {2: {(1, 1): 1.0}, 0: {(1, -1): 3**-0.5, (0, 0): -3**-0.5, (-1, 1): 3**-0.5}}
E_DEUTERON, E_TRITON = -2.2246, -8.48                       # MeV, on the infinite lattice and in the box


@dataclass(frozen=True)
class Shell:
    """One shell of relative momenta."""
    q: tuple            # one momentum in units of 2 pi/(L a)
    n: int              # number of momenta
    energy: float       # energy of the two clusters in MeV


def scattering_params(a, L, S):
    """CubicParams with the deuteron at -2.2246 MeV on the infinite lattice, and for S = 0 with D fitted to the triton at -8.48 MeV in the box (tune_three_body)."""
    if S not in SPIN_COUPLING:
        raise ValueError("S has to be 0 or 2")
    raise NotImplementedError("plan, section Hamiltonian and couplings")


def tune_three_body(p, energy=E_TRITON):
    """The coupling D in MeV fm^6 for which the triton with total momentum zero has the energy in the box of p. The values of reports/dd_inelastic/triton_check.txt have to be reproduced."""
    raise NotImplementedError("plan, section Triton")


def triton_state(p, K=(0, 0, 0)):
    """Energy in MeV and the functions a[x_1, x_2] and b[x_1, x_2] of the triton with spin up and the total momentum K, with sum |a|^2 + |b|^2 = 1."""
    raise NotImplementedError("plan, section Triton")


def shells(p, channel):
    """The list of the Shell of a channel with two clusters, in the order of the energies of the clusters in the box."""
    _two_clusters(channel)
    raise NotImplementedError("plan, section Channel states")


def channel_state(p, channel, shell):
    """The normalized state of a channel and a shell as the amplitudes of dd_exact.FourNucleons. For dpn the shell is a pair (total momentum of the pair, number of its state)."""
    _known(channel)
    raise NotImplementedError("plan, section Channel states")


def local_pairs(p, S, R):
    """The operator of two local pairs at the origin and at R, as a list of (coefficient, [(site, component), ...]) with one entry for each product of four operators c."""
    if S not in SPIN_COUPLING:
        raise ValueError("S has to be 0 or 2")
    raise NotImplementedError("plan, section Sources")


def local_state(p, S, R):
    """The state O^dag |0> of local_pairs with total momentum zero as the amplitudes of dd_exact.FourNucleons, which is the fixed state for the comparison with the exact evolution."""
    if S not in SPIN_COUPLING:
        raise ValueError("S has to be 0 or 2")
    raise NotImplementedError("plan, section Sources")


def density_of_states(p, channel, E):
    """rho_c(E) = int d^3q/(2 pi)^3 delta(E - E_c(q)) in 1/(MeV fm^3) and the momentum q in fm^-1 from the measured dispersion of the clusters, for complex E relative to the threshold of two deuterons."""
    _two_clusters(channel)
    np.asarray(E, complex)
    raise NotImplementedError("plan, section Normalization")


def _known(channel):
    if channel not in CHANNELS:
        raise ValueError(f"the channel has to be one of {tuple(CHANNELS)}")


def _two_clusters(channel):
    _known(channel)
    if channel == "dpn":
        raise ValueError("the channel dpn contains three clusters")
