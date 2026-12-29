"""Exact evolution of four nucleons on the cubic lattice for the channels of dd_channels.py (DD_SCATTERING_PLAN.md).

Status (2026-12-29). Not written. The equations are in the section "Exact reference" of the plan.

The total momentum is zero, and the first nucleon is kept at the origin. The state is an array with L^9 elements for each component,

S = 2    one component, p up, p up, n up, n up, as in DeuteronPair of dd_cubic.py
S = 0    p up, p down, n up, n down | p up, p up, n down, n down | p down, p down, n up, n up

The matrix of the correlators for real states f and i of the channels is

    C_fi(t) = <f| exp(-i H t) |i> = C_if(t),    C_fi(-t) = C_fi(t)^*.
"""
from .dd_channels import SPIN_COUPLING


class FourNucleons:
    """The Hamiltonian and the evolution of four nucleons with the spin S on the lattice p."""

    def __init__(self, p, S, workers=1, dtype=float):
        if S not in SPIN_COUPLING:
            raise ValueError("S has to be 0 or 2")
        if S == 2 and p.d_3:
            raise ValueError("the three-body coupling does not contribute for S = 2")
        self.p, self.S, self.workers, self.dtype = p, S, workers, dtype
        self.components = 1 if S == 2 else 3

    def apply(self, x):
        """The Hamiltonian for x[component, x_2, x_3, x_4]."""
        raise NotImplementedError("plan, section Exact reference")

    def correlators(self, final, initial, times, dt=None):
        """C[t, f, i] for lists of states. With dt the Trotter circuit of cubic.trotter_terms with this step is used, and without it the evolution is continuous in time."""
        raise NotImplementedError("plan, section Exact reference")

    def resolvent(self, final, initial, z, steps=200):
        """<f| (z - H)^-1 |i> for complex energies z from the block Lanczos recursion, which contains all times."""
        raise NotImplementedError("plan, section Exact reference")
