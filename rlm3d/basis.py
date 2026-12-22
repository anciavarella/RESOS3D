"""Single-particle basis, numbering of the modes, parameters, and units.

Lengths are in fm and energies are in MeV. The Hamiltonian is in MeV, so the evolution time is in
MeV^-1. The factors of hbar c are written explicitly.
"""
from dataclasses import dataclass
from typing import NamedTuple

from .angular import orbitals

HBARC = 197.327     # MeV fm
M_N = 938.92        # isospin averaged nucleon mass in MeV


@dataclass(frozen=True)
class Params:
    """Parameters of the Hamiltonian in the truncated basis.

    No default is given for the quantities that are settled in Stage 2.
    """
    a: float                # radial lattice spacing in fm
    n_r: int                # number of radial points r_n = n a, with n = 1, ..., n_r
    l_max: int              # angular cutoff, equal at all radii
    omega: float            # frequency of the center-of-mass penalty in MeV
    c_s: float              # C_S in MeV fm^3
    c_t: float              # C_T in MeV fm^3
    n_nucleons: int = 2     # A in the prefactor of the penalty
    m_n: float = M_N        # nucleon mass in MeV

    def __post_init__(self):
        if self.a <= 0 or self.n_r < 1 or self.l_max < 0 or self.n_nucleons < 1:
            raise ValueError(f"invalid parameters {self}")

    @property
    def modes_per_radius(self):
        return 4*(self.l_max + 1)**2

    @property
    def n_modes(self):
        """N = 4 N_r (l_max + 1)^2."""
        return self.n_r*self.modes_per_radius

    def radius(self, n):
        """r_n = n a in fm, where n starts at 1."""
        return n*self.a


class Mode(NamedTuple):
    """Quantum numbers of a mode. The spin and isospin projections are stored as 2 s_z and 2 t_z."""
    n: int
    l: int
    m: int
    two_sz: int
    two_tz: int


def mode_index(mode, l_max):
    """Index j of a mode. The radial index varies slowest, followed by (l, m), s_z, and t_z.

    The value +1/2 precedes -1/2 for both projections.
    """
    n, l, m, s, t = mode
    if not (n >= 1 and 0 <= l <= l_max and abs(m) <= l and abs(s) == 1 and abs(t) == 1):
        raise ValueError(f"{mode} is not in the basis with l_max = {l_max}")
    orbital = l*l + l + m
    return 4*((n - 1)*(l_max + 1)**2 + orbital) + (1 - s) + (1 - t)//2


def mode_from_index(j, l_max):
    """Mode with index j, the inverse of mode_index."""
    if j < 0:
        raise ValueError("the mode index is negative")
    rest, spin_isospin = divmod(j, 4)
    n, orbital = divmod(rest, (l_max + 1)**2)
    l, m = orbitals(l_max)[orbital]
    return Mode(n + 1, l, m, 1 - 2*(spin_isospin//2), 1 - 2*(spin_isospin % 2))
