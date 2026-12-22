"""Interpolating operators of the two channels in the basis (Eqs. source and sourceBasis).

An operator O^dag = sum_{a<b} s_ab c^dag_a c^dag_b is stored as the dictionary {(a, b): s_ab}. The
coefficients have the unit fm^(-3/2).
"""
import math
from typing import NamedTuple

import numpy as np

from .angular import orbitals
from .basis import HBARC, Mode, mode_index


class Channel(NamedTuple):
    """Spin and isospin of the pair with their projections."""
    S: int
    S_z: int
    T: int
    T_z: int

    def coupling(self, p):
        """C_ch of Eq. (channels) in MeV fm^3, as an array over the radii if it depends on them."""
        c_s, c_t = (np.array(c) if np.ndim(c) else c for c in (p.c_s, p.c_t))
        return c_s - 3*c_t if self.S == 0 else c_s + c_t


CHANNELS = {"1S0": Channel(0, 0, 1, 0), "3S1": Channel(1, 1, 0, 0)}
COMPONENTS = {"1S0": [Channel(0, 0, 1, t) for t in (1, 0, -1)],
              "3S1": [Channel(1, s, 0, 0) for s in (1, 0, -1)]}


def cm_width(p):
    """b = (M omega)^(-1/2) in fm, with M = 2 m_N."""
    if p.omega <= 0:
        raise ValueError("the width has to be given for omega = 0")
    return HBARC/math.sqrt(2*p.m_n*p.omega)


def cm_wavefunction(R, b, state="0s"):
    """Oscillator states 0s and 1s of the center of mass with width b.

    Both functions are normalized in the continuum. The 1s function is positive at R = 0.
    """
    x = (np.asarray(R, float)/b)**2
    phi = (math.pi*b**2)**(-0.75)*np.exp(-x/2)
    if state == "0s":
        return phi
    if state == "1s":
        return math.sqrt(2/3)*(1.5 - x)*phi
    raise ValueError(f"unknown center-of-mass state {state}")


def _pair_projections(J, M):
    """Amplitudes <1/2 s 1/2 s'|J M> as the list of (2s, 2s', amplitude)."""
    if J == 1 and abs(M) == 1:
        return [(M, M, 1.0)]
    if M != 0 or J not in (0, 1):
        raise ValueError(f"no pair state with J = {J}, M = {M}")
    h = math.sqrt(0.5)
    return [(1, -1, h), (-1, 1, h if J == 1 else -h)]


def pair_source(p, channel, state="0s", b=None, weight=1.0):
    """O^dag_ST of Eq. (sourceBasis) with the center of mass in the given state.

    The wavefunction of the center of mass is multiplied by the weight at each radius. For a coupling
    that depends on the radius the amplitude requires the weight C_ch(r), since the source is then the
    pair operator that occurs in the contact interaction (amplitude_from_correlator in tuning.py).
    """
    weight = np.broadcast_to(weight, p.n_r)
    b = cm_width(p) if b is None else b
    out = {}
    for n in range(1, p.n_r + 1):
        phi = float(cm_wavefunction(p.radius(n), b, state)*weight[n - 1])
        for s1, s2, cs in _pair_projections(channel.S, channel.S_z):
            for t1, t2, ct in _pair_projections(channel.T, channel.T_z):
                for l, m in orbitals(p.l_max):
                    i = mode_index(Mode(n, l, m, s1, t1), p.l_max)
                    j = mode_index(Mode(n, l, -m, s2, t2), p.l_max)
                    x = phi*cs*ct*(-1)**m/math.sqrt(2)
                    key, x = ((i, j), x) if i < j else ((j, i), -x)
                    out[key] = out.get(key, 0.0) + x
    return out
