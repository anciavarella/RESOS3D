"""Inelastic amplitudes of two deuterons from the correlators C_fi(t) with RESOS and with packets (DD_SCATTERING_PLAN.md).

Status (2026-12-29). Not written. All energies are relative to the threshold of two deuterons, and C contains the phase exp(2 i E_d t). The states f and i have the norm 1, the energies E_f and E_i, and n_f and n_i momenta in their shells.

RESOS    with G_fi(z) = -i int_0^inf dt exp(i z t) C_fi(t) and z = E + i epsilon,

             T_fi(z) = (z - E_f)(z - E_i) G_fi(z) - (z - E_f) <f|i>,    t_fi = (L a)^3 T_fi/sqrt(n_f n_i),
             S_fi = delta_fi - 2 pi i sqrt(rho_f rho_i) t_fi   for t_fi at the momenta of the energy.

         For f = i the subtraction contains the part without an interaction, (z - E_i), and the remaining term from the exchange of nucleons.

packets  with |Phi_c> = int d^3q/(2 pi)^3 G_c(q) |c, q> and eta_c(E) = sqrt(rho_c(E)) G_c(q_c(E)),

             S_fi(E) = [2 pi eta_f(E)^* eta_i(E)]^-1 int dt exp(i E t) <Phi_f| exp(-i H t) |Phi_i>.

The normalization of the packets was checked with reports/dd_inelastic/packet_check.py for two coupled channels.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Packet:
    """The S-wave packet u(r)/r with u(r) = exp(-(r - r_0)^2/(2 width^2)) exp(-+ i k r), with the upper sign for the incoming one."""
    r_0: float          # distance of the clusters in fm
    width: float        # fm
    k: float            # fm^-1
    incoming: bool = True

    def __post_init__(self):
        if min(self.r_0, self.width, self.k) <= 0:
            raise ValueError(f"invalid packet {self}")


def amplitude(times, C, E_f, E_i, z):
    """T_fi(z) in MeV from the correlators C[t, f, i] up to the last time, for arrays of the energies E_f and E_i. The part of the integral after the last time is set to zero for the connected correlator only."""
    raise NotImplementedError("plan, section RESOS")


def on_shell(p, T, final_shells, initial_shells, channels, z, degree):
    """t_fi(z) in MeV fm^3 at the momenta of the energy z from the amplitudes at the momenta of the box, with the given degree of the interpolation."""
    raise NotImplementedError("plan, section RESOS")


def s_matrix(p, t, channels, z):
    """S_fi from the amplitudes at the momenta of the energy."""
    raise NotImplementedError("plan, section Normalization")


def inclusive_breakup(p, T, energies, shell, E, eps):
    """Probability of the breakup, 4 pi^2 rho_i (L a)^3/n_i sum_f |T_fi|^2 delta_eps(E - E_f), for the states of the channel dpn."""
    raise NotImplementedError("plan, section Breakup")


def packet_weights(p, channel, packet, channel_shells):
    """The coefficients g of the packet in the states of the shells, and eta_c as a function of the energy."""
    raise NotImplementedError("plan, section Packets")


def packet_s_matrix(times, C, weights_f, weights_i, eta_f, eta_i, E, window=None):
    """S_fi(E) from the correlators of the shells. window is the last time that is used, and None is the end of the correlator."""
    raise NotImplementedError("plan, section Packets")


def channel_probability(C, weights_i):
    """P_f(t) = sum_f |sum_i C_fi(t) g_i|^2/<Phi_i|Phi_i>, where f runs over all shells of the final channel."""
    raise NotImplementedError("plan, section Packets")


def image_time(p, channel, packet):
    """The first time in MeV^-1 at which the fastest part of the packet (95 percent of its norm) reaches the distance L a/2 after the collision, from the measured velocities."""
    raise NotImplementedError("plan, section Packets")
