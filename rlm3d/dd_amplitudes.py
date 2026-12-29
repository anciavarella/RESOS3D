"""Inelastic amplitudes of two deuterons from the correlators C_fi(t) with RESOS and with packets (DD_SCATTERING_PLAN.md).

All energies are relative to the threshold of two deuterons, and C contains the phase exp(2 i E_d t). The states f and i have the norm 1, the energies E_f and E_i, and n_f and n_i momenta in their shells.

RESOS    with G_fi(z) = -i int_0^inf dt exp(i z t) C_fi(t) and z = E + i epsilon,

             T_fi(z) = (z - E_f)(z - E_i) G_fi(z) - (z - E_f) <f|i>,    t_fi = (L a)^3 T_fi/sqrt(n_f n_i),
             S_fi = delta_fi - 2 pi i sqrt(rho_f rho_i) t_fi   for t_fi at the momenta of the energy.

         For f = i the subtraction contains the part without an interaction, (z - E_i), and the remaining term from the exchange of nucleons.

packets  with |Phi_c> = int d^3q/(2 pi)^3 G_c(q) |c, q> and eta_c(E) = sqrt(rho_c(E)) G_c(q_c(E)),

             S_fi(E) = [2 pi eta_f(E)^* eta_i(E)]^-1 int dt exp(i E t) <Phi_f| exp(-i H t) |Phi_i>.

The normalization of the packets was checked with reports/dd_inelastic/packet_check.py for two coupled channels.

The connected correlator is C_fi(t) - delta_fi exp(-i E_i t). It is set to zero after the last time, and the other terms are integrated exactly. For shells with the energies of the box the momentum q_c(z) of the energy z is the point where the
energy of the shell is equal to z. Therefore, the interpolation in the variables E_f and E_i is evaluated at z for both of them.
"""
from dataclasses import dataclass

import numpy as np

from .dd_channels import density_of_states, dispersion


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


def integration_weights(times):
    """Weights of the integral over uniform times from the first to the last one, with the end corrections of Gregory of the third order."""
    n, h = len(times), times[1] - times[0]
    w = np.ones(n)
    if n >= 8:
        end = np.array([9/24, 28/24, 23/24])
        w[:3], w[-3:] = end, end[::-1]
    else:
        w[[0, -1]] = 0.5
    return w*h


def amplitude(times, C, E_f, E_i, z, same=None, zero=False):
    """T_fi(z) in MeV from the correlators C[t, f, i] up to the last time, for arrays of the energies E_f and E_i. The part of the integral after the last time is set to zero for the connected correlator only.

    same[f, i] is the overlap of f and i without an interaction and an exchange of nucleons, which evolves with the energy E_f. It is one if f and i are the same state, and the default is that their energies are equal. With zero the connected correlator is set to zero at all times. The result has the indices [z, f, i]."""
    times, C, z = np.asarray(times, float), np.asarray(C), np.atleast_1d(np.asarray(z, complex))
    E_f, E_i = np.asarray(E_f, float), np.asarray(E_i, float)
    same = np.equal.outer(E_f, E_i)*1.0 if same is None else np.asarray(same, float)
    a, b = z[:, None, None] - E_f[None, :, None], z[:, None, None] - E_i[None, None, :]
    out = -a*(C[0] - same)
    if not zero:
        connected = C - np.exp(-1j*np.multiply.outer(times, E_f))[:, :, None]*same
        kernel = np.exp(1j*np.outer(z, times))*integration_weights(times)
        out = out - 1j*a*b*np.tensordot(kernel, connected, axes=(1, 0))
    return out


def spectral_amplitude(recursion, E_f, E_i, z, same, threshold, t_max=np.inf):
    """The same for one initial state from the Recursion of dd_exact.py, without an error of the integration. threshold is 2 E_d in MeV, and the result has the indices [z, f]."""
    E, w = recursion.spectral()
    z = np.atleast_1d(np.asarray(z, complex))
    cut = (lambda x: 1.0) if np.isinf(t_max) else (lambda x: 1 - np.exp(1j*x*t_max))
    d = z[:, None] - (E - threshold)
    G = (cut(d)/d) @ w.T
    a, b = z[:, None] - np.asarray(E_f), (z - E_i)[:, None]
    return a*b*(G - same*cut(b)/b) - a*(w.sum(axis=1) - same)


def interpolation(energies, z, degree):
    """Weights of the shells for the value at z of the polynomial through the degree + 1 shells with the energies closest to Re z.

    Different shells can have nearly equal energies, for example (0, 1, 1) and (0, 0, 2) for L = 4. A shell that is closer than 0.3 times the mean distance of the energies to a selected one is not used."""
    x, use = np.asarray(energies, float), []
    gap = 0.3*(x.max() - x.min())/max(len(x) - 1, 1)
    for i in np.argsort(np.abs(x - np.real(z)), kind="stable"):
        if len(use) <= degree and all(abs(x[i] - x[j]) > gap for j in use):
            use.append(i)
    if len(use) <= degree:
        raise ValueError("the degree requires more shells")
    w = np.zeros(len(x), complex)
    for i in use:
        w[i] = np.prod([(z - x[j])/(x[i] - x[j]) for j in use if j != i])
    return w


def on_shell(p, T, final_shells, initial_shells, channels, z, degree):
    """t_fi(z) in MeV fm^3 at the momenta of the energy z from the amplitudes at the momenta of the box, with the given degree of the interpolation."""
    t = np.asarray(T)*(p.L*p.a)**3/np.sqrt(np.outer([x.n for x in final_shells], [x.n for x in initial_shells]))
    f, i = (interpolation([x.energy for x in s], z, degree) for s in (final_shells, initial_shells))
    return f @ t @ i


def s_matrix(p, t, channels, z):
    """S_fi from the amplitudes at the momenta of the energy."""
    rho = np.sqrt([density_of_states(p, c, z)[0] for c in channels])
    return np.eye(len(channels)) - 2j*np.pi*rho[:, None]*np.asarray(t)*rho[None, :]


def inclusive_breakup(p, T, energies, shell, E, eps):
    """Probability of the breakup, 4 pi^2 rho_i (L a)^3/n_i sum_f |T_fi|^2 delta_eps(E - E_f), for the states of the channel dpn."""
    x = E - np.asarray(energies)
    rho = density_of_states(p, "dd", E)[0].real
    return float(4*np.pi**2*rho*(p.L*p.a)**3/shell.n*np.sum(np.abs(T)**2*eps/np.pi/(x**2 + eps**2)))


def packet_function(packet, q):
    """G(q) = 4 pi int r dr [sin(q r)/(q r)] u(r) for an array of real momenta q in fm^-1."""
    r = np.linspace(1e-3, packet.r_0 + 8*packet.width, 4001)
    u = np.exp(-(r - packet.r_0)**2/(2*packet.width**2) + (-1j if packet.incoming else 1j)*packet.k*r)
    q = np.asarray(q, float)
    return 4*np.pi*np.trapezoid(np.sinc(q[..., None]*r/np.pi)*r*u, r, axis=-1)


def packet_weights(p, channel, packet, channel_shells):
    """The coefficients g of the packet in the states of the shells, and eta_c as a function of the energy."""
    n = np.array([x.n for x in channel_shells])
    q = 2*np.pi/(p.L*p.a)*np.sqrt([sum(k*k for k in x.q) for x in channel_shells])

    def eta(E):
        rho, k = density_of_states(p, channel, E)
        return np.sqrt(rho.real)*packet_function(packet, k.real) if np.isfinite(rho) else complex(np.nan)
    return np.sqrt(n)*packet_function(packet, q)/(p.L*p.a)**1.5, eta


def packet_s_matrix(times, C, weights_f, weights_i, eta_f, eta_i, E, window=None):
    """S_fi(E) from the correlators of the shells. window is the last time that is used, and None is the end of the correlator."""
    times = np.asarray(times, float)
    n = len(times) if window is None else int(np.sum(times <= window + 1e-9))
    c = np.einsum("f,tfi,i->t", weights_f.conj(), C[:n], weights_i, optimize=True)
    return np.sum(integration_weights(times[:n])*np.exp(1j*E*times[:n])*c)/(2*np.pi*np.conj(eta_f(E))*eta_i(E))


def packet_early_part(times, C, weights_f, weights_i, eta_f, eta_i, E):
    """The contribution of the times before zero to packet_s_matrix, from C_fi(-t) = C_fi(t)^*, up to the last time."""
    times = np.asarray(times, float)
    c = np.einsum("f,tfi,i->t", weights_f.conj(), np.conj(C), weights_i, optimize=True)
    return np.sum(integration_weights(times)*np.exp(-1j*E*times)*c)/(2*np.pi*np.conj(eta_f(E))*eta_i(E))


def channel_probability(C, weights_i):
    """P_f(t) = sum_f |sum_i C_fi(t) g_i|^2/<Phi_i|Phi_i>, where f runs over all shells of the final channel."""
    return np.sum(np.abs(np.asarray(C) @ weights_i)**2, axis=1)/np.sum(np.abs(weights_i)**2)


def image_time(p, channel, packet):
    """The first time in MeV^-1 at which the fastest part of the packet (95 percent of its norm) reaches the distance L a/2 after the collision, from the measured velocities."""
    q = np.linspace(0, np.pi/p.a, 801)
    norm = np.cumsum(q**2*np.abs(packet_function(packet, q))**2)
    slope = dispersion(p, channel, q)[1].real
    return float((packet.r_0 + p.L*p.a/2)/slope[:np.searchsorted(norm, 0.95*norm[-1]) + 1].max())
