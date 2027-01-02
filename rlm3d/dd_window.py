"""Both estimators of the inelastic scattering of two deuterons applied to stored correlators, for the tables of scripts/measure_dd_inelastic.py (DD_SCATTERING_PLAN.md).

The correlators are given by an object with the attributes

final       list of (channel, key, number of momenta, energy) with the energy relative to 2 E_d
initial     the same for the initial states
same        same[f, i] is one if f and i are the same state. For the local pairs it is the known overlap of the two pairs without an exchange of nucleons, which is also not zero for the states of dpn
amplitude(z, t_max, zero)   T_fi(z) as [z, f, i], with the connected correlator set to zero after t_max
values(times)               C[t, f, i] with the phase exp(2 i E_d t)

The weights of the interpolation of resos_rows increase as (epsilon/distance of the shells)^degree for both indices, so that an amplitude that is not a polynomial is not obtained for a large epsilon. The degree 0 is the amplitude of the shells
with the energies closest to E, which does not increase the errors of the correlators and does not contain the dependence on the momenta.

For S = 2 the initial states are the shells of dd, and the final ones those of dd and the states of dpn. For S = 0 both lists contain the shells of dd0 and tp.
"""
from functools import lru_cache

import numpy as np

from .dd_amplitudes import (Packet, amplitude, channel_probability, image_time, inclusive_breakup, interpolation, packet_early_part, packet_s_matrix, packet_weights,
                            spectral_amplitude)
from .dd_channels import Shell, density_of_states, dispersion, shells
from .dd_exact import Recursion

ENERGIES, EPSILONS, TIMES, DEGREES = (1.0, 3.0, 5.0, 10.0, 20.0), (2.0, 4.0, 10.0, 20.0), (0.2, 0.4, 1.0, np.inf), (0, 1, 2, 3)


class Spectral:
    """Correlators from the recursions of dd_exact.py."""

    def __init__(self, recursions, final, initial, threshold):
        self.recursions, self.final, self.initial, self.threshold = recursions, final, initial, threshold
        self.same = np.array([[1.0*(f[:2] == i[:2]) for i in initial] for f in final])

    def amplitude(self, z, t_max=np.inf, zero=False):
        E = np.array([x[3] for x in self.final])
        if zero:
            t_max = 0.0
        return np.stack([spectral_amplitude(r, E, i[3], z, self.same[:, n], self.threshold, t_max) for n, (r, i) in enumerate(zip(self.recursions, self.initial))], axis=2)

    def values(self, times):
        return np.stack([r.correlator(times) for r in self.recursions], axis=2)*np.exp(1j*self.threshold*np.asarray(times))[:, None, None]


class Sampled:
    """Correlators at uniform times, with the phase of the threshold included in C."""

    def __init__(self, times, C, final, initial, same=None):
        self.times, self.C, self.final, self.initial = np.asarray(times), np.asarray(C), final, initial
        self.same = same if same is not None else np.array([[1.0*(f[:2] == i[:2]) for i in initial] for f in final])

    def amplitude(self, z, t_max=np.inf, zero=False):
        n = int(np.sum(self.times <= t_max + 1e-9))
        return amplitude(self.times[:n], self.C[:n], [x[3] for x in self.final], [x[3] for x in self.initial], z, self.same, zero)

    def values(self, times):
        n = np.rint(np.asarray(times)/(self.times[1] - self.times[0])).astype(int)
        return self.C[n]


def state_list(p, channel):
    """The entries (channel, key, number of momenta, energy) of the shells of a channel."""
    return [(channel, str(s.q), s.n, s.energy) for s in shells(p, channel)]


def load_exact(path):
    """The Spectral of a file of the part exact, with the initial states of the channels, and the one with the local pairs or None."""
    d = np.load(path)
    lists = {k: [(str(c), str(q), int(n), float(E)) for c, q, n, E in zip(d[k + "_channel"], d[k + "_key"], d[k + "_n"], d[k + "_energy"])] for k in ("final", "initial", "local") if k + "_channel" in d}
    out = []
    for k in ("initial", "local"):
        if k not in lists:
            out.append(None)
            continue
        r = [Recursion(float(d[f"{k}{i}_norm"]), d[f"{k}{i}_alpha"], d[f"{k}{i}_beta"], d[f"{k}{i}_overlaps"].astype(float)) for i in range(len(lists[k]))]
        out.append(Spectral(r, lists["final"], lists[k], float(d["threshold"])))
    return out


def _select(source, channel):
    f = [i for i, x in enumerate(source.final) if x[0] == channel]
    i = [i for i, x in enumerate(source.initial) if x[0] == channel]
    return f, i


def resos_rows(p, S, source, times=TIMES, energies=ENERGIES, epsilons=EPSILONS, degrees=DEGREES, initial_channels=None):
    """Rows with S_fi and the probabilities for all energies, epsilon, last times, and degrees. The time inf is the end of the correlator, and T = 0 is the form zero.

    For S = 2, S_11 is that of dd, P_elastic = 1 - |S_11|^2, and P_sum is the sum over the states of dpn, and top and T_top are the state with the largest contribution and |T_fi|^2 (L a)^3 for it.
    initial_channels are the channels of the initial states, and None are all of them. The elements for a channel without final states in the correlators are not given. For S = 0, 1 is dd0 and 2 is tp, and defect is the largest element of |S^dag S - 1|."""
    z = np.array([[E + 1j*e for e in epsilons] for E in energies])
    channels = ("dd",) if S == 2 else ("dd0", "tp")
    starts = channels if initial_channels is None else tuple(initial_channels)
    rho = {(c, x): density_of_states(p, c, x)[0] for c in channels for x in z.ravel()}
    volume, out = (p.L*p.a)**3, []
    parts = {c: _select(source, c) for c in channels + (("dpn",) if S == 2 else ())}
    for T in (0.0,) + tuple(times):
        A = source.amplitude(z.ravel(), T, zero=T == 0)
        for n, x in enumerate(z.ravel()):
            for degree in degrees:
                row = dict(E=x.real, eps=x.imag, T=T, degree=degree)
                w = {}
                try:
                    for c in channels:
                        f, i = parts[c]
                        w[c] = [interpolation([l[k][3] for k in idx], x, degree)/np.sqrt([l[k][2] for k in idx]) if idx else None for l, idx in ((source.final, f), (source.initial, i))]
                except ValueError:
                    continue
                t = np.array([[volume*w[f][0] @ A[n][np.ix_(parts[f][0], parts[i][1])] @ w[i][1] if parts[f][0] else np.nan for i in starts] for f in channels])
                r = np.sqrt(np.array([rho[c, x] for c in channels]))
                s = np.eye(len(channels))[:, :len(starts)] - 2j*np.pi*r[:, None]*t*r[None, :len(starts)]      # the first channels are the initial ones
                for a in range(len(channels)):
                    for b in range(len(starts)):
                        if parts[channels[a]][0]:
                            row[f"S{a + 1}{b + 1}"] = complex(s[a, b])
                if S == 2:
                    f = parts["dpn"][0]
                    row["P_elastic"] = 1 - abs(s[0, 0])**2
                    if f:
                        Tf, Ef = A[n][np.ix_(f, parts["dd"][1])] @ w["dd"][1], np.array([source.final[k][3] for k in f])
                        row["P_sum"] = inclusive_breakup(p, Tf, Ef, Shell((0, 0, 0), 1, 0.0), x.real, x.imag)
                        k = int(np.argmax(np.abs(Tf)**2/((x.real - Ef)**2 + x.imag**2)))
                        row["top"], row["E_top"], row["T_top"] = source.final[f[k]][1], float(Ef[k]), complex(Tf[k]*np.sqrt(volume))
                else:
                    row["P_elastic"] = 1 - abs(s[0, 0])**2
                    if not parts["tp"][0]:
                        out.append(row)
                        continue
                    row["P_transfer"] = abs(s[1, 0])**2
                    row["defect"] = float(np.abs(s.conj().T @ s - np.eye(len(starts))).max())
                out.append(row)
    return out


@lru_cache(maxsize=None)
def best_packet(p, channel, E):
    """The packet (r_0, width, k), the window in MeV^-1, and S_free with the smallest |S_free - 1| of the scan in the box, or None if the channel is closed at the energy E.

    r_0 and the width are scanned relative to the length of the box, and the window relative to r_0/v. k is the momentum of the energy E."""
    k = density_of_states(p, channel, E)[1].real
    if not np.isfinite(k):
        return None
    s, v = shells(p, channel), float(dispersion(p, channel, np.array([k]))[1][0].real)
    energy, best = np.array([x.energy for x in s]), None
    for r in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
        for w in (0.06, 0.08, 0.1, 0.125, 0.15):
            if r < 2*w:
                continue
            a, b = (Packet(r*p.L*p.a, w*p.L*p.a, k, x) for x in (True, False))
            (g, eta), (h, eta_f) = packet_weights(p, channel, a, s), packet_weights(p, channel, b, s)
            for n in (2, 2.5, 3, 3.5, 4):
                t = np.linspace(0, n*a.r_0/v, 801)
                C = np.exp(-1j*np.outer(t, energy)) @ (h.conj()*g)
                x = packet_s_matrix(t, C[:, None, None], np.ones(1), np.ones(1), eta_f, eta, E)
                if best is None or abs(x - 1) < abs(best[2] - 1):
                    best = (a, t[-1], x)
    return best


def packet_rows(p, S, source, times=TIMES, energies=ENERGIES, dt=0.01, t_end=None, initial_channels=None):
    """Rows with S_fi(E) from packets. The packets and the longest window are those of best_packet, and the shorter windows are the given times. t_end is the last time of the correlators.

    The columns S and S_div are the result without and with the division by S_free, and S_div is only given for |S_free| > 0.5. early is the contribution of the negative times, and P_f the probability of the final channel at the end of the window."""
    channels, out = (("dd",) if S == 2 else ("dd0", "tp")), []
    for E in energies:
        best = {c: best_packet(p, c, E) for c in channels}
        for ci in initial_channels or channels:
            if best[ci] is None:
                out.append(dict(E=E, T="", final="", initial=ci, status="closed"))
                continue
            for cf in channels:
                if best[cf] is None or not _select(source, cf)[0]:
                    continue
                a, b = best[ci], best[cf]
                full = max(a[1], b[1])
                f, i = _select(source, cf)[0], _select(source, ci)[1]
                everything = shells(p, ci), shells(p, cf)
                keys = [str(x.q) for x in everything[0]], [str(x.q) for x in everything[1]]
                sub_i, sub_f = [keys[0].index(source.initial[k][1]) for k in i], [keys[1].index(source.final[k][1]) for k in f]
                out_packet = Packet(b[0].r_0, b[0].width, b[0].k, False)
                (gi, ei), (gf, ef) = packet_weights(p, ci, a[0], everything[0]), packet_weights(p, cf, out_packet, everything[1])
                lost = 1 - np.sum(np.abs(gi[sub_i])**2)/np.sum(np.abs(gi)**2)
                for T in times:
                    end = full if np.isinf(T) else T
                    if t_end is not None and end > t_end + 1e-9 or not np.isinf(T) and T > full:
                        continue
                    n = max(int(round(end/dt)), 1)
                    t = np.arange(n + 1)*dt
                    C = source.values(t)[:, f][:, :, i]
                    s = packet_s_matrix(t, C, gf[sub_f], gi[sub_i], ef, ei, E)
                    early = packet_early_part(t, C, gf[sub_f], gi[sub_i], ef, ei, E)
                    free = {}
                    for c, x in best.items():
                        if x is not None:
                            q = Packet(x[0].r_0, x[0].width, x[0].k, False)
                            (g, e1), (h, e2) = packet_weights(p, c, x[0], shells(p, c)), packet_weights(p, c, q, shells(p, c))
                            known = np.array([str(y.q) in {z[1] for z in source.final if z[0] == c} for y in shells(p, c)])      # S_free contains the same shells as S
                            D = np.exp(-1j*np.outer(t, [y.energy for y in shells(p, c)])) @ (h.conj()*g*known)
                            free[c] = packet_s_matrix(t, D[:, None, None], np.ones(1), np.ones(1), e2, e1, E)
                    norm = free[ci] if ci == cf else np.sqrt(free[ci]*free[cf])
                    P = float(channel_probability(C[-1:], gi[sub_i])[0])
                    out.append(dict(E=E, T=T, final=cf, initial=ci, status="", window=t[-1], r_0=a[0].r_0, width=a[0].width, k=a[0].k, r_0f=b[0].r_0, width_f=b[0].width, k_f=b[0].k, S=complex(s), S_free=complex(norm),
                                    S_div=complex(s/norm) if abs(norm) > 0.5 else "", early=complex(early), P_f=P, omitted=float(lost), image=image_time(p, ci, a[0])))
    return out
