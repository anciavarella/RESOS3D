"""Inelastic scattering of two deuterons with S = 2 from exact correlators on cubic lattices with up to 12^3 sites (rlm3d/dd_wedge.py).

    python scripts/measure_dd_large.py shells A_FM L [--first N] [--count N] [--t-max T] [--elastic]
    python scripts/measure_dd_large.py momentum A_FM L
    python scripts/measure_dd_large.py packet A_FM L E
    python scripts/measure_dd_large.py separated A_FM L E

shells    saves the recursion of each shell of dd as the initial state with the overlaps with all shells of dd in data/explore_dd_large_S2_a<a>_L<L>_shell<n>.npz, and appends the amplitudes to data/explore_dd_large_shells.csv
momentum  reads the files of the part shells and appends the amplitudes at the momentum of the complex energy to data/explore_dd_large_momentum.csv
packet    appends the S matrix from the packet with the energy E to data/explore_dd_large_packets.csv
separated  saves the correlators of the packet of separated_packet in data/explore_dd_large_S2_a<a>_L<L>_packet<E>.npz, and appends S for energies in its support and several windows to data/explore_dd_large_separated.csv

The packets of the part packet are selected with |S_free - 1| only, which can be small although the packet overlaps with the outgoing one at t = 0. Those of the part separated have in addition a small part of the integral before t = 0 and a
small dependence on the window, without an interaction.

The amplitude of a shell with the energy E_q is t(z) = (L a)^3 T_qq(z)/n at z = E_q + i epsilon, so that no interpolation in the momentum is required. The function

    kappa(z) = 1/t(z) - i pi rho(z)

is analytic at the elastic threshold, and unitarity requires that it is real for real z below the breakup. S at the real energy is 1 - 2 pi i rho(E)/(kappa + i pi rho(E)), where kappa(E) is the value of kappa(z) at this epsilon (column S_0)
or its extrapolation to epsilon = 0 with the line through epsilon and 2 epsilon (column S_1). The values of S at the complex energy z do not have to satisfy |S| = 1 and are given in the column S_z.

P_in, P_el, and P_tot are 4 pi^2 rho (L a)^3/n times the sum over the states f of dpn and of dd of |T_fi|^2 delta_eps(E - E_f), and -4 pi rho (L a)^3/n Im T_ii. For orthogonal and complete channels P_tot = P_in + P_el.
The momentum of a shell is real, and the momentum of the energy z is complex. Therefore, kappa(z) from a single shell has an error of order epsilon. In the part momentum the amplitudes between different shells are interpolated to the
momentum of z with a polynomial in the energies of the shells (on_shell in dd_amplitudes.py), and kappa(z), S_0, and S_1 are obtained from the result. The degree 0 is the closest shell.

With --elastic only the overlaps with the first 12 shells of dd are computed, which requires a third of the time for L >= 10, and P_in and P_el are empty.
The shells in the files without --elastic are complete."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from rlm3d.dd_amplitudes import Packet, integration_weights, on_shell, packet_weights, spectral_amplitude  # noqa: E402
from rlm3d.dd_channels import density_of_states, dispersion, scattering_params  # noqa: E402
from rlm3d.dd_cubic import deuteron_energy  # noqa: E402
from rlm3d.dd_exact import Recursion  # noqa: E402
from rlm3d.dd_wedge import Wedge  # noqa: E402
from rlm3d.dd_window import best_packet  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402

DATA = ROOT/"data"
EPSILONS, TIMES = (0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 20.0), (0.2, 0.4, 1.0, 2.0, 4.0, np.inf)


def s_of_kappa(kappa, rho):
    return 1 - 2j*np.pi*rho/(kappa + 1j*np.pi*rho)


def shell_rows(p, recursion, shells, n, breakup):
    """Rows for the initial shell n and all epsilon and last times. The time 0 is the form without an interaction after t = 0."""
    s, volume, threshold, elastic = shells[n], (p.L*p.a)**3, 2*deuteron_energy(p), len(breakup) == 0
    shells = shells[:recursion.overlaps.shape[1]] if elastic else shells
    energies = np.concatenate([[x.energy for x in shells], breakup])
    same = 1.0*(np.arange(len(energies)) == n)
    z = s.energy + 1j*np.array(EPSILONS)
    rho, rho_0, out = density_of_states(p, "dd", z)[0], density_of_states(p, "dd", s.energy)[0].real, []
    for T in (0.0,) + TIMES:
        A = spectral_amplitude(recursion, energies, s.energy, z, same, threshold, T)
        t = volume/s.n*A[:, n]
        kappa = 1/t - 1j*np.pi*rho
        weight = np.array(EPSILONS)[:, None]/np.pi/np.abs(z[:, None] - energies)**2*np.abs(A)**2
        for i, eps in enumerate(EPSILONS):
            row = dict(q=str(s.q), n=s.n, E=s.energy, eps=eps, T=T, t=complex(t[i]), kappa=complex(kappa[i]), rho=rho_0, S_z=complex(1 - 2j*np.pi*rho[i]*t[i]))
            row |= dict.fromkeys(("S_0", "S_1", "P_in", "P_el", "P_tot"), "")          # every row has the same columns
            if np.isfinite(rho_0):
                row["S_0"] = complex(s_of_kappa(kappa[i], rho_0))
                if 2*eps in EPSILONS:
                    row["S_1"] = complex(s_of_kappa(2*kappa[i] - kappa[EPSILONS.index(2*eps)], rho_0))
                f = 4*np.pi**2*rho_0*volume/s.n
                row |= dict(P_in=f*weight[i, len(shells):].sum() if not elastic else "", P_el=f*weight[i, :len(shells)].sum() if not elastic else "", P_tot=-f/np.pi*A[i, n].imag)
            out.append(row)
    return out


class _Shell:
    def __init__(self, energy, n):
        self.energy, self.n = float(energy), int(n)


def momentum_rows(p, recursions, energies, sizes, threshold, E_values, eps_values=(0.5, 1.0, 2.0), degrees=(0, 1, 2)):
    """Rows with kappa and S from the recursions of the first shells of dd, interpolated to the momentum of z = E + i epsilon."""
    N, rows, kappa = len(recursions), [], {}
    sh = [_Shell(*x) for x in zip(energies[:N], sizes[:N])]
    use = [Recursion(r.norm, r.alpha, r.beta, r.overlaps[:, :N]) for r in recursions]
    for E in E_values:
        rho = density_of_states(p, "dd", E)[0].real
        for degree in degrees:
            for eps in sorted(eps_values, reverse=True):
                z = E + 1j*eps
                T = np.array([spectral_amplitude(r, energies[:N], energies[i], z, 1.0*(np.arange(N) == i), threshold)[0] for i, r in enumerate(use)]).T
                k = kappa[E, degree, eps] = 1/on_shell(p, T, sh, sh, None, z, degree) - 1j*np.pi*density_of_states(p, "dd", z)[0]
                twice = kappa.get((E, degree, 2*eps))
                rows.append(dict(E=E, degree=degree, eps=eps, kappa=complex(k), rho=rho, S_0=complex(s_of_kappa(k, rho)), S_1="" if twice is None else complex(s_of_kappa(2*k - twice, rho))))
    return rows


def run_momentum(a, L):
    p, files = scattering_params(a, L, 2), []
    while (path := DATA/f"explore_dd_large_S2_a{a:g}_L{L}_shell{len(files)}.npz").exists():
        files.append(dict(np.load(path)))
    table, x = ResultsFile(DATA/"explore_dd_large_momentum.csv", ("a", "L", "shells", "E", "degree", "eps")), files[0]
    recursions = [Recursion(float(f["norm"]), f["alpha"], f["beta"], f["overlaps"].astype(float)) for f in files]
    top = x["energies"][len(files) - 1]
    values = [E for E in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0) if E <= top]
    for row in momentum_rows(p, recursions, x["energies"], x["n"], float(x["threshold"]), values):
        row = dict(a=a, L=L, shells=len(files)) | row
        if not table.has(row):
            table.append(row)
        if row["S_1"] != "":
            print(f"a {a:g} L {L} E {row['E']:.2f} degree {row['degree']} eps {row['eps']:g} |S_0| {abs(row['S_0']):.3f} |S_1| {abs(row['S_1']):.3f} kappa/(pi rho) {row['kappa']/np.pi/row['rho']:.3f}")


def run_shells(a, L, first, count, t_max, elastic):
    p = scattering_params(a, L, 2)
    W, table = Wedge(p, np.float32), ResultsFile(DATA/"explore_dd_large_shells.csv", ("a", "L", "q", "eps", "T"))
    breakup = np.zeros(0) if elastic else W.breakup_energies()
    for n in range(first, min(first + count, len(W.shells))):
        path, start = DATA/f"explore_dd_large_S2_a{a:g}_L{L}_shell{n}.npz", time.time()
        if path.exists():
            print(path.name, "exists")
            continue
        r = W.recursion(W.state(np.eye(len(W.shells))[n]), t_max, 1e-5, breakup=12 if elastic else True)
        rows = shell_rows(p, r, W.shells, n, breakup)
        save_new(path, a=a, L=L, shell=n, t_max=t_max, norm=r.norm, alpha=r.alpha, beta=r.beta, overlaps=r.overlaps[:, :len(W.shells)].astype(np.float32), energies=[x.energy for x in W.shells], n=[x.n for x in W.shells],
                 q=[str(x.q) for x in W.shells], threshold=2*deuteron_energy(p), seconds=time.time() - start)
        for row in rows:
            table.append(dict(a=a, L=L) | row | dict(steps=len(r.alpha), t_max=t_max))
        print(f"a {a:g} L {L} shell {n} {W.shells[n].q} E {W.shells[n].energy:.3f} steps {len(r.alpha)} seconds {time.time() - start:.0f}", flush=True)


def fixed_recursion(W, start, finals, t_max, tol=1e-5):
    """The recursion with the overlaps with a few stored states only."""
    keep = W.overlaps
    W.overlaps = lambda v, breakup: np.array([W.dot(f, v) for f in finals])
    try:
        return W.recursion(start, t_max, tol, breakup=False)
    finally:
        W.overlaps = keep


def packet_integrals(E, t, C, D, f):
    """S and S_free for the energy E. C and D are the correlators with and without an interaction, and f is 2 pi eta_f^* eta_i."""
    w = integration_weights(t)
    return [complex(np.sum(w*np.exp(1j*E*t)*x)/f) for x in (C, D)]


def free_correlator(shells, g, h, t):
    return np.exp(-1j*np.outer(t, [x.energy for x in shells])) @ (h.conj()*g)


def separated_packet(p, E, shells, channel="dd"):
    """The packet and the last time with the smallest sum of |S_free - 1|, of the largest part of the integral of the free correlator before t = 0, and of the change of S_free in the last fifth of the window."""
    rho, k = density_of_states(p, channel, E)
    if not np.isfinite(rho):
        return None
    k, box, best = k.real, p.L*p.a, None
    v = float(dispersion(p, channel, np.array([k]))[1][0].real)
    for r in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
        for w in (0.06, 0.08, 0.1, 0.125, 0.15, 0.175, 0.2):
            if r < 2*w:
                continue
            packet = Packet(r*box, w*box, k)
            (g, eta), (h, eta_f) = packet_weights(p, channel, packet, shells), packet_weights(p, channel, Packet(r*box, w*box, k, False), shells)
            t = np.linspace(0, 5*r*box/v, 1001)
            f = 2*np.pi*np.conj(eta_f(E))*eta(E)
            late = np.cumsum(np.exp(1j*E*t)*free_correlator(shells, g, h, t))*t[1]/f
            early = np.abs(np.cumsum(np.exp(-1j*E*t)*free_correlator(shells, g, h, -t))*t[1]/f)
            for i in (400, 500, 600, 700, 800, 900, 1000):
                score = abs(late[i] - 1) + early[:i + 1].max() + abs(late[i] - late[i*4//5])
                if best is None or score < best[0]:
                    best = (score, packet, t[i], float(early[:i + 1].max()))
    return best[1:]


def run_separated(a, L, E):
    p = scattering_params(a, L, 2)
    path = DATA/f"explore_dd_large_S2_a{a:g}_L{L}_packet{E:g}.npz"
    W, start = Wedge(p, np.float32), time.time()
    best = separated_packet(p, E, W.shells)
    if best is None or path.exists():
        print("closed" if best is None else path.name + " exists")
        return
    packet, window, early = best
    (g, eta), (h, eta_f) = (packet_weights(p, "dd", Packet(packet.r_0, packet.width, packet.k, x), W.shells) for x in (True, False))
    scale = np.sqrt(np.sum(np.abs(g)**2))
    parts = [W.state(x/scale) for x in (g.real, g.imag)]
    t = np.linspace(0, 1.25*window, 1001)
    r = [fixed_recursion(W, x.copy(), parts, t[-1]) for x in parts]
    c = [y.correlator(t)*np.exp(2j*deuteron_energy(p)*t)[:, None]*scale**2 for y in r]
    C, D = c[0][:, 0] - c[1][:, 1] + 1j*(c[0][:, 1] + c[1][:, 0]), free_correlator(W.shells, g, h, t)
    save_new(path, a=a, L=L, E=E, r_0=packet.r_0, width=packet.width, k=packet.k, window=window, times=t, C=C, C_free=D, early=early, steps=len(r[0].alpha), seconds=time.time() - start)
    table = ResultsFile(DATA/"explore_dd_large_separated.csv", ("a", "L", "E_packet", "E", "fraction"))
    peak = np.abs(eta(E))
    for x in E*np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]):
        if not np.isfinite(density_of_states(p, "dd", x)[0]) or abs(eta(x)) < 0.5*peak:
            continue
        for fraction in (0.5, 0.75, 1.0, 1.25):
            n = int(round(800*fraction)) + 1
            s, free = packet_integrals(x, t[:n], C[:n], D[:n], 2*np.pi*np.conj(eta_f(x))*eta(x))
            table.append(dict(a=a, L=L, E_packet=E, E=float(np.round(x, 6)), fraction=fraction, window=t[n - 1], r_0=packet.r_0, width=packet.width, k=packet.k, S=s, S_free=free, S_div=s/free, early=early))
            if fraction in (1.0, 1.25):
                print(f"a {a:g} L {L} packet {E:g} E {x:.2f} window {t[n - 1]:.2f} |S| {abs(s):.3f} |S_free| {abs(free):.3f} divided {abs(s/free):.3f} early {early:.2f} seconds {time.time() - start:.0f}", flush=True)


def run_packet(a, L, E):
    """S(E) from the packet of best_packet and its complex conjugate, which is the outgoing one. The two recursions start from the real and the imaginary part of the packet."""
    p = scattering_params(a, L, 2)
    table = ResultsFile(DATA/"explore_dd_large_packets.csv", ("a", "L", "E", "window"))
    best = best_packet(p, "dd", E)
    if best is None:
        print("closed")
        return
    W, start = Wedge(p, np.float32), time.time()
    packet, window, _ = best
    (g, eta), (h, eta_f) = (packet_weights(p, "dd", Packet(packet.r_0, packet.width, packet.k, x), W.shells) for x in (True, False))
    energies, scale = np.array([x.energy for x in W.shells]), np.sqrt(np.sum(np.abs(g)**2))
    parts = [W.state(x/scale) for x in (g.real, g.imag)]
    r = [fixed_recursion(W, x.copy(), parts, window) for x in parts]
    threshold = 2*deuteron_energy(p)
    for fraction in (0.25, 0.5, 0.75, 1.0):
        t = np.linspace(0, fraction*window, 801)
        c = [y.correlator(t)*np.exp(1j*threshold*t)[:, None]*scale**2 for y in r]          # <Re|, <Im| for the two initial states
        # the outgoing packet has the weights g^*, so that its bra has the weights g
        C = c[0][:, 0] - c[1][:, 1] + 1j*(c[0][:, 1] + c[1][:, 0])
        weight = integration_weights(t)
        f = 2*np.pi*np.conj(eta_f(E))*eta(E)
        s = [np.sum(weight*np.exp(1j*E*t)*x)/f for x in (C, np.exp(-1j*np.outer(t, energies)) @ (h.conj()*g))]
        early = np.sum(weight*np.exp(-1j*E*t)*(c[0][:, 0].conj() - c[1][:, 1].conj() + 1j*(c[0][:, 1].conj() + c[1][:, 0].conj())))/f
        table.append(dict(a=a, L=L, E=E, window=t[-1], fraction=fraction, r_0=packet.r_0, width=packet.width, k=packet.k, S=complex(s[0]), S_free=complex(s[1]), S_div=complex(s[0]/s[1]), early=complex(early), steps=len(r[0].alpha),
                          seconds=time.time() - start))
        print(f"a {a:g} L {L} E {E:g} window {t[-1]:.2f} |S| {abs(s[0]):.3f} |S_free| {abs(s[1]):.3f} divided {abs(s[0]/s[1]):.3f} seconds {time.time() - start:.0f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    for name in ("shells", "momentum", "packet", "separated"):
        s = sub.add_parser(name)
        s.add_argument("a", type=float)
        s.add_argument("L", type=int)
        if name in ("packet", "separated"):
            s.add_argument("E", type=float)
        elif name == "shells":
            s.add_argument("--first", type=int, default=0)
            s.add_argument("--count", type=int, default=6)
            s.add_argument("--t-max", type=float, default=8.0)
            s.add_argument("--elastic", action="store_true")
    args = ap.parse_args()
    if args.part == "packet":
        run_packet(args.a, args.L, args.E)
    elif args.part == "separated":
        run_separated(args.a, args.L, args.E)
    elif args.part == "momentum":
        run_momentum(args.a, args.L)
    else:
        run_shells(args.a, args.L, args.first, args.count, args.t_max, args.elastic)
