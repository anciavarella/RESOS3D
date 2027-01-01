"""Rearrangement dd -> tp of two deuterons with S = 0 from exact correlators in larger boxes (rlm3d/dd_wedge_singlet.py).

    python scripts/measure_dd_singlet.py shells A_FM L [--t-max T] [--deuterons N] [--low E] [--high E]
    python scripts/measure_dd_singlet.py packet A_FM L E

shells   computes the recursions of the first N shells of two deuterons and of all shells of tp with energies between low and high as initial states, saves them in data/explore_dd_singlet_a<a>_L<L>_<channel><n>.npz, and appends the S matrix at
         the momentum of the complex energy to data/explore_dd_singlet_momentum.csv
packet   saves the correlators of one packet in each channel in data/explore_dd_singlet_a<a>_L<L>_packet<E>.npz, and appends the S matrix for energies in their support to data/explore_dd_singlet_packets.csv

With the matrix t(z) of the amplitudes of the channels dd and tp at z = E + i epsilon, the matrix kappa(z) = t(z)^-1 - i pi rho(z) is real and symmetric for real z below the breakup. The S matrix at the real energy is
S = 1 - 2 pi i rho^(1/2) (kappa + i pi rho)^-1 rho^(1/2) with rho at the real energy E. Unitarity below the breakup requires that the sums of |S_fi|^2 over f are 1 (columns sum_dd and sum_tp for the two initial states).

The packets are those of separated_packet in measure_dd_large.py. The window of an element is the mean of those of its two channels, multiplied by the column fraction. S_free is given for the elements that are diagonal in the channel."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]

from measure_dd_large import free_correlator, packet_integrals, separated_packet  # noqa: E402
from rlm3d.dd_amplitudes import Packet, on_shell, packet_weights, spectral_amplitude  # noqa: E402
from rlm3d.dd_channels import density_of_states, scattering_params  # noqa: E402
from rlm3d.dd_cubic import deuteron_energy  # noqa: E402
from rlm3d.dd_exact import Recursion  # noqa: E402
from rlm3d.dd_wedge import _dot  # noqa: E402
from rlm3d.dd_wedge_singlet import SingletWedge  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402

DATA, CHANNELS = ROOT/"data", ("dd0", "tp")
ENERGIES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)


def recursion(W, start, duals, count, t_max, tol=1e-5):
    """The recursion with the overlaps with the first count shells of dd0 and with the states whose dual arrays are given."""
    keep = W.overlaps
    W.overlaps = lambda v, breakup: np.concatenate([keep(v, count) if count else np.zeros(0), [_dot(f, v, W.weight) for f in duals]])
    try:
        return W.recursion(start, t_max, tol, breakup=False)
    finally:
        W.overlaps = keep


def unitary_form(t, rho_z, rho):
    """kappa(z) and the S matrix at the real energy from the matrix of the amplitudes at z."""
    kappa = np.linalg.inv(t) - 1j*np.pi*np.diag(rho_z)
    root = np.sqrt(rho)
    return kappa, np.eye(len(rho)) - 2j*np.pi*root[:, None]*np.linalg.inv(kappa + 1j*np.pi*np.diag(rho))*root[None, :]


def momentum_rows(p, recursions, selected, threshold, degrees=(0, 1, 2), eps_values=(0.5, 1.0, 2.0)):
    """Rows with S_0 for the recursions of all selected shells. selected contains the lists of the shells of dd0 and tp, and the recursions and their overlaps have the same order."""
    number = [len(x) for x in selected]
    energies = np.array([s.energy for x in selected for s in x])
    part = (slice(0, number[0]), slice(number[0], sum(number)))
    rows = []
    for E in ENERGIES:
        if E > min(x[-1].energy for x in selected) or E < selected[1][0].energy:
            continue
        for eps in eps_values:
            z = E + 1j*eps
            T = np.array([spectral_amplitude(r, energies, energies[i], z, 1.0*(np.arange(len(energies)) == i), threshold)[0] for i, r in enumerate(recursions)]).T
            rho_z, rho = (np.array([density_of_states(p, c, x)[0] for c in CHANNELS]) for x in (z, E))
            for degree in degrees:
                try:
                    t = np.array([[on_shell(p, T[part[f], part[i]], selected[f], selected[i], None, z, degree) for i in range(2)] for f in range(2)])
                except ValueError:                  # not enough shells for the degree
                    continue
                kappa, S = unitary_form(t, rho_z, rho.real)
                rows.append(dict(E=E, degree=degree, eps=eps, S_dd_dd=complex(S[0, 0]), S_tp_dd=complex(S[1, 0]), S_dd_tp=complex(S[0, 1]), S_tp_tp=complex(S[1, 1]), sum_dd=float(np.sum(np.abs(S[:, 0])**2)), sum_tp=float(np.sum(np.abs(S[:, 1])**2)),
                                 kappa_dd=complex(kappa[0, 0]), kappa_dt=complex(kappa[0, 1]), kappa_tt=complex(kappa[1, 1])))
    return rows


def run_shells(a, L, t_max, count, low, high):
    p = scattering_params(a, L, 0)
    W = SingletWedge(p, np.float32)
    selected = [W.shells[:count], [s for s in W.triton_shells if low <= s.energy <= high]]
    print(f"a {a:g} L {L} shells of tp", [(s.q, round(s.energy, 2)) for s in selected[1]], flush=True)
    name = lambda c, n: DATA/f"explore_dd_singlet_a{a:g}_L{L}_{c}{n}.npz"
    jobs = [("dd", n) for n in range(count)] + [("tp", n) for n in range(len(selected[1]))]
    duals = None
    for c, n in jobs:
        s, start = selected[c == "tp"][n], time.time()
        if name(c, n).exists():
            print(name(c, n).name, "exists")
            continue
        if duals is None:
            duals = [W.dual(W.triton(x)) for x in selected[1]]
        r = recursion(W, W.state(np.eye(len(W.shells))[n]) if c == "dd" else W.triton(s), duals, count, t_max)
        save_new(name(c, n), a=a, L=L, channel=c, shell=n, q=str(s.q), t_max=t_max, norm=r.norm, alpha=r.alpha, beta=r.beta, overlaps=r.overlaps.astype(np.float32), dd=count, d_3=p.d_3,
                 energies=[x.energy for y in selected for x in y], shells=[str(x.q) for y in selected for x in y], threshold=2*deuteron_energy(p), seconds=time.time() - start)
        print(f"a {a:g} L {L} {c} {s.q} E {s.energy:.3f} steps {len(r.alpha)} seconds {time.time() - start:.0f}", flush=True)
    files = [np.load(name(c, n)) for c, n in jobs]
    if any(list(f["shells"]) != [str(x.q) for y in selected for x in y] for f in files):
        raise ValueError("the files were computed with different sets of shells")
    recursions = [Recursion(float(f["norm"]), f["alpha"], f["beta"], f["overlaps"].astype(float)) for f in files]
    table = ResultsFile(DATA/"explore_dd_singlet_momentum.csv", ("a", "L", "dd", "tp", "E", "degree", "eps"))
    for row in momentum_rows(p, recursions, selected, 2*deuteron_energy(p)):
        row = dict(a=a, L=L, dd=count, tp=len(selected[1])) | row
        if not table.has(row):
            table.append(row)
        if row["degree"] == 1:
            print(f"a {a:g} L {L} E {row['E']:.2f} eps {row['eps']:g} |S|^2 dd-dd {abs(row['S_dd_dd'])**2:.3f} dd-tp {abs(row['S_tp_dd'])**2:.3f} tp-tp {abs(row['S_tp_tp'])**2:.3f} sums {row['sum_dd']:.3f} {row['sum_tp']:.3f}")


def run_packet(a, L, E):
    path, start = DATA/f"explore_dd_singlet_a{a:g}_L{L}_packet{E:g}.npz", time.time()
    if path.exists():
        print(path.name, "exists")
        return
    p = scattering_params(a, L, 0)
    W = SingletWedge(p, np.float32)
    shells, packets, weights = (W.shells, W.triton_shells), [], []
    for c, s in zip(CHANNELS, shells):
        best = separated_packet(p, E, s, c)
        if best is None:
            print("closed")
            return
        packets.append(best)
        weights.append([packet_weights(p, c, Packet(best[0].r_0, best[0].width, best[0].k, x), s) for x in (True, False)])
        print(f"a {a:g} L {L} {c} r_0 {best[0].r_0:.1f} width {best[0].width:.1f} window {best[1]:.2f} early {best[2]:.2f} seconds {time.time() - start:.0f}", flush=True)
    scale, parts = [np.sqrt(np.sum(np.abs(w[0][0])**2)) for w in weights], []
    for x in (weights[0][0][0].real, weights[0][0][0].imag):
        parts.append(W.state(x/scale[0]))
    for x in (weights[1][0][0].real, weights[1][0][0].imag):
        y = np.zeros(W.shape, W.dtype)
        for w, s in zip(x/scale[1], W.triton_shells):
            if abs(w) > 1e-4:
                y += W.dtype(w)*W.triton(s)
        parts.append(y)
    t = np.linspace(0, 1.25*max(x[1] for x in packets), 1001)
    duals = [W.dual(x) for x in parts]
    C = np.empty((len(t), 4, 4), complex)
    for i in range(4):
        r = recursion(W, parts[i], duals, 0, t[-1])
        C[:, :, i] = r.correlator(t)*np.exp(2j*deuteron_energy(p)*t)[:, None]
        print(f"a {a:g} L {L} part {i} steps {len(r.alpha)} seconds {time.time() - start:.0f}", flush=True)
    # the final packet is the complex conjugate of the initial one, so that <f| has the coefficients of the initial packet
    u = np.zeros((4, 2), complex)
    for c in range(2):
        u[2*c, c], u[2*c + 1, c] = scale[c], 1j*scale[c]
    C = np.einsum("fa,tfi,ib->tab", u, C, u)
    free = [free_correlator(s, w[0][0], w[1][0], t) for s, w in zip(shells, weights)]
    windows = np.array([x[1] for x in packets])
    save_new(path, a=a, L=L, E=E, r_0=[x[0].r_0 for x in packets], width=[x[0].width for x in packets], k=[x[0].k for x in packets], window=windows, early=[x[2] for x in packets], times=t, C=C, C_free=np.array(free).T, d_3=p.d_3, seconds=time.time() - start)
    table = ResultsFile(DATA/"explore_dd_singlet_packets.csv", ("a", "L", "E_packet", "E", "fraction"))
    eta = [[w[1] for w in x] for x in weights]
    peak = [abs(x[0](E)) for x in eta]
    for x in E*np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]):
        if any(not np.isfinite(density_of_states(p, c, x)[0]) or abs(eta[i][0](x)) < 0.5*peak[i] for i, c in enumerate(CHANNELS)):
            continue
        for fraction in (0.75, 1.0, 1.25):
            S, S_free = np.empty((2, 2), complex), np.empty(2, complex)
            for f in range(2):
                for i in range(2):
                    n = min(int(np.searchsorted(t, fraction*(windows[f] + windows[i])/2)) + 1, len(t))
                    S[f, i], y = packet_integrals(x, t[:n], C[:n, f, i], free[i][:n], 2*np.pi*np.conj(eta[f][1](x))*eta[i][0](x))
                    if f == i:
                        S_free[i] = y
            row = dict(a=a, L=L, E_packet=E, E=float(np.round(x, 6)), fraction=fraction, S_dd_dd=complex(S[0, 0]), S_tp_dd=complex(S[1, 0]), S_dd_tp=complex(S[0, 1]), S_tp_tp=complex(S[1, 1]), free_dd=complex(S_free[0]), free_tp=complex(S_free[1]),
                       sum_dd=float(np.sum(np.abs(S[:, 0])**2)), sum_tp=float(np.sum(np.abs(S[:, 1])**2)), early_dd=packets[0][2], early_tp=packets[1][2])
            table.append(row)
            if fraction >= 1:
                print(f"a {a:g} L {L} packet {E:g} E {x:.2f} x{fraction} |S|^2 dd-dd {abs(S[0, 0])**2:.3f} dd-tp {abs(S[1, 0])**2:.3f} {abs(S[0, 1])**2:.3f} tp-tp {abs(S[1, 1])**2:.3f} sums {row['sum_dd']:.3f} {row['sum_tp']:.3f} free {abs(S_free[0]-1):.2f} {abs(S_free[1]-1):.2f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("shells", "packet"))
    parser.add_argument("a", type=float)
    parser.add_argument("L", type=int)
    parser.add_argument("E", type=float, nargs="?")
    parser.add_argument("--t-max", type=float, default=10.0)
    parser.add_argument("--deuterons", type=int, default=6)
    parser.add_argument("--low", type=float, default=-1.5)
    parser.add_argument("--high", type=float, default=3.0)
    args = parser.parse_args()
    if args.part == "shells":
        run_shells(args.a, args.L, args.t_max, args.deuterons, args.low, args.high)
    else:
        run_packet(args.a, args.L, args.E)
