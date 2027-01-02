"""Error of the pair operators with the rank 2 for the breakup in boxes with up to L = 8 (rlm3d/pair_large.py), compared with the exact evolution (rlm3d/dd_wedge.py).

    python scripts/measure_dd_pair_large.py A_FM L --dt DT --t-max T [--every N] [--initial N] [--fields none second both]

For the first N shells of two deuterons as the initial state the inelastic probability of the box and the elastic amplitude are computed at the energy of the shell with the connected correlators up to the time T. The table
data/explore_dd_pair_large.csv contains for each epsilon and T

P_exact, P           sum over the states of dpn of |T_fi|^2 delta_eps(E - E_f) times 4 pi^2 rho (L a)^3/n, for the exact correlators and those of the truncation (a real energy above the top of the band has no value)
P_zero               the same with the connected correlators set to zero at all times
error_elastic        |T_ii - T_ii(exact)|/|T_ii(exact)|
error_C              the norm of the error of the correlators with all final states at the time T, divided by the norm of the exact connected correlators
quadrature           relative error of P from the integration over the discrete times, measured with the exact correlators

The first shell has the energy 0 and no density of states. Its P is given without the factor rho, and only the ratio to P_exact is used."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from rlm3d.dd_amplitudes import amplitude, spectral_amplitude  # noqa: E402
from rlm3d.dd_channels import density_of_states, scattering_params  # noqa: E402
from rlm3d.dd_cubic import deuteron_energy  # noqa: E402
from rlm3d.dd_wedge import Wedge  # noqa: E402
from rlm3d.io import ResultsFile  # noqa: E402
from rlm3d.pair_large import LargePairs  # noqa: E402

EPSILONS, TIMES = (0.5, 1.0, 2.0, 4.0, 10.0, 20.0), (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0)


def main(a, L, dt, t_max, every, count, fields):
    p, start = scattering_params(a, L, 2), time.time()
    W, threshold = Wedge(p, np.float32), 2*deuteron_energy(p)
    n_steps = int(round(t_max/dt/every))*every
    times = dt*every*np.arange(n_steps//every + 1)
    phase = np.exp(1j*threshold*times)[:, None]
    exact = [W.recursion(W.state(np.eye(len(W.shells))[n]), t_max, 1e-5) for n in range(count)]
    print(f"a {a:g} L {L} exact seconds {time.time() - start:.0f}", flush=True)
    table = ResultsFile(ROOT/"data"/"explore_dd_pair_large.csv", ("a", "L", "field", "dt", "every", "shell", "eps", "T"))
    for field in fields:
        P = LargePairs(p, dt, field)
        energies, n_dd = P.energies(), len(W.shells)
        C = P.correlators(list(range(count)), n_steps, every)*phase[:, :, None]
        print(f"a {a:g} L {L} {field} seconds {time.time() - start:.0f}", flush=True)
        for n in range(count):
            s, same = W.shells[n], 1.0*(np.arange(len(energies)) == n)
            C0 = exact[n].correlator(times)*phase
            sign = np.sign((C[0, n, n]*C0[0, n].conj()).real)
            free = np.exp(-1j*np.outer(times, energies))*same
            z = s.energy + 1j*np.array(EPSILONS)
            rho = density_of_states(p, "dd", s.energy)[0].real
            f = 4*np.pi**2*(rho if np.isfinite(rho) else 1)*(L*a)**3/s.n
            delta = np.array(EPSILONS)[:, None]/np.pi/np.abs(z[:, None] - energies[n_dd:])**2
            probability = lambda A: f*np.sum(np.abs(A[:, n_dd:])**2*delta, axis=1)
            zero = probability(spectral_amplitude(exact[n], energies, s.energy, z, same, threshold, 0.0))
            for T in TIMES:
                k = int(round(T/dt/every))
                if k >= len(times):
                    break
                A0 = spectral_amplitude(exact[n], energies, s.energy, z, same, threshold, times[k])
                A, B = (amplitude(times[:k + 1], x[:k + 1, :, None], energies, [s.energy], z, same[:, None])[:, :, 0] for x in (sign*C[:, :, n], C0))
                p0, p1, p2 = probability(A0), probability(A), probability(B)
                error = np.linalg.norm(sign*C[k, :, n] - C0[k])/np.linalg.norm(C0[k] - free[k])
                for i, eps in enumerate(EPSILONS):
                    row = dict(a=a, L=L, field=field, dt=dt, every=every, shell=n, E=s.energy, eps=eps, T=T, P_exact=p0[i], P=p1[i], P_zero=zero[i], error_elastic=abs(A[i, n] - A0[i, n])/abs(A0[i, n]), error_C=error, quadrature=abs(p2[i]/p0[i] - 1))
                    if not table.has(row):
                        table.append(row)
    print(f"a {a:g} L {L} finished seconds {time.time() - start:.0f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=float)
    parser.add_argument("L", type=int)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--t-max", type=float, required=True)
    parser.add_argument("--every", type=int, default=2)
    parser.add_argument("--initial", type=int, default=3)
    parser.add_argument("--fields", nargs="+", default=["none", "second", "both"])
    args = parser.parse_args()
    main(args.a, args.L, args.dt, args.t_max, args.every, args.initial, args.fields)
