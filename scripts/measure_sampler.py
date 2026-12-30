"""Response from the projection with the metric of the nucleus and positions of the sampler of rlm3d/nucleus_sampler.py.

    python scripts/measure_sampler.py box NX NY NZ A [--set SET] [--samples N ...] [--seeds N] [--cache DIR]
    python scripts/measure_sampler.py helium A_FM L --q QX QY QZ [--set SET] [--samples N ...] [--seeds N]
    python scripts/measure_sampler.py nucleus A_FM L A --q QX QY QZ [--set SET] [--samples N ...] [--g G_0 G_1]
    python scripts/measure_sampler.py summary

The parts box and helium have an exact response and append to data/explore_sampler.csv. The state is the product of pair functions and determinants from the sampler alone, and no information of the exact state is used. In the box the orbitals are the four
lowest ones of the one-body Hamiltonian. For 4 and 16 nucleons one determinant is used, and for 8 and 12 nucleons on 2x2x2 sites the sums of shell. A row is one seed, i.e. one optimization and one set of positions.

error       error of the response at infinite time from the sampled matrices, in units of the largest exact value
clean       the same error for the matrices from the sum over all positions with the same state
noise       largest difference of the two responses in the same units
kept        number of eigenvalues of S that are larger than 10 times their statistical error, and total number of operators

The part nucleus is the periodic box without an exact response and appends to data/explore_sampler_nucleus.csv. The orbitals are those of Hartree-Fock with the interaction multiplied by the factor --field, and the state is the sum over all translations. The frequencies and weights of the response of P1 and of the set are
saved in data/explore_sampler_nucleus_*.npz.

spread      largest standard deviation of the response from the chains, divided by the square root of their number, in units of its largest value. The chains are independent, but the pair functions and the threshold of S are not varied
change      largest difference of the response from that of P1 for the same positions, in the same units. It is no bound of the error
strength    C(0)/A
lowest      lowest frequency in MeV and its strength divided by A, which are those of the elastic peak
recoil      kinetic energy q^2/(2 A m) of the nucleus with the momentum q in MeV. The energies of the projection are upper bounds for this momentum. Therefore, recoil - lowest is a lower bound of the energy of the state above that of the ground state, up to the statistical errors
            and the dispersion of the lattice, for a nucleus that moves with its total mass
"""
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):        # the chains are run in threads
    os.environ.setdefault(name, "1")
import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

from measure_projection import show, spectral  # noqa: E402
from measure_truncation import AVERAGES, W, Case  # noqa: E402
from rlm3d.alpha_cubic import averaged_response, potential  # noqa: E402
from rlm3d.basis import HBARC, M_N  # noqa: E402
from rlm3d.cubic import CubicParams  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.nucleus_sampler import MomentumOperators, NucleusState, PositionOperators, SampledProbe, centered, combine, pair_kinds, sample_matrices, shell, translations  # noqa: E402
from rlm3d.probe_cubic import hartree_fock, one_body  # noqa: E402

FILE, NUCLEUS = ROOT/"data/explore_sampler.csv", ROOT/"data/explore_sampler_nucleus.csv"
CHAINS = 4


def optimized(state, seed, args):
    """The chains in equilibrium for the state with the lowest energy, the energy, and its statistical error."""
    chains = state.chains(seed, CHAINS)
    state.optimize(chains, args.iterations, args.optimize, args.between)
    state.balance(chains, 500, args.between)
    return chains, *state.energy(chains, args.optimize, args.between)


def matrices(state, ops, chains, samples, args):
    """S and K, those of each part, the energy, and the rate of accepted moves."""
    parts, rate = sample_matrices(state, ops, chains, -(-samples//CHAINS), args.between)
    average = getattr(ops, "symmetrize", lambda m: m)
    fix = lambda m: (lambda S, K, E: (average(S), average(K), E))(*centered(m, ops.connected))
    each = len(parts)//CHAINS
    return fix(combine(parts)), [average(centered(p, ops.connected)[0]) for p in parts], [fix(combine(parts[i*each:(i + 1)*each])) for i in range(CHAINS)], rate


def compare(out, base, state, ops, theta, exact, clean, args):
    """Rows for all numbers of samples and seeds. exact is the pair of frequencies and weights, and clean(state) returns those of the matrices from all positions and the overlap with the exact state."""
    for seed in range(args.seeds):
        if all(out.has(base | dict(samples=n, seed=seed, eps=AVERAGES[-1])) for n in args.samples):
            continue
        state.values[:], state.weights[:] = 0, 1
        start = time.time()
        chains, E, dE = optimized(state, seed, args)
        prepare = time.time() - start
        y, overlap = (None, "") if args.no_clean else clean(state)
        for n in args.samples:
            start = time.time()
            (S, K, _), singles, _, rate = matrices(state, ops, chains, n, args)
            P = SampledProbe(S, K, singles)
            seconds, x = time.time() - start, P.response(theta)
            for eps in AVERAGES:
                e, a, b = averaged_response(*exact, W, eps), spectral(*x, eps), None if y is None else spectral(*y, eps)
                error = lambda u, v: show(np.abs(u - v).max()/e.max())
                row = base | dict(samples=n, seed=seed, eps=eps, error=error(a, e), clean="" if y is None else error(b, e), noise="" if y is None else error(a, b), E_state=round(E, 2), dE=round(dE, 2), overlap=overlap if y is None else round(overlap, 4), kept=P.rank, coefficients=len(ops.ops), accepted=round(rate, 3),
                                  prepare=round(prepare, 1), seconds=round(seconds, 1))
                if not out.has(row):
                    out.append(row)
                if eps == 10:
                    print(*(f"{k}={v}" for k, v in row.items() if k not in ("box", "g_0", "g_1")), flush=True)


def box(args):
    from rlm3d.probe_projection import OperatorVectors, ProjectedProbe, SymmetricSpace, generators
    case = Case(args.shape, args.A, 2.0, args.g, args.q, args.cache)
    X, B, n = case.X, case.box, args.A//4
    if n in (2, 3) and args.shape == [2, 2, 2]:
        phi, groups = shell(np.column_stack([np.ones(8), 1 - 2*B.x])/np.sqrt(8), n)
    else:
        phi, groups = np.linalg.eigh(B.h)[1][:, :n][None], [0]
    state = NucleusState(B.h, B.V, phi, kinds=pair_kinds(B.x)[0], groups=groups)
    ops = PositionOperators(args.set, np.abs(B.x[:, None] - B.x[None]).sum(axis=-1) <= 1)
    theta, u, space = ops.theta(case.right), np.array([[np.linalg.det(p[list(s)]) for s in X.sets] for p in phi]), SymmetricSpace(X)

    def clean(state):
        psi = np.einsum("r,ra,rb,rc,rd->abcd", state.c, u, u, u, u, optimize=True)*np.exp(X._pairs(state.logF))
        psi /= np.linalg.norm(psi)
        S, K = generators(OperatorVectors(space, psi, ops.ops).matrices())
        return ProjectedProbe(S, K["hamiltonian"]).response(theta), float(abs(np.sum(psi*case.psi)))
    out = ResultsFile(FILE, ["box", "A", "g_0", "g_1", "q", "set", "samples", "seed", "eps"])
    compare(out, dict(box="x".join(map(str, args.shape)), A=args.A, g_0=args.g[0], g_1=args.g[1], q=" ".join(f"{x:g}" for x in args.q), set=args.set, E=round(case.E, 3)), state, ops, theta, (case.e, case.w), clean, args)


def helium(args):
    from measure_response import nucleus as exact_helium
    from rlm3d.probe_projection import ProjectedProbe
    from rlm3d.projected_alpha import MomentumVectors
    X, E, f, e, w = exact_helium(args)
    c = np.array(X.p.coordinates())
    state = NucleusState(one_body(X.p), X.V, np.full((len(c), 1), len(c)**-0.5), kinds=pair_kinds(c, args.L)[0])
    ops = MomentumOperators(args.set, args.L, args.q)

    def clean(state):
        F = np.exp(state.logF)
        psi = np.einsum("i,j,k,ij,ik,jk->ijk", F[0], F[0], F[0], F, F, F, optimize=True)
        psi /= np.linalg.norm(psi)
        m = MomentumVectors(X, psi, args.q, args.set).matrices(commutator=False)
        return ProjectedProbe(m["S"], m["hamiltonian"]).response(ops.theta()), float(np.sum(psi.ravel()*f.ravel()))
    out = ResultsFile(FILE, ["box", "A", "g_0", "g_1", "q", "set", "samples", "seed", "eps"])
    compare(out, dict(box=f"periodic {args.L}", A=4, g_0=round(X.g[0], 3), g_1=round(X.g[1], 3), q=" ".join(map(str, args.q)), set=args.set, E=round(E, 3)), state, ops, ops.theta(), (e, w), clean, args)


def orbitals(h, V, x, n):
    """The Hartree-Fock orbitals with the lowest energy from oscillator functions of three widths at the origin."""
    found = []
    for b in (1.2, 1.8, 2.5):
        s = np.exp(-(x**2).sum(axis=1)/(2*b**2))
        q = np.linalg.qr(np.column_stack([s, *(x[:, i]*s for i in range(3))])[:, :n])[0]
        found.append(hartree_fock(h, V, n, q @ q.T))
    return min(found, key=lambda y: y[1])


def nucleus(args):
    p, n = CubicParams(args.a, args.L, 0.0, 0.0), args.A//4
    c, h, V = np.array(p.coordinates()), one_body(p), potential(p, args.g)
    if n != 4:
        raise ValueError("only the closed shell of 16 nucleons is implemented")
    phi, E_HF = orbitals(h, args.field*V, ((c + args.L//2) % args.L - args.L//2)*args.a, n)
    state = NucleusState(h, V, translations(phi, args.L), kinds=pair_kinds(c, args.L)[0])
    base = dict(a=args.a, L=args.L, A=args.A, g_0=args.g[0], g_1=args.g[1], q=" ".join(map(str, args.q)), field=args.field, set=args.set)
    out = ResultsFile(NUCLEUS, ["a", "L", "A", "g_0", "g_1", "q", "field", "set", "samples", "seed", "eps"])
    if all(out.has(base | dict(samples=s, seed=args.seed, eps=AVERAGES[-1])) for s in args.samples):
        return
    start = time.time()
    chains, E, dE = optimized(state, args.seed, args)
    prepare = time.time() - start
    print(f"Hartree-Fock in the field {E_HF:.1f} MeV, sampled state {E:.2f} +- {dE:.2f} MeV, {prepare:.0f} s", flush=True)
    ops = MomentumOperators(args.set, args.L, args.q)
    N = args.L**3
    for samples in args.samples:
        start = time.time()
        (S, K, E_all), singles, chain, rate = matrices(state, ops, chains, samples, args)
        seconds, found = time.time() - start, {}
        for name, size in (("P1", N), (args.set, len(ops.ops))):
            use = np.s_[:size, :size]
            P = SampledProbe(S[use], K[use], [x[use] for x in singles])
            theta = ops.theta()[:size]
            each = []
            for s, k_, _ in chain:                                      # the independent directions of all samples are used
                Q = SampledProbe.__new__(SampledProbe)
                v, U = np.linalg.eigh(P.x.T @ s[use] @ P.x.conj())
                Q.S, Q.K, Q.x, Q.hermitian, Q._levels = s[use], (k_[use] + k_[use].conj().T)/2, (P.x.conj() @ U/np.sqrt(np.maximum(v, 1e-12))).conj(), True, None
                Q.M = Q.x.conj().T @ Q.K.conj() @ Q.x
                each.append(Q.response(theta))
            found[name] = P, P.response(theta), each
        P, x, each = found[args.set]
        file = NUCLEUS.with_name(f"{NUCLEUS.stem}_a{args.a:g}_L{args.L}_A{args.A}_q{''.join(map(str, args.q))}_f{args.field:g}_{args.set}_n{samples}_s{args.seed}.npz")
        save_new(file, energies=x[0], weights=x[1], energies_P1=found["P1"][1][0], weights_P1=found["P1"][1][1], logF=state.values, orbitals=phi)
        for eps in AVERAGES:
            now, first = spectral(*x, eps), spectral(*found["P1"][1], eps)
            spread = np.std([spectral(*y, eps) for y in each], axis=0, ddof=1)/np.sqrt(CHAINS)
            row = base | dict(samples=samples, seed=args.seed, eps=eps, spread=show(spread.max()/now.max()), change=show(np.abs(now - first).max()/now.max()), strength=show(x[1].sum()/args.A), lowest=show(x[0][0]), elastic=show(x[1][0]/args.A), recoil=show(HBARC**2*np.sum((2*np.pi*np.array(args.q)/(args.L*args.a))**2)/(2*M_N*args.A)),
                              E_field=round(E_HF, 1), E_state=round(E_all, 2), dE=round(dE, 2), kept=P.rank, kept_P1=found["P1"][0].rank, coefficients=len(ops.ops), accepted=round(rate, 3),
                              prepare=round(prepare, 1), seconds=round(seconds, 1))
            out.append(row)
            print(*(f"{a}={b}" for a, b in row.items() if a not in base), flush=True)


def summary(args):
    if FILE.exists():
        with open(FILE, newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r["eps"] == "10"]
        table = {}
        for r in rows:
            table.setdefault(tuple(r[k] for k in ("box", "A", "q", "set", "samples")), []).append([float(r[k] or "nan") for k in ("error", "clean", "noise", "overlap")])
        print("box A q set samples: error, error without noise, and noise in percent at 10 MeV (means of the seeds), overlap, seeds")
        for k, v in table.items():
            m = [np.mean(x[np.isfinite(x)]) if np.isfinite(x).any() else np.nan for x in np.array(v).T]
            print(*k, ":", *(f"{100*x:.1f}" for x in m[:3]), f"{m[3]:.4f}", len(v))
    if NUCLEUS.exists():
        print(NUCLEUS.read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    p = sub.add_parser("box")
    p.add_argument("shape", type=int, nargs=3)
    p.add_argument("A", type=int)
    p.add_argument("--q", type=float, nargs=3, default=[0.0, 0.79, 0.79])
    p.add_argument("--cache")
    p = sub.add_parser("helium")
    p.add_argument("a", type=float)
    p.add_argument("L", type=int)
    p.add_argument("--q", type=int, nargs=3, default=[0, 0, 1])
    p.add_argument("--workers", type=int, default=2)
    p = sub.add_parser("nucleus")
    p.add_argument("a", type=float)
    p.add_argument("L", type=int)
    p.add_argument("A", type=int)
    p.add_argument("--q", type=int, nargs=3, default=[0, 1, 1])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--field", type=float, default=1.0)
    for name in ("box", "helium", "nucleus"):
        p = sub.choices[name]
        p.add_argument("--set", default="P2n", choices=("P1", "P2n", "P2"))
        p.add_argument("--g", type=float, nargs=2, default=[20.0, -15.654])
        p.add_argument("--samples", type=int, nargs="+", default=[10000, 100000])
        p.add_argument("--seeds", type=int, default=3)
        p.add_argument("--between", type=int, default=20)
        p.add_argument("--iterations", type=int, default=8)
        p.add_argument("--optimize", type=int, default=3000, help="configurations of each chain in one iteration of the optimization")
    for name in ("box", "helium"):
        sub.choices[name].add_argument("--no-clean", action="store_true", help="omit the sum over all positions, which takes 10 minutes for 16 nucleons")
    sub.add_parser("summary")
    args = ap.parse_args()
    dict(box=box, helium=helium, nucleus=nucleus, summary=summary)[args.part](args)
