"""Collisions of two deuterons and of two nuclei of helium-4 with exact evolution, TDHF, and time-dependent coupled cluster (TDHF_TDCC_PLAN.md).

    python scripts/measure_collision.py exact A_FM L Q W [--t-max T] [--dt DT] [--single] [--no-structure]
    python scripts/measure_collision.py tdhf A_FM L Q W [--start determinant|minimum]
    python scripts/measure_collision.py tdcc A_FM L Q W [--form fixed|mean-field|adaptive] [--dt DT]
    python scripts/measure_collision.py pair A_FM L Q W [--rank 2|3] [--field none|second|both] [--dt-pair DT]
    python scripts/measure_collision.py alpha A_FM L Q W [--t-max T] [--forms FORM ...]
    python scripts/measure_collision.py reference A_FM L Q W [--t-max T] [--outputs N]
    python scripts/measure_collision.py numerics A_FM L Q W [--t-max T]
    python scripts/measure_collision.py summary

exact    evolves two deuterons with S = 2 and each of them alone and saves the observables in data/explore_collision_dd_a<a>_L<L>_q<Q>_W<W>_exact.npz. Unless --no-structure is given, the amplitudes T_1 to T_4 are extracted from the exact state at
         every stored time with the determinant of the largest weight, and the observables of the states with T_1 and T_2 alone are saved with the names two_* (norm of |Psi>) and left_* (left state with the exact Lambda_1 and Lambda_2)
tdhf     the same observables from TDHF. --start minimum uses the product state with the lowest energy for each deuteron
tdcc     the same observables from coupled cluster, with the names of <Psi~| O |Psi> and with two_* for the normalized state |Psi>
pair     the same observables from two separately evolved pair operators with the same packets (rlm3d/pair_collision.py), for the normalized state. The rank 2 without a field is the product of the two isolated deuterons
alpha    evolves one nucleus of helium-4 exactly, with TDHF from both initial states, and with the given forms of coupled cluster, and saves all observables in data/explore_collision_alpha_a<a>_L<L>_q<Q>_W<W>.npz. The position and the
         localization of the nucleus are the phase and the magnitude of <exp(2 pi i z/L)> for one nucleon
reference  compares the states with the exact T_1 and T_2 for three determinants, which are the one with the largest weight, that of the two isolated deuterons, and that of the natural orbitals, and appends to data/explore_collision_dd_reference.csv
numerics  repeats the exact evolution up to the last time with the step dt/2 and in single precision and appends the differences to data/explore_collision_dd_numerics.csv
summary  compares all files with the exact ones and appends to data/explore_collision_dd_error.csv. The errors are relative to the largest change due to the collision up to the same time, and those with the name global are relative to the largest change
         of the run

Q is the momentum of every nucleon in fm^-1 and W the width of the packets in fm. The last time is by default 1.25 times the time in which each nucleus moves by half of the box with the group velocity of the bound state.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlm3d.cluster_amplitudes import amplitudes, largest_determinant, left_state, natural_orbitals, removed_norms, right_state  # noqa: E402
from rlm3d.collision_box import (Box, TwoDeuterons, alpha_box, alpha_observables, alpha_packet, alpha_phase, alpha_state, centers, deuteron_bound, deuteron_box, deuteron_observables, deuteron_packet, evolve_alpha, evolve_deuteron, overlap, pair_functions, pair_states)  # noqa: E402
from rlm3d.io import ResultsFile, save_new  # noqa: E402
from rlm3d.dd_channels import scattering_params  # noqa: E402
from rlm3d.pair_collision import PairCollision  # noqa: E402
from rlm3d.tdcc import CoupledCluster, Evolution, deuteron_amplitudes  # noqa: E402
from rlm3d.tdhf import TDHF, boosted, largest_product  # noqa: E402

DATA = ROOT/"data"
KEYS = ("density", "current", "momentum", "energy", "mean", "variance", "half", "pairs", "norm", "n_bound", "two_bound")
STEPS = {4.0: 0.02, 3.0: 0.02, 2.0: 0.01}


def velocity(a, q):
    """Group velocity of the deuteron in fm MeV for the momentum q of every nucleon along z, from the bound state in a box with 24 sites along z and the energy of the pair in the other directions."""
    from scipy.optimize import brentq
    b = deuteron_box(a, 4)
    k = 2*np.pi*np.arange(24)/24
    e = 2*b.t*(1 - np.cos(k))

    def energy(K):
        pair = (2*e[:, None, None] + 2*e[None, :, None] + 2*b.t*(2 - np.cos(k) - np.cos(K - k))[None, None]).ravel()
        low = pair.min()
        return low - brentq(lambda x: b.coupling*np.mean(1/(low - x - pair)) - 1, 1e-9, 2*abs(b.coupling))
    K, d = 2*q*a, 1e-3
    return (energy(K + d) - energy(K - d))/(2*d)*a, energy(K) - energy(0)


def times(args):
    v, e = velocity(args.a, args.q)
    T = args.t_max or 1.25*args.L*args.a/2/v
    n = max(1, round(T/args.outputs/args.dt))             # steps between two stored times
    return v, e, n, np.arange(args.outputs + 1)*n*args.dt


def name(args, ending):
    return DATA/f"explore_collision_dd_a{args.a:g}_L{args.L}_q{args.q:g}_W{args.W:g}_{ending}.npz"


def start(args):
    box = deuteron_box(args.a, args.L)
    (A, part), (B, _) = (deuteron_packet(box, z, s*args.q, args.W) for z, s in zip(centers(box), (1, -1)))
    return box, A, B, part


def collect(rows, prefix=""):
    """Arrays over the times of the observables of KEYS."""
    return {prefix + k: np.array([r[k] for r in rows]) for k in KEYS if all(k in r for r in rows)}


def exact(args):
    out = name(args, "exact")
    if out.exists():
        return print("exists", out.name)
    begin = time.time()
    v, e, n, t = times(args)
    box, A, B, part = start(args)
    S, phi = TwoDeuterons(box), pair_functions(box)
    psi, norm = S.product(A, B, np.complex64 if args.single else complex)
    print(f"{out.name}: v = {v:.2f} fm MeV, energy of the motion {2*e:.2f} MeV, bound part {part:.3f}, norm {norm:.3f}, T = {t[-1]:.2f}", flush=True)
    rows, one, two, structure, both, left, det = [], [], [], [], [], [], None
    for k in range(len(t)):
        if k:
            S.evolve(psi, args.dt, n)
            A, B = (evolve_deuteron(box, M, args.dt, n) for M in (A, B))
        rows.append(S.observables(psi, phi=phi))
        for M, r in ((A, one), (B, two)):
            r.append(dict(deuteron_observables(box, M), n_bound=deuteron_bound(M, phi)))
        if args.structure:
            det, w = largest_determinant(S, psi, previous=det, starts=args.starts)
            amps = amplitudes(S, psi, det.conj())
            ket = right_state(S, amps["R"], amps["T"], psi.dtype)
            both.append(S.observables(ket, phi=phi))
            if args.L < 6:
                left.append(S.observables(ket, left_state(S, amps["L"], amps["l1"], amps["l2"], amps["T"], psi.dtype), phi if args.L < 5 else None))
            norms, ket = removed_norms(S, psi, amps, ket)
            del ket
            separate = [np.linalg.svd(M, compute_uv=False)[0]**2 for M in (A, B)]
            structure.append([w.max(), w[0], np.prod(separate), *norms, np.linalg.norm(amps["l2"])])
        r = rows[-1]
        print(f"t={t[k]:.3f} variance={r['variance']:.4f} isolated={one[-1]['variance'] + two[-1]['variance']:.4f} two_bound={r['two_bound']:.4f} overlap={overlap(box, one[-1]['density'], two[-1]['density']):.2f}"
              + (f" weight={w.max():.3f} norms={np.round(norms, 3)} T1T2: variance={both[-1]['variance']:.4f} two_bound={both[-1]['two_bound']:.4f} left variance={left[-1]['variance'] if left else np.nan:.4f}" if args.structure else "") + f" {time.time() - begin:.0f}s", flush=True)
    extra = dict(structure=np.array(structure), **collect(both, "two_"), **collect(left, "left_")) if args.structure else {}
    save_new(out, t=t, dt=args.dt, velocity=v, motion=2*e, bound_part=part, overlap_norm=norm, single=args.single, seconds=time.time() - begin, **collect(rows), **collect(one, "A_"), **collect(two, "B_"), **extra)


def tdhf(args):
    out = name(args, "tdhf-" + args.start)
    if out.exists():
        return print("exists", out.name)
    begin = time.time()
    _, _, n, t = times(args)
    box, A, B, _ = start(args)
    S, phi = TwoDeuterons(box), pair_functions(box)
    hf, one = TDHF(box, (0, 0, 1, 1)), TDHF(box, (0, 1))
    if args.start == "determinant":
        y = largest_determinant(S, S.product(A, B, np.complex64 if args.single else complex)[0])[0]
        single = [deuteron_amplitudes(M)[0] for M in (A, B)]
    else:
        single = []
        for z, s in zip(centers(box), (1, -1)):
            z = np.floor(z + 0.5)                           # the minimum is localized at a site
            d = (box.x - np.array([args.L//2, args.L//2, z]) + args.L/2) % args.L - args.L/2
            f, E = one.minimum(np.exp(-(d**2).sum(axis=1)) + 1e-4)
            single.append(boosted(box, f, z, s*args.q))
        print(f"energy of the product state of one deuteron {E:.3f} MeV", flush=True)
        y = np.array([single[0][0], single[1][0], single[0][1], single[1][1]])
        for k in (0, 2):
            y[k:k + 2] = np.linalg.qr(y[k:k + 2].T)[0].T
    steps, rows, alone = args.refine*n, [], [[], []]
    for k in range(len(t)):
        if k:
            y = hf.evolve(y, args.dt/args.refine, steps)
            single = [one.evolve(x, args.dt/args.refine, steps) for x in single]
        r = hf.observables(y)
        if args.L < 6:
            r.update({k: v for k, v in S.observables(right_state(S, y, np.zeros((4, box.N)*2), np.complex64), phi=phi).items() if k in ("two_bound", "n_bound")})
        rows.append(r)
        for x, a in zip(single, alone):
            a.append(one.observables(x))
        print(f"t={t[k]:.3f} variance={r['variance']:.4f} isolated={alone[0][-1]['variance'] + alone[1][-1]['variance']:.4f} energy={r['energy']:.3f} two_bound={r.get('two_bound', np.nan):.4f}", flush=True)
    save_new(out, t=t, seconds=time.time() - begin, **collect(rows), **collect(alone[0], "A_"), **collect(alone[1], "B_"))


def pair(args):
    out = name(args, f"pair-{args.rank}-{args.field}" + (f"_dt{args.dt_pair:g}" if args.dt_pair else ""))
    if out.exists():
        return print("exists", out.name)
    begin = time.time()
    _, _, n, t = times(args)
    box, A, B, _ = start(args)
    S, phi = TwoDeuterons(box), pair_functions(box)
    step = args.dt_pair or {4.0: 0.01, 3.0: 0.005, 2.0: 0.0025}[args.a]
    m = round(n*args.dt/step)
    P = PairCollision(scattering_params(args.a, args.L, 2), box, A, B, args.rank, args.field, t[1]/m)
    rows, spent, stopped = [], 0.0, ""
    for k in range(len(t)):
        if k:
            first = time.time()
            with np.errstate(all="ignore"):
                P.evolve(m)
            spent += time.time() - first
        psi = P.state(S, np.complex64 if args.single else complex)
        norm = S.norm(psi)
        if not 1e-3 < norm < 1e6:
            stopped = "diverged"
            print(f"t={t[k]:.3f} {stopped}", flush=True)
            break
        rows.append(S.observables(psi, phi=phi))
        r = rows[-1]
        print(f"t={t[k]:.3f} norm={norm:.4f} variance={r['variance']:.4f} two_bound={r['two_bound']:.4f} energy={r['energy']:.3f} {time.time() - begin:.0f}s", flush=True)
    save_new(out, t=t[:len(rows)], step=P.dt, stopped=stopped, seconds=spent, **collect(rows))


def tdcc(args):
    out = name(args, "tdcc-" + args.form + (f"_dt{args.dt_cc:g}" if args.dt_cc else ""))
    if out.exists():
        return print("exists", out.name)
    begin = time.time()
    _, _, n, t = times(args)
    box, A, B, _ = start(args)
    S, phi = TwoDeuterons(box), pair_functions(box)
    cc, one = Evolution(box, (0, 0, 1, 1), args.form), Evolution(box, (0, 1), args.form)
    psi = S.product(A, B, np.complex64 if args.single else complex)[0]
    orbitals = natural_orbitals(S.density(psi))[0] if args.form == "adaptive" else largest_determinant(S, psi)[0]
    a = amplitudes(S, psi, orbitals.conj())
    del psi
    y, single = cc.initial(a["R"], a["L"], a["T"], a["l1"], a["l2"]), []
    for M in (A, B):
        R, L, T, l2 = deuteron_amplitudes(M)
        single.append(one.initial(R, L, T, None, l2))
    m = max(1, round(n*args.dt/args.dt_cc)) if args.dt_cc else n
    step, rows, full, record, alone, spent, stopped = t[1]/m, [], [], [], [[], []], 0.0, ""
    for k in range(len(t)):
        if k:
            first = time.time()
            with np.errstate(all="ignore"):
                try:
                    y = cc.evolve(y, step, m)
                except np.linalg.LinAlgError:
                    stopped = "singular"
            spent += time.time() - first
            size = max(np.abs(x).max() for x in y.values())
            if stopped or not np.isfinite(size) or size > 1e3:
                stopped = stopped or "diverged"
                print(f"t={t[k]:.3f} {stopped}", flush=True)
                break
            single = [one.evolve(x, step, m) for x in single]
        rows.append(cc.observables(y))
        for x, r in zip(single, alone):
            r.append(one.observables(x))
        if args.L < 6:
            R, _, T, _, _ = cc.functions(y)
            full.append(S.observables(right_state(S, R, T, np.complex64 if args.L > 4 else complex), phi=phi))
        record.append(list(cc.record(y).values()) + [getattr(cc, "gap", np.nan)])
        r = rows[-1]
        print(f"t={t[k]:.3f} variance={r['variance']:.4f} energy={r['energy']:.4f} record={np.round(record[-1], 3)}"
              + (f" state: variance={full[-1]['variance']:.4f} two_bound={full[-1]['two_bound']:.4f}" if full else "") + f" {time.time() - begin:.0f}s", flush=True)
    save_new(out, t=t[:len(rows)], step=step, stopped=stopped, seconds=spent, record=np.array(record), **collect(rows), **collect(full, "two_"), **collect(alone[0], "A_"), **collect(alone[1], "B_"))


def reference(args):
    out = ResultsFile(DATA/"explore_collision_dd_reference.csv", ("a", "L", "q", "W", "t", "determinant"))
    _, _, n, t = times(args)
    box, A, B, _ = start(args)
    S, phi, det = TwoDeuterons(box), pair_functions(box), None
    psi = S.product(A, B, np.complex64 if args.single else complex)[0]

    def orthonormal(u):
        w, v = np.linalg.eigh(u @ u.conj().T)
        return (v/np.sqrt(w)) @ v.conj().T @ u
    for k in range(len(t)):
        if k:
            S.evolve(psi, args.dt, n)
            A, B = (evolve_deuteron(box, M, args.dt, n) for M in (A, B))
        e, (one, two) = S.observables(psi, phi=phi), [np.linalg.svd(M) for M in (A, B)]
        det, _ = largest_determinant(S, psi, starts=2, previous=det, tol=1e-7)
        kinds = dict(largest=det, isolated=np.concatenate([orthonormal(np.array([one[0][:, 0], two[0][:, 0]])), orthonormal(np.array([one[2][0], two[2][0]]))]), natural=natural_orbitals(S.density(psi))[0])
        for kind, d in kinds.items():
            row = dict(a=args.a, L=args.L, q=args.q, W=args.W, t=f"{t[k]:.4g}", determinant=kind)
            if out.has(row):
                continue
            amps = amplitudes(S, psi, d.conj(), left=False)
            ket = right_state(S, amps["R"], amps["T"], psi.dtype)
            o, fidelity = S.observables(ket, phi=phi), abs(np.vdot(ket, psi))**2/S.norm(ket)
            norms, _ = removed_norms(S, psi, amps, ket)
            row.update(weight=abs(amps["c0"])**2, T2=norms[1], T3=norms[2], T4=norms[3], fidelity=fidelity, variance=o["variance"], variance_exact=e["variance"], two_bound=o["two_bound"], two_bound_exact=e["two_bound"])
            out.append({k: f"{v:.4g}" if isinstance(v, (float, np.floating)) and k not in ("a", "q", "W") else v for k, v in row.items()})
            print(row, flush=True)


def numerics(args):
    out = ResultsFile(DATA/"explore_collision_dd_numerics.csv", ("a", "L", "q", "W", "T", "check"))
    _, _, n, t = times(args)
    box, A, B, _ = start(args)
    S, n = TwoDeuterons(box), n*args.outputs
    phi = pair_functions(box)
    final = lambda dtype, factor: S.observables(S.evolve(S.product(A, B, dtype)[0], args.dt/factor, n*factor), phi=phi)
    base = final(complex, 1)
    for check, other in (("single", lambda: final(np.complex64, 1)), ("step", lambda: final(complex, 2))):
        row = dict(a=args.a, L=args.L, q=args.q, W=args.W, T=f"{t[-1]:.4g}", check=check)
        if not out.has(row):
            o = other()
            row.update(dt=args.dt, **{k: f"{np.abs(np.subtract(o[k], base[k])).max():.3g}" for k in ("density", "variance", "two_bound", "pairs", "energy", "norm")})
            out.append(row)
            print(row, flush=True)


def position(density, L):
    """Position along z in units of a and the magnitude of <exp(2 pi i z/L)> for one nucleon."""
    f = np.asarray(density) @ np.exp(2j*np.pi*np.arange(L)/L)/np.sum(density)
    return np.angle(f)*L/(2*np.pi) % L, abs(f)


def alpha(args):
    out = DATA/f"explore_collision_alpha_a{args.a:g}_L{args.L}_q{args.q:g}_W{args.W:g}.npz"
    if out.exists():
        return print("exists", out.name)
    begin = time.time()
    box = alpha_box(args.a, args.L)
    rest, moving = (alpha_state(box, (0, 0, k)) for k in (0, 1))
    mass = 2*box.t*(1 - np.cos(2*np.pi/args.L))/4/(moving[0] - rest[0])
    psi, part = alpha_packet(box, centers(box)[0], args.q, args.W, np.complex64 if args.single else complex)
    phase, V = alpha_phase(box, args.dt, psi.dtype)
    T = args.t_max or 2.0
    n = max(1, round(T/args.outputs/args.dt))
    t = np.arange(args.outputs + 1)*n*args.dt
    hf = TDHF(box, (0, 1, 2, 3))
    det, w = largest_product(psi)
    z = np.floor(centers(box)[0] + 0.5)
    d = (box.x - np.array([args.L//2, args.L//2, z]) + args.L/2) % args.L - args.L/2
    f, E = min((hf.minimum(np.exp(-(d**2).sum(axis=1)/(2*s*s)) + 1e-4) for s in (0.5, 1, 2)), key=lambda r: r[1])
    print(f"{out.name}: d = {box.d:.2f} MeV, E = {rest[0]:.3f} MeV, kinetic mass/(4 m) = {mass:.2f}, bound part {part:.3f}, weights {np.round(w, 3)}, product {E:.2f} MeV, largest occupation {np.max(f[0]**2):.3f}", flush=True)
    runs = {"tdhf-determinant": det, "tdhf-minimum": boosted(box, f, z, args.q)}
    cc = {form: Evolution(box, (0, 1, 2, 3), form) for form in args.forms}
    for form, c in cc.items():
        runs["tdcc-" + form] = c.initial(*product_amplitudes(psi, det))
    rows = {k: [] for k in ("exact", *runs)}
    for k in range(len(t)):
        if k:
            psi = evolve_alpha(box, psi, args.dt, n, phase)
            for key in list(runs):
                if key.startswith("tdhf"):
                    runs[key] = hf.evolve(runs[key], args.dt/args.refine, args.refine*n)
                else:
                    try:
                        with np.errstate(all="ignore"):
                            runs[key] = cc[key[5:]].evolve(runs[key], args.dt, n)
                    except np.linalg.LinAlgError:
                        runs[key] = None
                    if runs[key] is None or not max(np.abs(x).max() for x in runs[key].values()) < 1e3:
                        print(f"t={t[k]:.3f} {key} diverged", flush=True)
                        del runs[key]
        rows["exact"].append(alpha_observables(box, psi, V))
        for key, y in runs.items():
            rows[key].append(hf.observables(y) if key.startswith("tdhf") else cc[key[5:]].observables(y))
        print(f"t={t[k]:.2f}", *(f"{key}: z={position(np.real(r[-1]['density']), args.L)[0]:.2f} loc={position(np.real(r[-1]['density']), args.L)[1]:.2f} var={r[-1]['variance']:.3f} E={np.real(r[-1]['energy']):.2f} pairs={np.real(r[-1]['pairs']):.2f};"
                                 for key, r in rows.items() if len(r) == k + 1), f"{time.time() - begin:.0f}s", flush=True)
    data = {}
    for key, r in rows.items():
        data.update(collect(r, key + "_"))
    save_new(out, t=t, d=box.d, E=rest[0], mass=mass, bound_part=part, weights=w, E_product=E, seconds=time.time() - begin, **data)


def product_amplitudes(psi, det):
    """R, L, T, l1, and l2 of four different nucleons for the orbitals det with L = R^*, where T_1 = 0 for the largest product state."""
    L, N = det.conj(), psi.shape[0]
    c0 = np.einsum("abcd,a,b,c,d->", psi, *L, optimize=True)
    R, T, l2, gamma = np.zeros((4, N), complex), np.zeros((4, N, 4, N), complex), np.zeros((4, N, 4, N), complex), []
    letters = "abcd"
    for i in range(4):
        rest = [k for k in range(4) if k != i]
        R[i] = np.einsum("abcd," + ",".join(letters[k] for k in rest) + "->" + letters[i], psi, *L[rest], optimize=True)/c0
        x = np.moveaxis(psi, i, 0).reshape(N, -1)
        gamma.append(L[i] @ x @ x.conj().T)
    for i in range(4):
        for j in range(i + 1, 4):
            k, m = (n for n in range(4) if n not in (i, j))
            G = np.einsum(f"abcd,{letters[k]},{letters[m]}->{letters[i]}{letters[j]}", psi, L[k], L[m], optimize=True)
            T[i, :, j] = G/c0 - np.outer(R[i], R[j])
            x = np.moveaxis(psi, (i, j), (0, 1)).reshape(N*N, -1)
            l2[i, :, j] = (x.conj() @ (np.outer(L[i], L[j]).ravel() @ x)).reshape(N, N)
            T[j, :, i], l2[j, :, i] = T[i, :, j].T, l2[i, :, j].T
    cc = CoupledCluster(Box((N, 1, 1), 1.0, ((0.0,)*4,)*4), (0, 1, 2, 3))
    return R, L, T, cc.outside(np.array(gamma), L, R), cc.outside2(l2, L, R)


def distance(x, y):
    """Sum of the magnitudes of the difference over all but the first index."""
    d = np.abs(np.asarray(x) - np.asarray(y))
    return d if d.ndim == 1 else d.reshape(len(d), -1).sum(axis=1)


def compare(ex, f, prefix=""):
    """For every observable the error relative to the largest change that the collision causes up to the same time, and the change itself. A change below 5 percent of the largest one is replaced by this value.

    The change is the difference between the exact value and the sum of the values of the two isolated deuterons. For two_bound the value without a collision is the product of the bound parts."""
    out = {}
    for k in ("variance", "two_bound", "density", "current", "momentum", "pairs"):
        if prefix + k not in f:
            continue
        x = ex[k]
        base = ex["A_n_bound"]*ex["B_n_bound"] if k == "two_bound" else ex["A_" + k] + ex["B_" + k]
        m = len(f["t"])
        change = np.maximum.accumulate(distance(x, base))
        out[k] = distance(f[prefix + k], x[:m])/np.maximum(change[:m], 0.05*change[-1]), change
    return out


def largest_time(t, error, limit):
    """The largest time up to which the error is below the limit at all stored times."""
    bad = np.flatnonzero(~(error <= limit))
    return t[-1] if not len(bad) else (t[bad[0] - 1] if bad[0] else -1.0)


def intervals(ex):
    """The overlap of the isolated packets along z at every time, and 0, 1, and 2 for the times before, during, and after the overlap of at least one half."""
    f = np.minimum(ex["A_density"], ex["B_density"]).sum(axis=1)/2
    k = np.arange(len(f))
    top = np.argmax(f)
    kind = np.where(f >= 0.5, 1, np.where(k < top, 0, 2))
    return f, kind


def summary(args):
    out = ResultsFile(DATA/"explore_collision_dd_error.csv", ("a", "L", "q", "W", "method", "values", "observable"))
    for file in sorted(DATA.glob("explore_collision_dd_a*_exact.npz")):
        stem = file.stem[len("explore_collision_dd_"):-len("_exact")]
        a, L, q, W = (float(x[1:]) for x in stem.split("_"))
        ex = dict(np.load(file))
        f, kind = intervals(ex)
        runs = [("T1T2", dict(ex), p) for p in ("two_", "left_") if p + "variance" in ex]
        for other in [x for x in sorted(DATA.glob(f"explore_collision_dd_{stem}_*.npz")) if not x.stem.endswith("_exact")]:
            d = dict(np.load(other))
            method = other.stem[len("explore_collision_dd_" + stem) + 1:]
            runs += [(method, d, p) for p in ("", "two_") if p + "variance" in d]
        for method, d, p in runs:
            for k, (error, change) in compare(ex, d, p).items():
                row = dict(a=a, L=int(L), q=q, W=W, method=method, values={"": "expectation", "two_": "state", "left_": "left state"}[p], observable=k)
                if out.has(row):
                    continue
                m = len(error)
                difference = error*np.maximum(change[:m], 0.05*change[-1])
                part = lambda i: f"{error[kind[:m] == i].max():.4g}" if (kind[:m] == i).any() else ""
                out.append(dict(row, t10=f"{largest_time(d['t'], error, 0.1):.4g}", t20=f"{largest_time(d['t'], error, 0.2):.4g}", before=part(0), during=part(1), after=part(2), last=f"{error[-1]:.4g}", global_largest=f"{difference.max()/change[-1]:.4g}", absolute=f"{difference.max():.4g}", T=f"{d['t'][-1]:.4g}",
                                T_exact=f"{ex['t'][-1]:.4g}", change=f"{change[-1]:.4g}", overlap_first=f"{f[0]:.3f}", overlap_last=f"{f[-1]:.3f}", stopped=str(d.get("stopped", ""))))
    print(out.path.read_text())


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    P.add_argument("part", choices=["exact", "tdhf", "tdcc", "pair", "alpha", "reference", "numerics", "summary"])
    for x, kind in (("a", float), ("L", int), ("q", float), ("W", float)):
        P.add_argument(x, type=kind, nargs="?")
    P.add_argument("--t-max", type=float)
    P.add_argument("--dt", type=float)
    P.add_argument("--dt-cc", type=float, help="step of coupled cluster if it differs from --dt")
    P.add_argument("--outputs", type=int, default=16)
    P.add_argument("--starts", type=int, default=6)
    P.add_argument("--refine", type=int, default=2, help="number of steps of TDHF for one step of the exact evolution")
    P.add_argument("--single", action="store_true")
    P.add_argument("--no-structure", dest="structure", action="store_false")
    P.add_argument("--start", default="determinant", choices=["determinant", "minimum"])
    P.add_argument("--rank", type=int, default=3, choices=[2, 3])
    P.add_argument("--field", default="second", choices=["none", "second", "both"])
    P.add_argument("--dt-pair", type=float, help="step of the pair operators")
    P.add_argument("--forms", nargs="*", default=[], choices=["fixed", "mean-field", "adaptive"])
    P.add_argument("--form", default="adaptive", choices=["fixed", "mean-field", "adaptive"])
    A = P.parse_args()
    if A.dt is None and A.a:
        A.dt = STEPS[A.a]
    dict(exact=exact, tdhf=tdhf, tdcc=tdcc, pair=pair, alpha=alpha, reference=reference, numerics=numerics, summary=summary)[A.part](A)
