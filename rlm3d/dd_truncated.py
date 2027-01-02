"""Correlators of two deuterons from the operator propagation with every truncation of the weight (DD_SCATTERING_PLAN.md).

The evolved operator is always that of two deuterons, and the other side is a fixed state of any channel. This is possible since C_fi(t) = C_if(t). The names are

majorana:K              Majorana monomials with at most K operators, and longer ones are deleted (prop_cubic.py)
majorana-RULE:K         longer monomials are replaced with RULE = mean, first, rotated, or merge (prop_mean_field.py)
separate:W:FIELD        separately evolved c(t) with the weight W = 1, 3, or 5 (separate_sparse.py)
pair:R:FIELD            separately evolved pairs c c with the rank R = 2 or 3 (pair_cubic.py)

With the ending +half both operators are evolved for half of the time, <0| O_f(t/2) O_i(-t/2)^dag |0>, and the product is evaluated with the state of four nucleons.

Every evolution is a sum of jobs, and each job is one product of operators at fixed places. The bra <0| O(t) of a job is stored as an array of dd_exact.py for the operator sum_x O(x)/L^(3/2), so that its overlaps with all final states and the
products of the form +half require no further evolution.

majorana    one job for each source. The replacements after every rotation (prop_mean_field.py) are read with the final states only, and the form +half is not available
separate    local pairs: one job for each product of four c. deuteron: one job for each set of positions that is not related to another one by the translations, the symmetries of the cube, the exchange of equal nucleons, and for S = 0 the flips
            of all spins and of all isospins. The sets with the smallest weights are omitted up to OMITTED of the norm of every source. The order of the operators is n(4) p(2) n(3) p(1) from the left for the nucleons of dd_exact.py
pair        one job for each distance R of the pairs, for D(0)(t) D(R)(t) or P(0)(t) P(R)(t) with one pair at one site. The sum over R with the function cos(P R) gives the shells. For S = 2 the dense form of pair_cubic.py is used, which is continuous in time and has no cutoff, and for S = 0 the sparse form of pair_sparse.py with the Trotter circuit and the cutoff delta

If the time max_seconds or the memory is exceeded, the correlators are complete up to the last time that all jobs have reached. If one of the jobs does not complete one stored step, the evolution ends without a correlator.
"""
import itertools
import time
from dataclasses import dataclass

import numpy as np
from numba import njit

from .cubic import N_DOWN, N_UP, P_DOWN, P_UP, trotter_step
from .dd_channels import COMPONENTS, Shell, channel_state, cube, differences, local_pairs, momentum_orbits, product_state, shells
from .dd_exact import FourNucleons
from .dd_product import antisymmetric, product_bra
from .pair_cubic import PairField, TwoDeuterons
from .pair_sparse import SparsePair, pair_product, spin_zero
from .prop_cubic import CubicPropagation, _reduce
from .prop_dict import compile_step
from .prop_mean_field import propagate as propagate_replaced
from .prop_dict import Readout
from .prop_rows import _single_key
from .records import PropagationStopped, TimeBudgetExceeded
from .separate_sparse import SparseOperators

SOURCES = ("local", "deuteron")
SEPARATE_FIELDS = ("vacuum", "separate", "source", "transition")
PAIR_FIELDS = ("none", "second", "both")
RULES = ("mean", "first", "rotated", "merge")
OMITTED, MIN_SETS = 1e-3, 150         # all sets of positions are used if their number is not larger than MIN_SETS
MAX_ROWS = 20_000_000       # stored monomials or products of one evolution


@dataclass(frozen=True)
class Truncation:
    """One truncation. size is the largest length, weight, or rank."""
    name: str
    engine: str             # majorana, separate, or pair
    size: int
    field: str = None       # the field, or the rule of the replacement for majorana
    half: bool = False


def parse(name):
    """The Truncation of a name."""
    base, _, ending = name.partition("+")
    engine, *rest = base.split(":")
    engine, _, rule = engine.partition("-")
    error = ValueError(f"unknown truncation {name}")
    if ending not in ("", "half") or ("+" in name and not ending) or not rest or not rest[0].isdigit():
        raise error
    size = int(rest[0])
    if engine == "majorana" and len(rest) == 1 and size >= 4 and size % 2 == 0 and (rule in RULES or (not rule and "-" not in base)):
        return Truncation(name, engine, size, rule or None, bool(ending))
    if engine == "separate" and not rule and len(rest) == 2 and size in (1, 3, 5) and rest[1] in SEPARATE_FIELDS:
        return Truncation(name, engine, size, rest[1], bool(ending))
    if engine == "pair" and not rule and len(rest) == 2 and size in (2, 3) and rest[1] in PAIR_FIELDS:
        return Truncation(name, engine, size, rest[1], bool(ending))
    raise error


# All truncations of the plan. The form +half is run for the names in HALF.
TRUNCATIONS = tuple([f"majorana:{k}" for k in (4, 6, 8)] + [f"majorana-{r}:{k}" for r in RULES for k in (4, 6)]
                    + [f"separate:{w}:{f}" for w in (1, 3, 5) for f in SEPARATE_FIELDS] + [f"pair:{r}:{f}" for r in (2, 3) for f in PAIR_FIELDS])
HALF = ("separate:3:separate", "separate:5:separate", "separate:5:transition", "pair:3:none", "pair:3:second", "pair:3:both")


class Clock:
    """The time that is left for the jobs. Each job may use an equal part of the time that is left when it starts."""

    def __init__(self, seconds, jobs):
        self.start, self.seconds, self.left = time.perf_counter(), seconds, jobs
        self.end = None

    def next(self):
        now = time.perf_counter()
        self.end = None if self.seconds is None else now + max(self.start + self.seconds - now, 0)/self.left
        self.left -= 1

    def remaining(self):
        return None if self.end is None else self.end - time.perf_counter()

    def check(self):
        if self.end is not None and time.perf_counter() > self.end:
            raise TimeBudgetExceeded("the time of the job was exceeded")


class LocalPairs(TwoDeuterons):
    """Pairs at one site in place of the bound states, with the exact evolution of two nucleons."""

    def __init__(self, p):
        super().__init__(p)
        L, N = p.L, p.n_sites
        e3 = self.e[:, None, None] + self.e[None, :, None] + self.e[None, None, :]
        self.levels = []
        for P in itertools.product(range(L), repeat=3):
            pair = (e3 + e3[np.ix_(*[(q - np.arange(L)) % L for q in P])]).ravel()
            self.levels.append(np.linalg.eigh(np.diag(pair) + self.g/N))

    def bra(self, R, t=0.0):
        L, N = self.p.L, self.N
        start = np.full(N, N**-0.5)
        self.wave = np.array([(u*np.exp(-1j*E*t)) @ (start @ u) for E, u in self.levels]).reshape((L,)*6)
        return self._pair(np.exp(-2j*np.pi*sum(np.indices((L,)*3)[i]*R[i] for i in range(3))/L)/L**1.5)


@njit(cache=True)
def _amplitudes(keys, coef, n_rows, order, D, out):
    """Add the amplitudes of the monomials with four modes that carry one operator. order[c1, c2, c3, c4] is the component of the state for the components of the increasing modes, or -1, with the positions of its nucleons."""
    width = keys.shape[1]
    site, pat, modes = np.zeros(width, np.int64), np.zeros(width, np.int64), np.zeros(4, np.int64)
    for r in range(n_rows):
        n = 0
        while n < width and keys[r, n] >= 0:
            site[n], pat[n] = keys[r, n] >> 8, keys[r, n] & 255
            n += 1
        n, x = _reduce(site, pat, n, coef[r], 2)
        # the sites are not always in increasing order of the modes after a translation, so that they are sorted
        k = 0
        for i in range(n):
            for j in range(4):
                if pat[i] >> 2*j & 1:
                    if k < 4:
                        modes[k] = 4*site[i] + j
                    k += 1
        if k != 4:
            continue
        q = order[modes[0] & 3, modes[1] & 3, modes[2] & 3, modes[3] & 3]
        if q[0] < 0:
            continue
        a = modes[q[1]] >> 2
        out[q[0], D[modes[q[2]] >> 2, a], D[modes[q[3]] >> 2, a], D[modes[q[4]] >> 2, a]] += q[5]*x


@njit(cache=True)
def _relative(keys, coef, alive, n_rows, order, D, phase, probe, out):
    """Add the amplitudes of the Majorana monomials with four singly occupied modes to the array of dd_exact.py. phase[b] is the value of the four single operators with the bits b."""
    modes = np.zeros(4, np.int64)
    for r in range(n_rows):
        if not alive[r]:
            continue
        u, length = _single_key(keys, r, probe)
        if u != 4:
            continue
        k = b = 0
        for w in range(probe.shape[1]):
            for i in range(64):
                if probe[0, w] >> np.uint64(i) & np.uint64(1):
                    modes[k] = 32*w + i//2
                    b |= (i & 1) << k
                    k += 1
        q = order[modes[0] & 3, modes[1] & 3, modes[2] & 3, modes[3] & 3]
        if q[0] < 0:
            continue
        x = phase[b]*coef[r]*q[5]
        if (length - 4) & 2:                    # each doubly occupied mode gives the factor -1
            x = -x
        a = modes[q[1]] >> 2
        out[q[0], D[modes[q[2]] >> 2, a], D[modes[q[3]] >> 2, a], D[modes[q[4]] >> 2, a]] += x


class RelativeReadout:
    """The correlators of a sum of Majorana monomials (Rows of prop_rows.py) with states of the total momentum zero.

    The amplitude of a monomial is added to the element of the array of dd_exact.py for the relative positions of its nucleons. No table of the monomials of all states is required, whose construction needed most of the time for L = 3."""
    n_nucleons = 4

    def __init__(self, p, S, final):
        self.order, self.D, self.probe = _order_table(S), differences(p.L), np.zeros((1, (2*p.n_modes + 63)//64), np.uint64)
        self.out = np.zeros((len(COMPONENTS[S]),) + (p.n_sites,)*3, complex)
        self.final = np.array([(-_factor(S)*f/np.sqrt(p.n_sites)).ravel() for f in final])
        value = Readout({(0, 1, 2, 3): 1.0}, p.n_modes)._value
        self.phase = np.array([value(sum(1 << (2*m + (b >> m & 1)) for m in range(4))) for b in range(16)], complex)

    def read(self, op):
        self.out[:] = 0
        _relative(op.keys, op.coef, op.alive, op.n, self.order, self.D, self.phase, self.probe, self.out)
        return self.final @ self.out.ravel()


def _order_table(S):
    out = np.full((4, 4, 4, 4, 6), -1, np.int64)
    for n, component in enumerate(COMPONENTS[S]):
        for c in set(itertools.permutations(component)):
            order = sorted(range(4), key=lambda i: component.index(c[i]))
            out[c] = [n, *order, (-1)**sum(a > b for a, b in itertools.combinations(order, 2))]
    return out


def _factor(S):
    """The square roots of the numbers of equal nucleons for the components, for the broadcast with a state."""
    return np.array([2.0 if c[0] == c[1] else 1.0 for c in COMPONENTS[S]])[:, None, None, None]


def position_sets(p, S, states, omitted=OMITTED):
    """The jobs for the operators of the states, as a list of (component, positions x_2, x_3, x_4, weights of the states), and the largest omitted part of the norm.

    The product for the element x of a state is c^dag_1(0) c^dag_3(x_3) c^dag_2(x_2) c^dag_4(x_4), and the weight is the sum of the elements of the set for a state that has the symmetries."""
    N, D, images = p.n_sites, differences(p.L), cube(p.L)
    x2, x3, x4 = np.unravel_index(np.arange(N**3), (N,)*3)
    jobs, left = [], []
    total = np.array([np.sum(v**2) for v in states])
    for n, component in enumerate(COMPONENTS[S]):
        if S == 0 and n == 2:
            continue                                    # related to the component 1 by the flip of all spins
        swaps = [(1, 0, 2, 3), (0, 1, 3, 2)] if n == 1 or S == 2 else [(1, 0, 3, 2), (2, 3, 0, 1)]
        orders = {(0, 1, 2, 3)}
        while True:
            more = orders | {tuple(a[i] for i in b) for a in orders for b in swaps}
            if more == orders:
                break
            orders = more
        label = np.full(N**3, N**3)
        zero = np.zeros_like(x2)
        for o in orders:
            y = [(zero, x2, x3, x4)[i] for i in o]
            r = [D[v, y[0]] for v in y[1:]]
            for g in images:
                label = np.minimum(label, (g[r[0]]*N + g[r[1]])*N + g[r[2]])
        rep, index = np.unique(label, return_inverse=True)
        square = np.array([np.bincount(index.ravel(), (v[n]**2).ravel()) for v in states])*(2 if n == 1 and S == 0 else 1)
        count = np.bincount(index.ravel())*(2 if n == 1 and S == 0 else 1)
        value = np.array([v[n].ravel()[rep] for v in states])
        # an element that vanishes by a symmetry has the value zero for its representative
        for k, r in enumerate(rep):
            jobs.append((n, np.unravel_index(r, (N,)*3), value[:, k]*count[k]))
            left.append(square[:, k]/total)
    left = np.array(left)
    order = np.argsort(left.max(axis=1), kind="stable")
    drop = (np.cumsum(left[order], axis=0).max(axis=1) <= (omitted if len(jobs) > MIN_SETS else 1e-20))      # the sets with the weight zero are never used
    return [jobs[i] for i in order[~drop][::-1]], float(left[order[drop]].sum(axis=0).max()) if drop.any() else 0.0


def shell_function(p, shell):
    """The factor of L^(-3/2) sum_x D^dag(x) D^dag(x + R) in the state of the shell, for all sites R."""
    c = np.array(p.coordinates())
    members = c[dict(momentum_orbits(p.L))[shell.q]]
    return np.cos(2*np.pi*c @ members.T/p.L).sum(axis=1)/np.sqrt(2*shell.n*p.n_sites)


def _symmetrized(p, y, flips=False):
    """The average over the symmetries of the cube, and with flips for S = 0 also over the flips of all spins and of all isospins."""
    y = sum(y[:, g][:, :, g][:, :, :, g] for g in cube(p.L))/48
    return y if not flips else sum(_flipped(p, y, spin, isospin) for spin in (False, True) for isospin in (False, True))/4


def _flipped(p, y, spin, isospin):
    """The state with S = 0 after a flip of all spins and of all isospins. The flips exchange the nucleons of the component p+ p- n+ n- and the other two components, without a sign for the total spin and isospin 0."""
    D, order = differences(p.L), [0, 1, 2, 3]
    out = y if spin == isospin else y[[0, 2, 1]]
    out = [out[0], out[1], out[2]]
    for n in range(3):
        o = order
        if isospin:
            o = [o[i] for i in (2, 3, 0, 1)]
        if spin and n == 0:
            o = [o[i] for i in (1, 0, 3, 2)]
        x = [0, *np.ogrid[:p.n_sites, :p.n_sites, :p.n_sites]]
        first = np.broadcast_to(x[o[0]], (p.n_sites,)*3)
        out[n] = out[n][tuple(D[np.broadcast_to(x[i], first.shape), first] for i in o[1:])]
    return np.array(out)


class Evolution:
    """The bras of all sources for one truncation. states[t, i] is the array for the time index t and the source i, and steps is the number of complete steps.

    With the matrix final[f, x] of the final states, states[t, i, f] contains only their overlaps with the bras. The memory of the bras at all times is several GB for S = 0 and L = 4."""

    def __init__(self, p, S, truncation, source, initial, dt, n_steps, delta=0.0, every=1, max_seconds=None, omitted=OMITTED, final=None):
        self.p, self.S, self.name, self.dt, self.n_steps, self.delta, self.every = p, S, truncation, dt, n_steps, delta, every
        shape = (len(COMPONENTS[S]),) + (p.n_sites,)*3 if final is None else (len(final),)
        self.states = np.zeros((n_steps//every + 1, len(initial)) + shape, complex)
        self.done, self.stopped = n_steps//every, None
        self.record = dict(removed=0, weight=0.0, peak=0, jobs=0, omitted=0.0, fallbacks=0)
        start = time.perf_counter()
        jobs = getattr(self, "_" + truncation.engine)(source, initial, omitted)
        clock = Clock(max_seconds, len(jobs))
        self.record["jobs"] = len(jobs)
        for run, weights in jobs:
            clock.next()
            self.last = -1

            def emit(k, y):
                """The bra of the job at the record k, from the callback of the engine."""
                if k <= self.done:
                    use = np.nonzero(weights)[0]
                    if final is not None:
                        y = final @ np.ravel(y)
                    for i in use:
                        self.states[k, i] += weights[i]*y
                self.last = k
                if k < self.done:
                    clock.check()
            try:
                run(emit, clock)
            except (PropagationStopped, MemoryError) as stop:
                self.stopped = f"{type(stop).__name__}: {stop}"
                self.done = min(self.done, self.last)
                if self.done <= 0:                      # no complete step is possible for the sum of the jobs
                    self.done = -1
                    break
        self.states = self.states[:self.done + 1]
        self.record["seconds"] = time.perf_counter() - start
        self.record["steps"] = self.done*every

    def _count(self, removed, weight, peak):
        self.record["removed"] += int(removed)
        self.record["weight"] += float(weight)
        self.record["peak"] = max(self.record["peak"], int(peak))

    def _products(self, source, initial, omitted):
        """The jobs of products of four operators, as a list of (coefficients of the products, weights)."""
        unit = np.eye(len(initial))
        if source == "local":
            return [([(1.0, nucleons)], c*unit[i]) for i, R in enumerate(initial) for c, nucleons in local_pairs(self.p, self.S, R)]
        states = [x if isinstance(x, np.ndarray) else channel_state(self.p, _deuterons(self.S), x) for x in initial]
        sets, self.record["omitted"] = position_sets(self.p, self.S, states, omitted)
        c, out = self.p.coordinates(), []
        for n, x, w in sets:
            s = COMPONENTS[self.S][n]
            nucleons = [((0, 0, 0), s[0]), (c[x[1]], s[2]), (c[x[0]], s[1]), (c[x[2]], s[3])]
            if len(set(nucleons)) == 4:
                out.append(([(1.0, nucleons)], w/(2.0 if s[0] == s[1] else 1.0)))
        return out

    def _separate(self, source, initial, omitted):
        p, t = self.p, self.name

        def job(nucleons):
            def run(emit, clock):
                E = SparseOperators(p, [p.mode(x, s) for x, s in nucleons][::-1], self.dt, rank=(t.size + 1)//2, field=t.field, delta=self.delta, max_terms=MAX_ROWS)
                for k in range(self.n_steps + 1):
                    if k % self.every == 0:
                        phase = np.exp(-24j*p.hopping*self.dt*k)
                        emit(k//self.every, phase*product_bra(E.ops, E.bits, self.S, p.L, E.ranks))
                    if k < self.n_steps:
                        clock.check()
                        E.step()
                        self._count(0, 0, sum(len(x[0]) for x in E.ops))
                self._count(*E.record, 0)
                self.record["fallbacks"] += E.fallbacks
            return run
        # the exact symmetries of the final states include the cube, so that the bras of the sets are averaged when two bras are multiplied
        return [(job(products[0][1]), w) for products, w in self._products(source, initial, omitted)]

    def _majorana(self, source, initial, omitted):
        if self.name.field:
            raise ValueError("the replacement after every rotation is read with the final states (replaced_correlators)")
        p, S = self.p, self.S
        X, order, D = FourNucleons(p, S), _order_table(S), differences(p.L)
        basis = X.fock_basis()

        def job(state):
            def run(emit, clock):
                v = X.fock(state)
                use = np.nonzero(np.abs(v) > 1e-5*np.abs(v).max())[0]
                self.record["omitted"] = max(self.record["omitted"], 1 - float(np.sum(v[use]**2)/np.sum(v**2)))
                P = CubicPropagation(p, self.dt, local=None, width=min(self.name.size, 8))

                def monomials(step, keys, coef, n):
                    if step % self.every == 0:
                        y = np.zeros((len(COMPONENTS[S]),) + (p.n_sites,)*3, complex)
                        _amplitudes(keys, coef, n, order, D, y)
                        y = -y*_factor(S)*P.n_translations/p.n_sites*np.exp(-24j*p.hopping*self.dt*step)
                        emit(step//self.every, antisymmetric(y, S, p.L))
                source_dict = {tuple(int(m) for m in basis.states[i]): float(v[i]) for i in use}
                record = None
                try:
                    _, record = P.propagate(source_dict, self.n_steps, delta=self.delta, k_max=self.name.size, max_rows=MAX_ROWS, max_seconds=clock.remaining(), monomials=monomials, early=True)
                except PropagationStopped as stop:
                    record = stop.record
                    raise
                finally:
                    if record is not None:
                        self._count(record.n_deleted, record.weight_deleted, record.peak_rows)
            return run
        unit = np.eye(len(initial))
        return [(job(_source_state(p, S, source, x)), unit[i]) for i, x in enumerate(initial)]

    def _pair(self, source, initial, omitted):
        p, t = self.p, self.name
        D = (LocalPairs if source == "local" else TwoDeuterons)(p)
        N = p.n_sites
        difference = differences(p.L)
        plus = difference[:, difference[0]]
        s = np.arange(N)

        def bra(a, x, y):
            """The array for <0| A B with the coefficients a of A and x, y of B."""
            w = -np.multiply.outer(x, a).transpose(0, 2, 1, 3)
            if y is not None:
                w = w + np.tensordot(y, a, axes=(0, 0))                         # [i, j, m, n]
            out = np.zeros((N,)*3, complex)
            for i in s:
                g = plus[i]
                out += w[i][np.ix_(g, g, g)]
            return antisymmetric(-2*out[None], 2, p.L)

        def job(R):
            def run(emit, clock):
                E = PairField(D, self.dt)
                first, second = (lambda u: D.bra((0, 0, 0), u)), (lambda u: D.bra(R, u))
                density = lambda other, u: (lambda x: x @ x.conj().T/np.sum(np.abs(x)**2))(other(u))
                zero = lambda: np.zeros((N,)*4, complex) if t.size == 3 else None
                pairs = [[first, second(0.0), zero()]] + ([[second, first(0.0), zero()]] if t.field == "both" else [])
                rho = [density(q[0], 0.0) if t.field != "none" else None for q in pairs]
                for k in range(self.n_steps + 1):
                    if k % self.every == 0:
                        emit(k//self.every, bra(pairs[-1][1] if t.field == "both" else first(k*self.dt), pairs[0][1], pairs[0][2]))
                    if k == self.n_steps:
                        break
                    clock.check()
                    for n, q in enumerate(pairs):
                        d = [None]*3
                        if t.field != "none":
                            d = [rho[n], density(q[0], (k + 0.5)*self.dt), density(q[0], (k + 1)*self.dt)]
                        q[1], q[2] = E.step(q[1], q[2], d)
                        rho[n] = d[2]
                self._count(0, 0, N**4 if t.size == 3 else N**2)
            return run
        def average(x):
            """The density of a pair with the coefficients x, averaged over the component of its spin."""
            r, rho = x @ x.conj().T/(2*np.sum(np.abs(x)**2)), np.zeros((p.n_modes,)*2, complex)
            for c in range(4):
                rho[c::4, c::4] = r
            return rho

        def job_spin_zero(R):
            """3^(1/2) D_(-1)(0) D_1(R) for S = 0, with the operators of pair_sparse.py."""
            def run(emit, clock):
                first, second = (lambda u: D.bra((0, 0, 0), u)), (lambda u: D.bra(R, u))
                up, down = (P_UP, N_UP), (P_DOWN, N_DOWN)
                B = SparsePair(p, second(0.0), up, self.dt, t.size, self.delta, max_terms=MAX_ROWS)
                A = SparsePair(p, first(0.0), down, self.dt, t.size, self.delta, max_terms=MAX_ROWS) if t.field == "both" else None
                for k in range(self.n_steps + 1):
                    if k % self.every == 0:
                        a = first(k*self.dt) if A is None else A.bra()
                        emit(k//self.every, spin_zero(np.sqrt(3)*pair_product(a, down, B, 0, p.L), p.L))
                    if k == self.n_steps:
                        break
                    clock.check()
                    center = (k + 0.5)*self.dt
                    B.step(None if t.field == "none" else average(first(center)))
                    if A is not None:
                        A.step(average(second(center)))
                    self._count(0, 0, len(B.op[0]))
                for X in (A, B):
                    if X is not None:
                        self._count(*X.record, 0)
            return run
        if self.S == 0:
            job = job_spin_zero
        if source == "local":
            unit = np.eye(len(initial))
            return [(job(tuple(R)), unit[i]) for i, R in enumerate(initial)]
        functions = np.array([shell_function(p, x) for x in initial])
        return [(job(R), n*functions[:, p.site(R)]) for R, n in D.orbits()]


def _deuterons(S):
    return "dd" if S == 2 else "dd0"


def _source_state(p, S, source, x):
    if isinstance(x, np.ndarray):
        return x
    return product_state(p, S, local_pairs(p, S, x)) if source == "local" else channel_state(p, _deuterons(S), x)


def replaced_correlators(p, S, truncation, source, final, initial, dt, n_steps, delta, every, max_seconds):
    """The correlators for the replacement of the monomials after every rotation, from prop_mean_field.py. The operators are at one place, with the first nucleon at the origin."""
    X = FourNucleons(p, S)
    factors = compile_step(trotter_step(p, dt))
    sinks = RelativeReadout(p, S, final)
    record = dict(removed=0, weight=0.0, peak=0, jobs=len(initial), omitted=0.0, fallbacks=0)
    clock, start, out, stopped = Clock(max_seconds, len(initial)), time.perf_counter(), [], None
    for x in initial:
        clock.next()
        state = _source_state(p, S, source, x)
        products = {}
        for n, comp in enumerate(COMPONENTS[S]):
            for i in zip(*np.nonzero(np.abs(state[n]) > 1e-10)):
                modes = [4*s + c for s, c in zip((0, *i), comp)]
                sign = (-1)**sum(a > b for a, b in itertools.combinations(modes, 2))
                key = tuple(sorted(int(m) for m in modes))
                products[key] = products.get(key, 0.0) - sign*state[n][i]/(2.0 if comp[0] == comp[1] else 1.0)
        try:
            c, r = propagate_replaced(factors, products, p.n_modes, n_steps, delta=delta, k_max=truncation.size, replace=truncation.field, max_rows=MAX_ROWS, max_seconds=clock.remaining(), sinks=sinks)
        except PropagationStopped as stop:
            c, r, stopped = stop.out, stop.record, f"{type(stop).__name__}: {stop}"
        out.append(np.asarray(c).reshape(len(c), len(final))[::every]*p.n_sites**0.5)       # the operator at one place in place of the sum over the translations
        record["removed"] += r.n_delta + r.n_length + r.n_replaced
        record["weight"] += r.weight_delta + r.weight_length + r.weight_replaced
        record["peak"] = max(record["peak"], r.peak_rows)
    n = min(len(c) for c in out)
    record |= dict(seconds=time.perf_counter() - start, steps=(n - 1)*every)
    return np.stack([c[:n] for c in out], axis=2), record, stopped


def correlators(p, S, truncation, source, final, initial, dt, n_steps, delta=0.0, max_seconds=None, every=1, omitted=OMITTED):
    """C[t, f, i] for the times 0, every dt, ..., n_steps dt, and the record of the truncation.

    source is "local" (initial is a list of the distances R of the pairs) or "deuteron" (initial is a list of the shells). final is a list of states of dd_exact.FourNucleons.
    The record contains the number of removed terms, their weight, the largest number of stored terms, and the time in seconds. If max_seconds is exceeded, PropagationStopped is raised with the correlators up to the last complete step in out.

    With +half both operators are evolved with the step dt/2. The final states of the pair operators have to be shells of two deuterons in this case, and those of the separate operators can be any states.
    """
    t = parse(truncation)
    if source not in SOURCES:
        raise ValueError(f"source has to be one of {SOURCES}")
    if t.engine == "majorana" and t.field:
        C, record, stopped = replaced_correlators(p, S, t, source, final, initial, dt, n_steps, delta, every, max_seconds)
    else:
        limit = None if max_seconds is None else max_seconds/(2 if t.half else 1)
        F = None if t.half else np.array([f.ravel() for f in final])
        E = Evolution(p, S, t, source, initial, dt/2 if t.half else dt, n_steps, delta, every, limit, omitted, F)
        U, record, stopped = E.states, E.record, E.stopped
        if t.half:
            same = source == "deuteron" and len(final) == len(initial) and all(isinstance(x, Shell) for x in initial) and all(
                np.allclose(f, channel_state(p, _deuterons(S), x), atol=1e-12) for f, x in zip(final, initial))
            if same:
                V = U
            else:
                if t.engine == "pair":
                    table = [(x, channel_state(p, _deuterons(S), x)) for x in shells(p, _deuterons(S))]
                    bras = [next((x for x, v in table if np.allclose(f, v, atol=1e-12)), None) for f in final]
                    if None in bras:
                        raise ValueError("the final states of the pair operators with +half have to be shells of two deuterons")
                else:
                    bras = list(final)
                G = Evolution(p, S, t, "deuteron", bras, dt/2, n_steps, delta, every, limit, omitted)
                V, stopped = G.states, stopped or G.stopped
                record = {k: max(record[k], G.record[k]) if k in ("peak", "omitted") else min(record[k], G.record[k]) if k == "steps" else record[k] + G.record[k] for k in record}
            n = min(len(U), len(V))
            # the sets of positions of the separate operators are reduced with the flips on both sides
            flips = S == 0 and t.engine == "separate" and source == "deuteron"
            C = np.array([np.stack([_symmetrized(p, y, flips) for y in v]).reshape(len(final), -1) @ u.reshape(len(initial), -1).T for u, v in zip(U[:n], V[:n])]).reshape(n, len(final), len(initial))
        else:
            C = U.transpose(0, 2, 1)
    if stopped is not None:
        stop = PropagationStopped(stopped)
        stop.out, stop.record = C, record
        raise stop
    return C, record
