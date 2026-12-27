import sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, "copy")
import sparse_nogil as ss
from rlm3d.cubic import lattice_params, product_source, point_nucleons
from rlm3d.records import RowBudgetExceeded

class Threaded(ss.SparseOperators):
    pool = None
    def _map(self, f, items):
        return list(self.pool.map(f, items)) if self.pool else [f(i) for i in items]
    def _rhs(self, ops):
        rhos, rho = [], np.zeros((self.p.n_modes,)*2, complex)
        for j, op in enumerate(ops):
            rhos.append(rho)
            if self.field != "vacuum" and j < len(ops) - 1:
                phi = self._orbital(op); rho = rho + np.outer(phi, phi.conj())
        def one(j):
            if self.exact[j]: return None
            return self._list(ss._derivative(*ops[j], *self.generator, self.ranks[j], self.use_field[j], rhos[j], self.floor/self.dt, self.bits))
        return self._map(one, range(len(ops)))
    def _interact(self, ops):
        def add(a, b, h):
            return self._map(lambda z: z[0] if z[1] is None else self._list(ss._sum(*z[0], *z[1], h)), list(zip(a, b)))
        if not all(self.exact):
            h = self.dt
            k1 = self._rhs(ops); k2 = self._rhs(add(ops, k1, h/2)); k3 = self._rhs(add(ops, k2, h/2)); k4 = self._rhs(add(ops, k3, h))
            for k, w in ((k1, h/6), (k2, h/3), (k3, h/3), (k4, h/6)):
                ops = add(ops, k, w)
        return self._map(lambda z: self._list(ss._exact_interaction(*z[0], *self.table, z[1], self.floor, self.bits)) if z[2] else z[0], list(zip(ops, self.ranks, self.exact)))
    def step(self):
        ops = self._interact(self._map(lambda op: self._kinetic(op, self.partners), self.ops))
        ops = self._map(lambda op: self._kinetic(op, self.partners[::-1]), ops)
        new = []
        for op in ops:
            use = np.abs(op[1]) >= self.delta
            self.record += [np.sum(~use), np.sum(np.abs(op[1][~use])**2)]
            new.append((op[0][use], op[1][use]))
        self.ops = new; self.steps += 1

L, A, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
p = lattice_params(4.0, L)
modes = next(iter(product_source(p, point_nucleons(A), False)))
res = {}
for nt in (0, 0, 2, 4):
    X = Threaded(p, modes[::-1], 0.01, 3, "separate", 1e-4, 0.1)
    X.pool = ThreadPoolExecutor(nt) if nt else None
    t0 = time.perf_counter()
    for k in range(n):
        X.step()
        if k == n - 2: t1 = time.perf_counter()
    res[nt] = (time.perf_counter() - t1, X.vacuum_element(modes))
    print(f"L={L} A={A} threads {nt}: last step {res[nt][0]:.2f}s total {time.perf_counter()-t0:.1f}s C={res[nt][1]:.12f}")
