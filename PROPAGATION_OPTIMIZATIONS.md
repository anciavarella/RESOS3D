# Optimizations of operator propagation to carry over from StatePrep2D

This note records which parts of the Pauli-path propagation engine of the StatePrep2D project
(branch `pauliprop`, state of 2026-12-22) apply to the Majorana propagation of this project. The
source directory has been removed, so every detail that is needed for an implementation is stated
here and no file of that project has to be consulted. The note was assembled on 2026-12-22 from the
two summary notes of that project and from the source of its rotation engine.

The note was written before the engines of this project. The design points that it lists as open were settled
later as follows (`PLAN.md`, "Results of Stage 4", "Results of Stage 14", and the sections
on the cubic lattice).

- `rlm3d/prop_rows.py` is the fast engine for Majorana monomials. It uses rows of 64-bit words, a hash index with open addressing, and
  one scan per factor for the rows that share an index with the factor. The cutoff is applied after every
  rotation, and not after the last rotation of a term as in Section 2.1.
- `rlm3d/prop_numba.py` is the fast engine for the amplitudes of `A` nucleons. Its set of states is fixed, and it uses neither the
  hash index nor the row storage of Section 2.
- `rlm3d/prop_dict.py` is the reference without optimization.
- `rlm3d/prop_cubic.py` is the engine for Majorana monomials on the cubic lattice at total momentum zero. It applies groups of commuting factors at once
  and stores one monomial for each set of translated ones. The cutoff is applied at the end of a group and not after every rotation.
- `rlm3d/separate_sparse.py` stores the products of separately evolved operators on the cubic lattice in a hash table with open addressing, and the cutoff is
  applied at the end of every step. With `links="block"` a group of links is applied without a table, as a rotation of blocks of products that are found with a sort.
- `rlm3d/probe_kernels.py` computes the derivative of the evolution of the probe with dense arrays and uses the range of the interaction.

The label **[untested]** below refers to the state of 2026-12-22 unless a later result is given.

Each statement carries one of three labels where the distinction matters.

- **[measured]** The number was measured in StatePrep2D. The setting was a variational circuit
  (192 to 2400 gates) for a 2+1D SU(2) plaquette Hamiltonian with one qubit per plaquette, on
  lattices from `4 x 4` to `7 x 7`, on a machine with 4 cores and 15 GB. `W` is the cap on the
  Pauli weight and `c` is the coefficient cutoff. The times are for one evaluation of the cost and
  its reverse-mode gradient unless stated otherwise.
- **[checked]** The statement is a Majorana identity that was confirmed with dense matrices on 4
  modes on 2026-12-22. The identities are also tested in `tests/test_majorana.py`.
- **[untested]** The statement is an adaptation to this project that has not been run.

The engine of StatePrep2D was written in Python with Numba kernels (`@njit(parallel=True)`).
Numba 0.67.0 is installed in the `stateprep` environment. This project also
uses Python with Numba kernels.

## 1. Correspondence between the two problems

In StatePrep2D the Hamiltonian was conjugated gate by gate, from the last gate of the circuit to
the first, as a sum of Pauli strings. Each gate was a Pauli rotation `exp(-i alpha Q)`. A string
that commutes with `Q` is unchanged, and a string `S` that anticommutes with `Q` is mapped to
`cos(2 alpha) S + sin(2 alpha) (i Q S)`. The product `i Q S` is one string with a sign. The cost
of a gate is therefore one pass over the stored strings, and the number of strings grows only
through partners that are not yet stored.

The same structure holds here. Let `gamma_0, ..., gamma_{2N-1}` be the Majorana operators of `N`
modes, with `c_j = (gamma_{2j} + i gamma_{2j+1})/2`, and let

```
Gamma_A = i^{|A|(|A|-1)/2} prod_{a in A, increasing} gamma_a
```

be the Hermitian monomial of the index set `A`, with `Gamma_A^2 = 1`. The following identities
replace the Pauli algebra **[checked]**.

- Commutation. `Gamma_A Gamma_Q = (-1)^{|A||Q| + |A ∩ Q|} Gamma_Q Gamma_A`. Every term of the
  Hamiltonian has even `|Q|`, so `A` anticommutes with `Q` if and only if `|A ∩ Q|` is odd. With
  `A` and `Q` stored as bit masks this is the parity of `popcount(A & Q)`, on one bit plane in place
  of the two planes `(x, z)` of a Pauli string.
- Product. `Gamma_Q Gamma_A = i^e (-1)^{inv(Q, A)} Gamma_{A xor Q}`, where
  `e = [q(q-1)/2 + a(a-1)/2 - k(k-1)/2] mod 4` with `q = |Q|`, `a = |A|`, `k = |A xor Q|`, and
  `inv(Q, A)` is the number of pairs `(i in Q, j in A)` with `i > j`.
- Rotation. For an even `Q` that anticommutes with `A`, and `R = exp(-i theta Gamma_Q)`,
  `R^dag Gamma_A R = cos(2 theta) Gamma_A + s sin(2 theta) Gamma_{A xor Q}` with the real sign
  `s = i^{e+1} (-1)^{inv(Q, A)}`. The partner `A xor Q` anticommutes with `Q` as well, and two
  different monomials have different partners.
- Length. The partner has length `|A| + |Q| - 2 |A ∩ Q|`. A quadratic generator (`|Q| = 2`,
  overlap 1) never changes the length. A quartic generator changes it by `+2` (overlap 1) or `-2`
  (overlap 3). The cap `k_max` therefore has to be tested only for quartic generators with overlap
  1. The fact that the quadratic part conserves the length is the reason it can be applied as an
  exact orthogonal rotation of the Majoranas (the variant of the settled Trotter scheme).
- Terms of the Hamiltonian. `n_j = (1 + Gamma_{2j,2j+1})/2` in this convention, so
  `Gamma_{2j,2j+1} = -(1 - 2 n_j)` and its vacuum value is `-1`. A hopping term
  `c_i^dag c_j + h.c.` is a sum of two quadratic monomials that commute with each other. A product
  `n_i n_j` contains one quartic monomial. A term `c_i^dag c_j^dag c_k c_l + h.c.` on four distinct
  modes is a sum of 8 quartic monomials that commute with each other, and with one shared mode
  (`c_i^dag c_j^dag c_j c_k + h.c.`) it is a sum of 2 quadratic and 2 quartic monomials that commute
  with each other. The exponential of each term is therefore an exact product of rotations.
- Vacuum values. `<0| Gamma_M |0>` is nonzero only if every mode carries either no Majorana or both
  of its Majoranas. `<0| Gamma_M c_a^dag c_b^dag |0>` is nonzero only if the modes `a` and `b` carry
  exactly one Majorana each and every other mode carries none or both.

The dictionary between the two projects is as follows.

| StatePrep2D | this project |
|---|---|
| Pauli string, planes `(x, z)` | Majorana monomial, one plane (or a sorted index list, Section 4.2) |
| weight cap `W` | length cap `k_max` |
| coefficient cutoff `c` (`min_coef`) | `delta` |
| gate of the circuit, angle `alpha` | one rotation of a Trotter step, angle proportional to `dt` |
| propagation of `H` through `U` | propagation of `O` through the Trotter steps |
| readout in `|0>` and `|x>` | readout `<0| O(t) O^dag |0>` |

## 2. Parts of the engine to carry over

### 2.1 Rotations with in-place update of pairs

The strings are rows of flat arrays (key, coefficient, a flag `alive`), with a hash index from key
to row. One rotation is applied in three passes.

1. **Scan** (parallel over rows). For every live row the anticommutation with `Q` is tested. For
   an anticommuting row the key of the partner and the sign `s` are computed, and the partner is
   looked up in the index. The result is three work arrays, `anti` (bool), `partner` (`int32`, `-1`
   if absent) and `sign` (`int8`).
2. **Apply** (parallel over blocks of rows). Every anticommuting row `i` with partner `p` gets
   `c_i' = cos(2 alpha) c_i + s_p sin(2 alpha) c_p` from the old coefficients, with the second term
   absent if the partner is absent. An absent partner is appended as a new row with coefficient
   `s_i sin(2 alpha) c_i`, unless a truncation removes it (Section 2.2). The rows are divided into
   `min(n, 4096)` blocks. A first parallel loop counts the rows to append per block, a serial prefix
   sum gives the offset of every block, and a second parallel loop writes the new rows at these
   offsets. The new coefficients of the old rows are written to a temporary array and copied back,
   since every update reads the old coefficient of its partner.
3. **Index insert** of the appended rows.

No merge of equal keys is needed, since a new row cannot coincide with another new row or with an
existing one. This is the main difference from the earlier engine of StatePrep2D, which expanded
every string through a gate table and merged equal keys afterwards (Section 4.1). The in-place form
was 3 to 5 times faster with identical results **[measured]** (`4 x 4`, `W = 6`: 77 s to 29 s
without cutoff and 8.2 s to 2.1 s at `c = 1e-6`; `5 x 5`, `W = 5`: 130 s to 36 s).

A gate that is a sum of several commuting rotations (Section 1, "Terms of the Hamiltonian") is
applied as the sequence of its rotations. The removal of rows below the cutoff is made once after
the last rotation of the term and not after every rotation, since a later rotation of the same
term can return a coefficient above the cutoff. The form with a removal per rotation was considered
in StatePrep2D and rejected for this reason, without a measurement.

### 2.2 Truncation at the point where a partner is appended

A partner is tested before it is appended, in this order: coefficient `|s sin c_i|` below the
cutoff, exact pruning (Section 3.1), length above the cap. A partner that fails is never stored.
After the gate, one cleanup pass marks dead the rows whose coefficient has fallen below the cutoff.
Three points were found to matter.

- The cutoff is applied to the coefficient after the update, which is the merged coefficient. An
  earlier version applied it to the contributions before they were added, which is a different and
  less accurate truncation.
- Outside a gradient calculation, rows with coefficient exactly zero are removed as well.
- The cleanup pass is skipped when no row can be removed (no cutoff and no change of the pruning
  masks at this gate).

The coefficient cutoff was the largest single gain in StatePrep2D **[measured]**. On `4 x 4` at
`W = 7` the peak number of strings fell from 1.6e7 (9 GB, 156 s) without cutoff to 2.6e6 (13.5 s) at
`c = 1e-7` and 1.1e6 (5.8 s) at `c = 1e-6`, with the same error of the energy (1.0e-4 per
plaquette) in all three cases.

### 2.3 Hash index

The index is an open-addressing table with linear probing, divided into 64 partitions that are
selected by the 6 leading bits of the hash. Each partition has the same capacity `capp`, a power of
two, and the slot inside the partition is selected by the lowest bits of the hash. The partitions
allow the insertion to run in parallel, with one thread per partition after a counting sort of the
new rows by partition. Lookups need no lock, since they are made only in the scan, while the table
is not modified.

A slot holds `tag << 32 | row` as a signed 64-bit integer (`-1` if empty), where the tag is 31 bits
of the hash that are not used to select the partition or the slot. A probe that meets the slot of
another key is then rejected without reading that key from the key array, which removes most of
the cache misses of a lookup. Rows are below `2^32`.

```python
@njit(inline="always")
def _mix(h, x):                                   # one 64-bit word of the key into the hash
    h ^= x + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2))
    h ^= h >> np.uint64(33)
    h *= np.uint64(0xFF51AFD7ED558CCD)
    h ^= h >> np.uint64(33)
    return h

@njit(inline="always")
def _hash(key):                                   # key: array of 64-bit words
    h = np.uint64(0x12345678ABCDEF)
    for w in range(key.shape[0]):
        h = _mix(h, key[w])
    h ^= h >> np.uint64(30)                       # splitmix64 finalizer
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(27)
    h *= np.uint64(0x94D049BB133111EB)
    h ^= h >> np.uint64(31)
    return h

@njit(inline="always")
def _lookup(key, keys, alive, tab, capp):         # row of key, or -1
    h = _hash(key)
    base = np.int64(h >> np.uint64(64 - 6)) * capp
    s = np.int64(h & np.uint64(capp - 1))
    tg = np.int64((h >> np.uint64(26)) & np.uint64(0x7FFFFFFF))
    while True:
        e = tab[base + s]
        if e < 0:
            return -1
        if (e >> 32) == tg:
            r = e & 0xFFFFFFFF
            if alive[r] and _equal(keys[r], key):
                return r
        s = (s + 1) & (capp - 1)
```

The splitmix64 finalizer was added so that the leading bits, which select the partition, are
uniform and the partitions are balanced. Dead rows stay in the table and are rejected by the `alive` test, so
nothing is deleted from the table between rebuilds. The sizing rules were as follows.

- At a rebuild, `capp` is doubled from 16 until `64 capp >= 3 n_expected` and
  `capp >= 2 (largest partition count) + 2`.
- After an append, the table is rebuilt if the number of indexed rows exceeds 0.45 of the table or
  if any partition exceeds 0.7 of `capp`. Otherwise the new rows are inserted.
- The tag bits (26 to 56) overlap the slot bits only if `capp > 2^26`, which did not occur.

The hash lookups took about half of the time of an untruncated run, and the tag lowered the time of
the `4 x 4`, `W = 6` case without cutoff from 26.8 s to 24.0 s **[measured]**. A profile gave 45% of
the time in the scan with its lookups, 25% in the update and 15% in the maintenance of the index.
The throughput was 5e6 to 1.2e7 row visits per thread and second.

### 2.4 Row storage, dead rows and compaction

- The arrays are allocated with capacity `max(16, 2 n)` and are doubled when
  `n + (number of anticommuting rows)` would exceed the capacity. This reservation is made before
  the apply pass, so that the kernel never reallocates.
- A removed row is marked dead (`alive[i] = False`) and is skipped by every kernel. The arrays are
  compacted, and the index is rebuilt, when more than one third of the rows are dead.
- The work arrays of the scan (`anti`, `partner`, `sign`) are kept between rotations and grown by a
  factor 1.25 when too small, so that no new memory is touched per rotation. The temporary arrays
  of the apply pass are allocated inside the kernel. Passing them in from outside made that kernel
  three times slower **[measured]**.
- Without the storage for the gradient, a row costs the key, 8 bytes for the coefficient, 1 byte
  for the flag, and about 24 bytes of index. The figure of 320 to 600 bytes per string quoted in
  StatePrep2D included the checkpoints and records of the reverse mode, which are not needed here.

### 2.5 One propagation for the whole operator

All terms of the operator are propagated in one set of rows, so that a string reached from several
terms is stored and updated once. In StatePrep2D one set for all of `H` was 5 times faster than one
set per plaquette on `4 x 4` **[measured]**, and the merging across terms reduced the work by a
factor of 3.6. Splitting into sequential groups lowered the peak memory by 2.3 at 3.3 times the
time. Here the interpolating operator `O` is one sum of pair operators weighted by the
center-of-mass wavefunction, and it is propagated as one set **[untested]**.

### 2.6 Records of the truncation and the row budget

Every propagation returned the following record, which is the form in which hard rule 2 of
`CLAUDE.md` (the truncation error is reported with every result) can be met.

- The peak and the final number of live rows, and the wall time.
- For each reason of removal (cutoff, length cap, exact pruning) the number of rows and the sum of
  `|c|` of the rows. Both the partners that were not appended and the rows removed by the cleanup
  are counted. An early version counted only the second kind and reported zero for the cutoff.
- Optionally, per gate, the number of live rows, and at the gate of the peak the histograms of the
  weight and of `log10 |c|`.

These sums are records and not error bars. On `4 x 4` at `W = 6` the sum of the magnitudes dropped
by the weight cap was 15.0 while the true error of the cost was 0.0138 **[measured]**. This agrees
with the settled truncation rule, in which the comparison with the exact reference is the error
measure.

A row budget `max_rows` raises a typed exception (`StringBudgetExceeded`, with the row count, the
budget and the gate) as soon as the number of live rows exceeds it. The truncation is never
tightened automatically inside a run, since the result would then not correspond to one stated
setting.

### 2.7 Rules for Numba kernels

These points cost the most time to find.

- **No array expression in a serial loop of a parallel kernel.** Inside a function compiled with
  `parallel=True`, a statement such as `tot += dstat[b]` on arrays is turned into a parallel loop
  of its own. In a serial loop over 4096 blocks it started 4096 parallel regions per rotation, made
  the kernel three times slower, and removed the gain from more threads. Such sums are written as
  explicit scalar loops.
- **Accumulators local to a block.** Counts and sums inside a `prange` block are kept in local
  scalars and written to the shared array once at the end of the block. Writing to the shared array
  inside the loop places the entries of different threads on the same cache line.
- **Fixed number of blocks.** The loops run over `min(n, 4096)` blocks (256 for the readout), not
  over rows, when a per-block buffer (for example the partner key) or a per-block count is needed.
  The sums are then added in a fixed order and the result does not depend on the number of threads.
- **Small integer types.** `int32` rows and partners and `int8` signs in the work arrays.
- **Threading layer.** `NUMBA_THREADING_LAYER=omp` was the fastest, on the condition that the
  threads of all processes on the machine never exceed the number of cores. With the cores
  oversubscribed, an evaluation that took 21 s did not finish in 1121 s. `OMP_WAIT_POLICY=PASSIVE`
  removed the stall and made every parallel kernel slower by a factor of 2 to 7, and the
  `workqueue` layer was 6 to 11 times slower **[measured]** (`5 x 5`, `W = 7`, `c = 1e-6`: 41.7,
  23.2 and 21.1 s with 1, 2 and 4 threads under `omp`).
- **Small sets of rows.** With 4e4 to 2e5 rows the time was dominated by the overhead of starting
  the parallel kernels, not by the rows (6 to 19 s, against 13 to 24 s for 2.4e6 to 3.9e6 rows).
  A serial path for small sets was proposed and not built.
- Coefficients in single precision and 32-bit keys were judged to be of low value.

### 2.8 Tests

The tests of the engine had the following form, which applies here with the exact two-body
evolution in place of the dense statevector.

- Without truncation, the result equals the exact reference to `1e-11` on small systems.
- Two independent implementations of the same truncation (the table engine and the rotation
  engine) agree to rounding. Here the exact two-body evolution with the same Trotter circuit has
  this role for `A = 2`.
- The result does not depend on the number of threads or processes (`1e-12`).
- Every script writes its results file after each finished item and reads it at startup, so that an
  interruption costs only the item in progress. The time per evaluation and the peak number of rows
  are stored with every item.

## 3. Parts that carry over with a change

### 3.1 Exact pruning and the readout [untested]

In StatePrep2D a string with `X` or `Y` on a qubit on which no gate remained was removed, since it
gives zero in every input state. For the off-diagonal elements `<x| O |y>` between single
excitations the rule was relaxed to "at most two such letters", which raised the peak number of
strings by about 40% **[measured]**. The readout then ran over the pairs of non-identity letters of
each string, and multiplied the off-diagonal elements of the two letters by the diagonal values of
the others.

The correlator `<0| O(t) O^dag |0>` with a pair source has this second form. By the last identity
of Section 1, a monomial contributes only if exactly two modes carry a single Majorana and every
other mode carries none or both. Two consequences follow.

- The readout is a loop over the monomials with exactly two singly occupied modes, with the
  amplitude of the source on that pair of modes as the weight.
- The corresponding exact pruning removes a monomial with more than two singly occupied modes among
  the modes on which no rotation remains. In a Trotter evolution rotations remain on every mode
  until the last step, so this pruning acts only inside the last step and its gain is small.

This pruning uses only the absence of later gates. It is not the vacuum-aware pruning in the basis
`{c, c^dag, n, 1-n}`, which is used for the exact reference.

A stronger rule was found in Stages 14 and 15. Since every factor conserves the number of nucleons, a monomial with more
than `A` singly occupied modes can be removed at the end of every Trotter step without an error of the vacuum correlator.
This cap is part of the method since 2026-12-25 (`u_step` in `rlm3d/prop_rows.py`). A cap within a step is not exact.

### 3.2 Weighted length [untested here]

The weight of a string could count the diagonal letters `Z` with a factor `z_weight < 1`. The
motivation was that a diagonal letter has an expectation value of magnitude one in the inputs,
while an `X` or `Y` contributes only if later gates return it to the diagonal. Counting only `X`
and `Y` is the xSPD rule of arXiv:2409.03097, which reports 6 times fewer strings in real-time
evolution. On the variational circuit a factor of 0.25 at `W = 6` was equivalent to `W = 8` at
equal string count (+7.4e-6 with 2.0e6 strings against +4.7e-6 with 1.9e6) **[measured]**. The
analog here is to count a mode that carries both Majoranas (a factor `1 - 2n`) with a weight below
that of two single Majoranas. It is a variant of `k_max` to be compared at equal row count.

### 3.3 Stochastic rounding at the cutoff [measured there, untested here]

In place of removing a row with `0 < |c| < delta`, the row is kept with probability `p = |c|/delta`
and its coefficient is set to `sign(c) delta`, and otherwise it is removed. The expectation value
of every coefficient is then that of the propagation without cutoff and with the same length cap.
The implementation points were as follows.

- The uniform number is a hash of the key, the gate index and the seed, so that the decisions are
  reproducible.
- A partner below the cutoff is appended only if the rounding keeps it. A first version appended
  every partner and rounded after the gate, which held the peak at the count without cutoff and
  exceeded 13 GB.

On `4 x 4` at `W = 8` and cutoffs of `1e-4` to `1e-5`, the mean over 8 seeds agreed with the result
without cutoff within 1.5 standard errors, where the deterministic cutoff was off by up to 1.7e-3
per plaquette. The spread over seeds therefore gives an error bar for the cutoff error. It does
not cover the error of the length cap. The peak number of rows was 2 to 12 times that of the
deterministic cutoff at the same `delta`, and a deterministic cutoff one decade lower was the
cheaper way to a smaller error. The use here would be as an error bar on the `delta` dependence of
the correlator.

### 3.4 Mean-field frame

The largest gain in accuracy in StatePrep2D came from a change of the operator basis. The letters
`{I, sigma_a - b_a}` were used, with `b` the Bloch vector of the qubit in the state in which the
operator is evaluated, and the weight was counted in these letters. On `4 x 4` at `W = 5` the error
of the cost was 4.8e-3 in the Pauli basis, 1.7e-4 with `b = z` fixed, and 9.1e-6 with the frame
that follows the state through the circuit **[measured]**. The frame did not need to be accurate.

For a vacuum correlator the reference state is the vacuum at all times, and the frame is the fixed
one, `b = z`, which is the basis `{1, n, c, c^dag}`. With the exact pruning this is the Schrodinger
evolution of `<0| O`, which the settled decisions use as the exact reference. The measurement is
recorded here because it is evidence, from another system, for the size of the difference between
the Majorana basis and the vacuum basis at fixed length, which is one of the questions of this
project.

## 4. Parts that do not carry over as built

These were the design points before the engines were written. The choices are given at the beginning of this note.

### 4.1 Number of rotations per Trotter step

The engine scans every live row for every rotation. StatePrep2D had 192 to about 2400 rotations
per evaluation, and its cost was `rotations x rows`. Here one Trotter step has a rotation for every
monomial of `H_2`. The contact couples all `l, m` at each radius and the two-body penalty couples
all pairs of radii, and the step is repeated `T/dt` times. The number of rotations is therefore
larger by several orders of magnitude, and most rotations act on modes on which most rows have no
Majorana. A full scan per rotation is not expected to be affordable **[untested]**. Three options
are recorded.

1. **Occupancy mask.** The OR of all live keys is kept. A rotation whose generator has no index in
   common with the mask commutes with every row and is skipped without a scan.
2. **Rows grouped by support.** A list of rows per radial shell (or per mode) restricts the scan to
   the rows that share an index with the generator. The lists have to be maintained when rows are
   appended.
3. **Expand and merge over a block of commuting rotations.** All rotations of one block (for
   example the contact terms at one radius) are applied to each row, the outputs are collected, and
   equal keys are merged. This is the form of the earlier engine of StatePrep2D. Its merge kernel
   distributed the strings over buckets by the leading bits of their hash (as many buckets as keep
   about 1024 strings per bucket), and found the duplicates of each bucket with an open-addressing
   table, in parallel over the buckets. The order of the strings inside a bucket was kept, so the
   sums did not depend on the number of threads. For a circuit with few gates this form was 3 to 5
   times slower than the in-place form **[measured]**. It also needs more memory, since every string
   is expanded before the merge (a factor of two to three in the one pair of engines for which both
   forms were measured, at `W = 5` on `5 x 5` to `7 x 7`).

The settled Trotter scheme already notes that the quadratic part can be applied as an exact
orthogonal rotation of the Majoranas. That variant removes the quadratic rotations from this count
but maps one monomial to many, and needs the expand-and-merge form.

### 4.2 Representation of a monomial

StatePrep2D stored `ceil(n/64)` words per bit plane, 16 bytes per key for up to 64 qubits. Here
the number of Majoranas is `8 N_r (l_max + 1)^2`, so a bit mask has many words (for example 23
words for `N_r = 20`, `l_max = 2`), while a monomial has at most `k_max` indices. The alternative is
a sorted list of `k_max` 16-bit indices. With the list, the anticommutation test and the sign are
computed by a merge of two short sorted lists in place of population counts. The choice sets the
memory per row and the cost of the scan. The bit mask is used in `rlm3d/prop_rows.py`.

### 4.3 Language and external packages

The comparison of the Numba engine with PauliPropagation.jl (and with the GPU packages cuPauliProp
and PADO-Pauli) was proposed in StatePrep2D and was never made. No published throughput figure was
found. No existing propagation package is used in this project.

## 5. Findings on truncation that apply to the scans of `delta`, `k_max` and `dt`

All of the following are **[measured]** on the variational circuit. They are stated as expectations
to test, not as results for this project.

- **Rate in the weight.** The error of the cost fell by about a factor of 5 per unit of `W`, but
  not as a single exponential. The successive ratios on `4 x 4` from `W = 3` were 5.2, 3.2, 5.6,
  8.4 and 11.3.
- **The error is not a bound and has no fixed sign.** The contributions of different inputs changed
  sign at different `W`. In a scan of the cutoff at `W = 8` the energy density was -0.8519963,
  -0.8521047 and -0.8520835 at `c = 1e-6`, `1e-7` and `1e-8`, which is not monotonic.
- **Extrapolation failed.** Richardson and Aitken extrapolation in `W`, and extrapolation in `c`,
  did not reduce the error.
- **Cap against cutoff.** With a cutoff, the weight cap is nearly inactive at large `W`. At
  `c = 1e-6` the peak number of strings grew by 1.6 to 1.7 per unit of `W` at `W = 8`, while the
  error still fell by more than a factor of 10. At nearly equal string count (1.09e6 against
  0.90e6), the setting `W = 7`, `c = 1e-6` had an error 9 times smaller than `W = 6`, `c = 1e-7`.
  Raising the cap was therefore the cheaper direction.
- **The number of rows with a cutoff depends on the angles.** Without a cutoff the peak count was
  the same at all parameter values. With `c = 1e-6` it grew from 2.4e6 to 2.1e7 when the angles
  moved by 0.3, and the run exceeded 14 GB at a distance of 1.0. The cutoff removes strings only
  where the branching angles are small. Here the angles are proportional to `dt`, which is the
  reason `delta` and `dt` are scanned together, and the row budget of Section 2.6 is required for
  these scans.
- **A cap below the weight of the initial operator truncates the operator.** The Pauli expansion of
  `H` contained strings of weight 5, so `W <= 4` changed `H` itself. Here the initial operator has
  length 2 and the first quartic rotation gives length 4.
- **Derivatives are more sensitive than values.** A string created with a small angle `alpha` has a
  coefficient of order `alpha` and a derivative of order one, so a cutoff that was adequate for the
  energy was not adequate for its gradient. No gradient is computed in this project. The same
  argument applies to the dependence of the correlator on `dt`, in which case the comparison of two
  values of `dt` at fixed `delta` would carry a larger truncation error than either value
  **[untested]**.

## 6. Parts that are not carried over

The correlator has no variational parameters, and the couplings `C_S` and `C_T` are tuned on the
exact two-body correlator. The following parts of the StatePrep2D engine served the gradient and
the optimization and are not needed. Each is described in one paragraph so that it can be rebuilt
if a derivative of a propagated correlator (in `C_S`, `C_T` or `omega`) is wanted later.

- **Reverse-mode gradient.** The sets of rows were stored at checkpoints every `~sqrt(M)` gates.
  Each segment was recomputed from its checkpoint while every rotation recorded, per anticommuting
  row, the partner row, the sign and the old coefficient. The adjoint was pulled back through a
  rotation as `lambda_i = cos lambda_i' + s_i sin lambda_p'`, and the rotation added
  `sum_i [-2 sin c_i lambda_i' + 2 s_i cos c_i lambda_p']` to the derivative in its angle. The cost
  was about two propagations for all parameters. A proposed variant inverts the rotations in the
  reverse sweep in place of storing checkpoints (arXiv:2607.15184).
- **Discontinuity of the cutoff.** With a coefficient cutoff the kept set depends on the
  parameters, the result is only piecewise smooth, and the gradient with the decisions held fixed
  differed from the slope over a finite step. This is relevant to any fit or tuning that uses
  propagated correlators at neighboring parameter values.
- **Fixed string set.** A selection pass at a reference point stored the keys of every row kept
  after some gate. Later evaluations appended a partner only if its key was in the set and applied
  no cutoff, which made the result a smooth function of the parameters. The set had to be selected
  again as the parameters moved.
- **Derivative bound, tangents, importance maps.** Three rules that kept a row below the cutoff if
  its derivative (a bound, or exact directional derivatives) or its adjoint from the previous
  evaluation was large. The importance rule, `max(|c|, D) |lambda_prev| < eps`, gave the smallest
  gradient error per string.
- **Corrected optimizer.** The propagated cost with a constant and a linear correction from a
  reference evaluation was minimized inside a trust region. It replaced the tensor-network cost on
  `5 x 5` to `7 x 7`.
- **Product readout.** A first layer of single-qubit rotations was not propagated and was absorbed
  into a product-state readout (15 to 25% fewer strings). The Trotter circuit has no such layer.
- **Symmetry orbits and infinite-volume patches.** Only one term per orbit of a lattice symmetry
  was propagated, and gates outside the effective cone of a term were removed. The interpolating
  operator here is a single rotationally invariant source, and the basis has no translation
  symmetry. The use of rotational symmetry to reduce the rows (for example by propagating one `m`
  component) was not examined.

## 7. Literature recorded in StatePrep2D

The entries marked (read) were confirmed there from the abstract or the full text. The entries
marked (listing) were matched by title and number in search results only, and their content has to
be checked before they are cited.

- Begušić, Chan, arXiv:2409.03097 (read). Sparse Pauli dynamics in real time in 1D to 3D, xSPD.
- Begušić, Hejazi, Chan, arXiv:2306.04797 (listing). Begušić, Chan, arXiv:2306.16372 (listing).
  Begušić, Gray, Chan, arXiv:2308.05077 (listing). Sparse Pauli dynamics.
- Rudolph et al., arXiv:2505.21606 (read). Review and PauliPropagation.jl.
- Angrisani et al., arXiv:2409.01706 (listing). Average-case guarantee for weight truncation.
- Shao, Cheng, Liu, arXiv:2510.22311 (read). Operator stabilizer entropy and Top-K truncation, a
  truncation with bounded memory.
- Rakovszky, von Keyserlingk, Pollmann, arXiv:2004.05177 (listing). Dissipation of high-weight
  operators in place of removal (DAOE).
- Pérez, Wójtowicz, Plenio, arXiv:2609.12840 (read). State-adapted mean-field projection.
- Teng, Chang, Rudolph, Holmes, arXiv:2512.12094 (read). Merging of strings over symmetry orbits.
- Loizeau, Peacock, Sels, arXiv:2410.09654 (listing). PauliStrings.jl.
- Lin, Granet, Hémery, Dreyer, arXiv:2607.15184 (read, first part). Reverse mode by inversion.
- Zhang et al., arXiv:2607.17804 (read, first half). Gradient error under truncation and unbiased
  path sampling.
- Software: PauliPropagation.jl (read, README), cuPauliProp (read, API index only), PADO-Pauli,
  arXiv:2610.17755 (read), `qiskit-addon-obp` (listing), which truncates against an explicit error
  budget.

No reference on Majorana propagation was collected in StatePrep2D. The literature for it was
searched on 2026-12-24 (`reports/path_propagation/literature.md`).
