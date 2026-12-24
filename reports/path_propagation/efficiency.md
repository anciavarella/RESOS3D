# Code efficiency of the operator (path) propagation engines of RESOS3D

Analyst: code efficiency. Date: 2026-12-24. Repository state: commit `731d526` (read only, nothing was edited, committed, or installed).

All scripts and logs of this report are in `reports/path_propagation/scripts/efficiency/`. They are run with
`. ./env.sh` (sets `PYTHONPATH=/home/user/RESOS3D`, `OMP_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`, and a Numba cache directory in the work directory).

Labels used below: **[measured]** = run by me in this session (script named), **[data]** = read from a named file of the repository,
**[inferred]** = follows from measured numbers or from the code by an argument that is stated, **[estimate]** = not measured.

---

## 0. Summary of the findings

1. The limits of the Stage 3 data are limits of the wall time of the Python dictionary engine and not of memory. Every row "not reached" of `data/stage3_error.csv`
   has `stopped = TimeBudgetExceeded` after at most 60 s and at most 43,392 rows; the budget of 2,000,000 rows was never reached **[data]**.
2. A Numba prototype of the Majorana engine (`fastmaj.py`, 370 lines, one thread) reproduces `prop_dict.py` to rounding (correlator, number of rows, number and weight of
   removed rows) and is 44 to 60 times faster at the settled size **[measured]**. With it the settled size (`l_max = 1`, `N_r = 5`) was run further than in Stage 3
   **[measured]**: with `delta = 1e-4` the number of rows saturates at 1.6e4 and the error is 1.1 at `t >= 0.2`; with `delta = 1e-5` the error exceeds 10 percent at
   `t = 0.045` with 3.1e5 rows, and the rows grow by a factor 1.2 to 1.5 per step. The conclusion of Stage 3 is therefore confirmed by a measurement and no longer
   rests on an extrapolation, and a faster engine alone does not rescue the Majorana propagation at this size.
3. At the settled size 99.0 percent of the anticommuting (row, rotation) events produce a partner that is below `delta` and is discarded when it is created
   **[measured]**. This is where the time goes (hash lookups for partners that are never stored), and it is the reason for the `delta/dt` dependence of Stage 3.
4. The exact application of `H_1` does not help: the Trotter error is dominated by the commutator of `H_1` with `H_2` (the error decreases by 3 percent at `a = 2 fm`
   and by 17 percent at `a = 1 fm` with an exact `exp(-i H_1 dt/2)`), and the quadratic rotations are 2.8 percent of the rotations **[measured]**.
5. A fourth-order product of the existing step gives a 24 times (`a = 2 fm`) and 8 times (`a = 1 fm`) smaller Trotter error at an equal number of rotations
   **[measured, exact two-nucleon sector, no truncation]**.
6. Two inexpensive defects of the exploratory operator code cost factors of 20 to 50: the rank cutoff in `evolve_annihilator` is applied after a factor and not when a
   product is created (51 times at 20 modes), and `prop_opbasis.compile_step` takes 2.4 ms per term (131 s at `l_max = 2`, `N_r = 5`) **[measured]**.
7. State-vector-equivalent engine (`prop_numba.py`): parity is conserved and is not part of the sector, so half of the states and 41 to 56 percent of the stored pairs are never
   used **[measured]**; the preparation time is dominated by dense operations in `hamiltonian.py` and `ope.py` that are repeated for every pair of radii **[measured]**.

---

## 1. What the engines do and where the time goes

### 1.1 Majorana dictionary engine (`rlm3d/prop_dict.py`) — genuinely truncated operator propagation

- Structure. A Python `dict` from an arbitrary-precision integer bit mask to a complex coefficient. `rotate` (`prop_dict.py:66-83`) scans **all** rows for every rotation
  (`prop_dict.py:69`), then updates pairs in place. With `cut="rotation"`, `truncate` (`prop_dict.py:86-93`) scans all rows again after every rotation that changed a row
  (`prop_dict.py:194-195`), and every removed row costs three `getattr`/`setattr` pairs in `TruncationRecord.remove` (`records.py:43-47`).
- Complexity. Per step `2 x R x N` row visits, with `R` rotations per step and `N` rows. No index of rows by support, no truncation at the append (a partner is inserted into the
  dictionary and removed by the next cleanup).
- Counts at the settled size **[measured, `prof_dict.py`, and the count script in Section 6]**: 2,869 factors and 20,768 rotations per step. 19,112 rotations are in 2,579 "pair" factors on
  4 modes (7.4 rotations per factor), 1,240 in the 2 density factors (support: all 80 modes), and 416 in the one-body factors. 576 rotations are quadratic (2.8 percent).
  The median `|sin 2 theta|` of the quartic rotations is 9.6e-4 (largest 0.0136), and of the quadratic ones 0.018 (largest 0.082), for `dt = 0.005`.
- Throughput **[measured, `prof_dict.py`]**:

  | case | rows | time in `rotate` | time in `truncate` | row visits per second (both) | anticommuting fraction |
  |---|---|---|---|---|---|
  | `l_max = 0`, `N_r = 3`, `delta = 1e-4`, 40 steps | 4,874 | 262 ns per visit | 237 ns per visit | 2.0e6 | 0.376 |
  | `l_max = 1`, `N_r = 5`, `delta = 1e-4`, 2 steps | 2,212 | 122 ns per visit | 125 ns per visit | 4.0e6 | 0.087 |

  The cleanup scan is 47 to 51 percent of the run time. At the settled size one step takes 9 to 11 s at about 2,100 rows (8.6 s for the first step, 19.8 s for two).
- Memory **[measured]**: 132 bytes per row for a dictionary with 160-bit keys.
- Setup **[measured, script in Section 6]**: `trotter_step` (Majorana expansion in pure Python, `majorana.py:35-46` and `15-28`) takes 0.5 s at `l_max = 1`, `N_r = 5` and 8.0 s at
  `l_max = 2`, `N_r = 5` (330,548 rotations). `compile_step` takes 0.05 s and 1.3 s. This is not a limit at present.

### 1.2 Dictionary engine in `{1, c, c^dag, c^dag c}` (`rlm3d/prop_opbasis.py`), and `evolve_annihilator` (`rlm3d/factorized.py:194-209`) — genuinely truncated when the operator contains `c^dag`

- Structure. `apply_term` (`prop_opbasis.py:121-137`) scans all products for every fermion term (`prop_opbasis.py:124`), removes the changed ones, and adds their images (expand and merge).
- Throughput **[measured, `prof_opbasis.py`]**: 390 to 620 ns per visited product and 0.9 to 1.2 microseconds per changed product.
  **[data]** `data/stage5_error.csv`: the run without `w_max` at the settled size with `delta = 1e-4` reached `t = 0.01` (2 steps) in 30 s with 10,494 rows (peak 27,172).
- Setup **[measured]**: `compile_step` takes 10.6 s for the 4,327 terms of the settled size and 130.8 s for the 56,637 terms of `l_max = 2`, `N_r = 5` (2.3 to 2.4 ms per term). The
  table of a term is rebuilt in Python for all `4^m` local products (`prop_opbasis.py:88-113`) although `local_action` is cached. The time is not part of the `wall_time` of
  `data/stage5_error.csv` (43 s for 3S1), which starts inside `propagate`.
- `evolve_annihilator` removes the products above `r_max` only after a complete factor (`factorized.py:206-208`). Inside the density factor the number of products grows
  far above the number that is kept. **[measured, `rank_at_append.py`]** with the cutoff applied when a product is created the result is identical (difference 0) and the time is

  | modes | `r_max` | steps | products | `evolve_annihilator` | cutoff at creation | ratio |
  |---|---|---|---|---|---|---|
  | 12 (`l_max = 0`, `N_r = 3`) | 2 | 3 | 111 | 0.20 s | 0.01 s | 20 |
  | 20 (`l_max = 0`, `N_r = 5`) | 2 | 3 | 505 | 2.97 s | 0.06 s | 51 |
  | 20 | 3 | 1 | 4,572 | 0.04 s | 0.03 s | 1.2 |

  The case with 32 modes (`l_max = 1`, `N_r = 2`, `r_max = 2`, one step) did not finish in `evolve_annihilator`: the process ended without a result within my limit of 500 s, and the kernel reported a process killed for lack of memory in this period (15 GB shared by all jobs). It has no line in `rank_at_append.log`, and the form with the cutoff at creation was therefore not timed at this size.
  The cutoff at creation is exact because a product of rank `r` only produces products of the same or a larger rank (docstring of `factorized.py`, lines 1 to 7).

### 1.3 `factorized.py`, `pair_blocks.py`, `pair_powers.py`, `pair_exponent.py` — truncated operators, evaluated without a propagation

These modules do not propagate operator strings. They obtain the matrix elements of the evolved operator between sectors of fixed particle number from exact evolutions
(dense diagonalization or Chebyshev expansion), subtract the terms of lower rank, and truncate afterwards. PLAN.md states this ("lower estimate"). The costs are:

- `pair_powers.py` **[measured, `prof_powers.py`]**, `a = 2`, `N_r = 12`, `l_max = 0`, 4 pairs, rank 4, 20 steps of `dt/2 = 0.025`: exact state 8.1 s, `coefficients` 25.5 s, products
  (`power`, one rank) 35.5 s. In `coefficients` the matrix on the side with fewer nucleons is evolved again from time zero at every step (`pair_powers.py:146`), so the time
  per step grows linearly: 0.73 s at step 1 and 1.95 s at step 20. In `evolve` (`pair_powers.py:92-108`) 12.3 s of 20.8 s are NumPy arithmetic of the Chebyshev recursion (temporaries)
  and 7.4 s are the sparse products.
- `pair_blocks.py`: dense `eigh` of every `(M, parity)` block of four nucleons (`pair_blocks.py:97`) and dense storage of `R_4` with `D^2 P^2` complex numbers per block
  (`pair_blocks.py:147-159`). For `l_max = 1`, `N_r = 5` this is `400 x 36,100 x 16 B = 231 MB` per block and 45 blocks **[inferred from the shapes]**.
- `factorized.py`: dense arrays `dim^4` and `DENSE_MAX = 5000` for the diagonalization.

### 1.4 Fast engine `rlm3d/prop_numba.py` — state-vector-equivalent engine

- Kernel `_step` (`prop_numba.py:173-200`): one rotation of two amplitudes per stored pair `(I, J)`, 8 bytes per pair, one thread. **[data]** `data/stage4_speed.csv`: 7e7 to 1.9e8 rotations per second
  for `A >= 3`. **[measured, `prof_setup.py`]** 9.3e7 (`A = 3`, `l_max = 2`, `N_r = 5`) and 1.05e8 (`A = 3`, `l_max = 3`, `N_r = 5`) while other jobs were running.
- Preparation **[measured, `prof_setup.py` and cProfile]**, `A = 3`, `l_max = 3`, `N_r = 5` (the row "11 s" of the Stage 4 table): `two_body_terms` 8.98 s, `two_body_groups` 0.32 s,
  `NucleonBasis.compile` 2.49 s (of which `pairs` 0.83 s), basis 0.06 s. Inside `two_body_terms`: `_terms_from_pairs` (`hamiltonian.py:97-103`) 4.7 s for 15 calls, each on a dense
  `4096 x 4096` matrix (`np.abs(W - W.T)`, `np.triu`, `np.nonzero`), `same_radius_terms` 1.7 s, `einsum` in `assemble` 1.7 s. The work is repeated for each of the
  `N_r (N_r + 1)/2` pairs of radii (`hamiltonian.py:141-152`) although the penalty matrix of a pair of radii is `unit x n x n'`.
- With one pion exchange, `l_max = 2`, `N_r = 5` **[measured, cProfile]**: `two_body_terms` 7.1 s, of which 4.0 s are 14,464 small `einsum` calls in `ope.spatial` (`ope.py:61-86`). The
  angular tensors do not depend on the radii and are rebuilt for every pair of radii; only the coefficients `vk`, `tk`, `r1^2`, `r2^2`, `r1 r2` depend on them.
- Sectors **[measured, script in Section 6]**: the sector is `(M_L, 2 S_z, 2 T_z)` or `(2 J_z, 2 T_z)` (`prop_numba.py:24-34`). Parity is conserved by every term (no stored pair connects states of different
  parity), and the states reached from the source are exactly those of one parity:

  | `A`, `l_max`, `N_r` | states | one parity (= reached) | pairs | pairs inside this parity |
  |---|---|---|---|---|
  | 3, 1, 5 | 3,700 | 1,850 | 29,460 | 15,185 |
  | 4, 1, 3 | 8,154 | 4,374 | 104,124 | 56,712 |
  | 3, 2, 3 | 5,652 | 2,952 | 77,223 | 40,506 |
  | 3, 1, 3 with one pion exchange | 1,647 | 756 | 39,930 | 17,481 |
  | 2, 2, 5 | 950 | 550 | 6,605 | 3,925 |

  The column `reached` of `data/stage4_speed.csv` shows the same ratio (1,850 of 3,700; 13,750 of 26,275; 110,500 of 210,850; 520,675 of 1,025,675) **[data]**.

---

## 2. New measurements with the prototype `fastmaj.py`

The prototype is a scratch file and not a proposal for the final code. Structure: rows in flat arrays (`uint64` key words, complex coefficient, flag), open-addressing hash index,
in-place update of pairs, partner tested against `delta` before it is stored, cleanup of the changed rows only, and optionally one scan per factor that selects the rows which
share an index with the support of the factor ("prefilter").

**Validation [measured, `test_fastmaj.py`].** Against `prop_dict.propagate` at equal settings, for `(l_max, N_r, delta, cut)` = (0, 2, 0, rotation), (0, 2, 1e-4, rotation), (0, 2, 1e-4, factor),
(0, 3, 1e-4, rotation), (1, 1, 1e-4, rotation), (1, 1, 1e-3, factor), (1, 5, 1e-4, rotation), with and without the prefilter: the largest difference of the correlator is between 0 and 1.4e-15,
and the final rows, the number of removed rows, and the removed weight are equal in every case. The exact reference is reached through the dictionary engine, which
`tests/test_prop_dict.py` compares with the exact Trotter evolution. The prototype also reproduces the row `l_max = 1, N_r = 5, delta = 1e-4, t = 0.02` of `data/stage3_error.csv`
(3,112 rows, largest error 1.686e-01) and the values 0.78, 0.44, and 0.033 of the table of Stage 3 for `l_max = 0`, `N_r = 2`.

**Speed [measured, `events.py`, `bench_fastmaj.py`].** Settled size, `delta = 1e-4`, `cut = rotation`, 20 steps (3.1e9 row visits in the full scan):

| engine | time | relative |
|---|---|---|
| `prop_dict.py` (from 4.0e6 visits per second, measured on 2 steps) | about 780 s | 1 |
| prototype, full scan per rotation | 17.6 s | 44 |
| prototype, one scan per factor | 13.1 s | 59 |

For the first 4 steps: dictionary engine about 45 s (19.8 s measured for two steps; in `data/stage3_error.csv` the run completed 4 steps within its budget of 50 s), prototype 2.4 s and 0.84 s (first version `fastmaj_v1.py`, before two micro-optimizations).
A bare parity scan over three key words costs 0.9 to 1.3 ns per row (`scanfloor.py`), and the prototype spends 6 to 12 ns per visited row and 49 to 66 ns per anticommuting
row, so a tuned kernel has further headroom (Section 3, proposal 1).

**Types of events [measured, `events.py`].** Settled size, `cut = rotation`:

| `delta` | steps | anticommuting (row, rotation) events | pairs updated | partners stored | partners below `delta` at creation |
|---|---|---|---|---|---|
| 1e-4 | 20 | 2.667e8 | 1.665e6 (0.6 %) | 5.7e4 (0.02 %) | 2.641e8 (99.0 %) |
| 1e-5 | 4 | 2.422e8 | 1.934e6 (0.8 %) | 1.69e5 (0.07 %) | 2.391e8 (98.7 %) |

**Settled size, further in time [measured, `bench_fastmaj.py`, `settled.csv`, `run_1e-4.log`, `run_1e-5.log`].** 3S1, `dt = 0.005`, `cut = rotation`, error against the exact evolution with the same
Trotter circuit (largest error up to `t`), kernel time of one thread while other jobs were running.

| `delta` | `t` | rows | largest error | kernel time (s, cumulative) |
|---|---|---|---|---|
| 1e-4 | 0.02 | 3,112 | 0.17 | 0.8 |
| 1e-4 | 0.05 | 6,948 | 0.41 | 5 |
| 1e-4 | 0.1 | 11,848 | 0.50 | 23 |
| 1e-4 | 0.2 | 14,568 | 1.1 | 86 |
| 1e-4 | 0.5 | 16,132 | 1.1 | 253 |
| 1e-4 | 0.825 | 15,314 | 1.1 | 402 (stopped by my time limit) |
| 1e-5 | 0.005 | 15,832 | 5.5e-4 | 0.9 |
| 1e-5 | 0.02 | 68,428 | 0.028 | 20 |
| 1e-5 | 0.03 | 147,600 | 0.048 | 91 |
| 1e-5 | 0.045 | 305,767 | 0.12 | 308 |
| 1e-5 | 0.05 | 358,386 | 0.17 | 463 (stopped by my time limit) |

These rows fill the cells "not reached" of the table of Stage 3 up to the times given.

**Position of the cutoff [measured, `cut_placement.py`].** `step` removes rows only at the end of a Trotter step. `two:10` uses `delta/10` after every rotation and `delta` at the end of the step,
which bounds the rows inside a step.

| size | `delta` | cut | largest error | rows (mean over steps) | rows inside a step (peak) |
|---|---|---|---|---|---|
| `l_max = 0`, `N_r = 2`, `T = 1` | 1e-4 | rotation | 0.78 | 3,229 | 4,160 |
| | 1e-4 | factor | 0.44 | 3,354 | 7,936 |
| | 1e-4 | step | 0.075 | 5,059 | 8,192 |
| | 1e-4 | two:10 | 0.077 | 5,009 | 7,649 |
| | 1e-5 | rotation | 0.033 | 6,449 | 7,674 |
| | 1e-5 | step | 0.0032 | 6,583 | 8,192 |
| `l_max = 0`, `N_r = 3`, error up to `t = 0.1` | 1e-4 | rotation | 0.107 | 3,616 | 9,609 |
| | 1e-4 | two:10 | 0.043 | 15,326 | 99,960 |
| | 1e-5 | rotation | 0.021 | 42,564 | 151,615 |
| | 1e-5 | two:10 | 0.0034 | 110,402 | 645,803 |
| `l_max = 1`, `N_r = 5`, up to `t = 0.06` | 1e-4 | two:10 | 0.23 | 34,463 (68,479 at the end) | 488,165 |

At `l_max = 0`, `N_r = 2`, where nearly all 8,192 monomials are stored in every case, the cutoff at the end of the step has a ten times smaller error. At `N_r = 3` the gain at an equal
number of stored rows is between 1 and 3.4 (the error of the cutoff per rotation scales as rows^(-0.65) between the two values of `delta`, which gives 0.042 at 15,326 rows and 0.012 at 110,402 rows).
At the settled size the run `two:10` with `delta = 1e-4` took 517 s for 12 steps and has an error of 0.23 at `t = 0.06`, which is the cost and the accuracy of the cutoff per
rotation with `delta = 1e-5` (463 s for 10 steps, error 0.17 at `t = 0.05`, increasing by a factor 1.35 per step). The position of the cutoff is therefore not a remedy at the settled size.
With `dt = 0.0025` the error of the cutoff per step is still larger than with `dt = 0.005` at equal `delta` (0.21 against 0.075 at `1e-4`), so the dependence on `delta/dt` remains.
The same ordering is in `data/explore_dd_propagation.csv` for the sparse state of four nucleons (`N_r = 6`, `l_max = 1`: at `delta = 1e-4` the relative error is 0.026 with `cut = rotation` and 0.0023 with `cut = step`) **[data]**.

**Trotter error [measured, `trotter_split.py`, `trotter_order4.py`].** Two nucleons, 3S1, exact matrices of the sector, largest error of the correlator up to `T = 1` against the evolution in continuous time.

| `a`, `N_r`, `l_max` | `dt` | step of the code | exact `exp(-i H_1 dt/2)`, Trotter for `H_2` | both exponentials exact |
|---|---|---|---|---|
| 2, 5, 1 | 0.02 | 4.76e-2 | 4.63e-2 | 3.75e-2 |
| 2, 5, 1 | 0.005 | 2.98e-3 | 2.90e-3 | 2.34e-3 |
| 1, 10, 1 | 0.01 | 1.13e-1 | 9.3e-2 | 8.4e-2 |
| 1, 10, 1 | 0.0025 | 7.57e-3 | 6.35e-3 | 5.54e-3 |

| `a`, `N_r`, `l_max` | second-order stages per MeV^-1 | second order (`dt`, error) | fourth order `S2(s dt)^2 S2((1-4s) dt) S2(s dt)^2` (`dt`, error) |
|---|---|---|---|
| 2, 5, 1 | 50 | 0.02, 4.8e-2 | 0.1, 1.7e-2 |
| 2, 5, 1 | 100 | 0.01, 1.2e-2 | 0.05, 1.7e-3 |
| 2, 5, 1 | 200 | 0.005, 3.0e-3 | 0.025, 1.3e-4 |
| 1, 10, 1 | 100 | 0.01, 1.1e-1 | 0.05, 2.1e-1 |
| 1, 10, 1 | 200 | 0.005, 3.0e-2 | 0.025, 1.1e-2 |
| 1, 10, 1 | 400 | 0.0025, 7.6e-3 | 0.0125, 9.2e-4 |

---

## 3. Proposals

### A. Genuinely truncated operator propagation

#### A1. Fast engine for sparse operator propagation (Majorana monomials first, then strings of `{1, c, c^dag, c^dag c}`)

- **What to change.** New module (for example `rlm3d/prop_rows.py`) next to `prop_dict.py`, with the interface of `prop_dict.propagate` (`prop_dict.py:158`) and the records of `records.py`.
  The elements, in the order of their measured value:
  1. Flat rows (`uint64` words, complex coefficient, flag) and a hash index in place of the dictionary (`PROPAGATION_OPTIMIZATIONS.md`, 2.1, 2.3, 2.4).
  2. The partner is tested against `delta` before it is stored (2.2), and the cleanup visits only the rows that a rotation changed, in place of `truncate` over all rows (`prop_dict.py:86-93`, `194-195`).
  3. One scan per factor for the rows that share an index with the support of the factor; the rotations of the factor visit only these rows and the partners created in the factor.
  4. A hash that is linear under XOR (one random 64-bit word per Majorana index, the hash of a row stored with the row). The hash of the partner is then `hash(row) xor hash(Q)` and
     no key word is read to compute it. The sign (9 population counts) is computed only when a partner is stored or a pair is updated.
  5. Only the words of the key in which the generator is nonzero enter the parity test and the XOR.
  6. A layout parameter for the letters of a row, so that the same storage, index, and records serve the basis `{1, c, c^dag, c^dag c}` with two bit planes and the action table of `prop_opbasis.local_action` (A2).
- **Evidence.** Prototype with elements 1 to 3: 44 times (full scan) and 59 times (scan per factor) faster than `prop_dict.py` at the settled size, with identical results **[measured]**.
  99 percent of the events are partners below `delta` **[measured]**, so element 2 removes an insertion and a deletion for nearly every event. The scan per factor matters because the rows that share an index
  with a rotation are 16 percent (`share_fraction` in `data/stage3_rows.csv`) **[data]**; it gave a factor 2.9 for the first 4 steps and 1.3 for 20 steps **[measured]**. Elements 4 and 5 are **[estimate]**:
  the prototype needs 49 to 66 ns per anticommuting row and 6 to 12 ns per visited row, against 1 ns for a bare scan.
- **Expected gain.** 44 to 60 times over the dictionary engine is measured. A further factor 2 to 4 from elements 4 and 5 is an estimate (basis: time per event against the cost of one table probe, and
  the scan floor of 1 ns per row). The gain grows with the number of key words (6 words at `l_max = 2`, `N_r = 5`).
- **Cost.** 2 to 3 days for the Majorana form with tests, 1 to 2 days more for the second basis. The prototype needed two corrections that the tests must cover: a row that is created or
  removed inside a rotation must not be visited again by the same rotation, and a removed partner of an updated pair must not be treated as absent.
- **Smallest validation.** (i) Agreement with `prop_dict.propagate` to rounding at equal `delta`, `k_max`, and `cut` for `l_max = 0`, `N_r = 2, 3` and `l_max = 1`, `N_r = 1`, including the number of removed
  rows and the removed weight. (ii) Without truncation, agreement with `PairBasis.trotter_correlator` to `1e-11` at `l_max = 0`, `N_r = 2` (all 8,192 monomials). Both exist in `test_fastmaj.py` in the work directory.
- **Risks.** The engine does not change the number of rows. At the settled size with `delta = 1e-5` it moves the reachable time from `t = 0.005` (one step in 55 s, `data/stage3_error.csv`) to `t = 0.05` (10 steps in 463 s), and the error is 0.17 there.
  Its value is that every change of the truncation rule or of the basis that the other analysts propose can be tested at the settled size in minutes, and that the cost of the Majorana propagation
  for `A > 2` (a goal of `CLAUDE.md`) can be measured beyond 12 modes.
- **Type.** Genuinely truncated operator propagation.

#### A2. Rank cutoff at creation, cached term tables, and the fast engine for operators with `c^dag`

- **What to change.** (a) In `evolve_annihilator` (`factorized.py:194-209`) skip an image with more than `r_max` operators `c` inside the loop of `apply_term` (`prop_opbasis.py:130-136`), by an optional
  argument of `apply_term`. (b) In `compile_term` (`prop_opbasis.py:88-113`) cache the part that does not depend on the modes and the angle (the lists `ops`, the pattern of `odd`, the nonzero entries of
  `local_action`) per `(m, cre positions, ann positions)`, and build the table of a term with array operations; or store per term only the modes, the pattern, and the 4 or 6 functions of the angle. (c) Element 6 of A1.
- **Evidence.** (a) 20 and 51 times faster with identical products at 12 and 20 modes **[measured, `rank_at_append.py`]**; the run with 32 modes did not finish within 500 s in the present form.
  (b) 2.3 to 2.4 ms per term, 10.6 s at the settled size and 130.8 s at `l_max = 2`, `N_r = 5` **[measured]**. (c) 390 to 620 ns per visited product and a full scan per term **[measured]**; `data/stage5_error.csv` has
  2 steps in 30 s at 10,494 rows **[data]**.
- **Expected gain.** (a) 20 to 50 times for `r_max = 2` (measured), larger at more modes. (b) compile time below 1 s (estimate: one table per pattern in place of one per term; the settled size has 4,327 terms and a few tens of patterns).
  (c) 30 to 60 times (estimate, from the measured ratio of A1).
- **Cost.** (a) one hour with a test. (b) half a day. (c) see A1.
- **Smallest validation.** (a) Equality of the dictionaries with the present `evolve_annihilator` on 8 and 12 modes, and the existing test `test_truncated_product_against_the_dictionary_engine`
  (`tests/test_factorized.py:55`), which compares with `FourNucleons.factorized`. (b) Equality of the compiled tables with the present ones, and `tests/test_prop_opbasis.py`.
- **Risks.** None for (a) and (b). For (c) the number of coefficients of rank 3 and 4 is the limit (1.0e7 and 5.5e8 at `N_r = 5`, `l_max = 1`, `data/explore_dd_counts.csv`), not the speed.
- **Type.** Genuinely truncated operator propagation (operators that contain `c^dag`, used in products of separately evolved operators).

#### A3. Two-sided Trotter evolution of the blocks of a rank-truncated operator, and two repairs of `pair_powers.py`

- **What to change.** The matrix elements of an operator between `k - q` and `k` nucleons evolve as `U_(k-q)^dag M U_k`. For `factorized.py`, `pair_blocks.py`, and `pair_powers.py` apply the compiled step of
  `prop_numba.py` (`NucleonBasis.compile`, `_step`) to the rows and the columns of `M` in place of the dense diagonalization (`pair_blocks.py:97`, `factorized.py:104`, `DENSE_MAX`) or the Chebyshev expansion.
  In `pair_powers.coefficients` (`pair_powers.py:138-154`) evolve both sides by one step per time in place of evolving the side with fewer nucleons from time zero (`pair_powers.py:146`).
  In `evolve` (`pair_powers.py:92-108`) write the recursion without temporaries (in-place or a Numba kernel).
- **Evidence.** `coefficients` grows from 0.73 s to 1.95 s per step over 20 steps and takes 25.5 s; 12.3 of 20.8 s in `evolve` are NumPy arithmetic **[measured, `prof_powers.py`]**.
  The dense `eigh` and `R_4` limit `pair_blocks.py` to `l_max = 1`, `N_r = 4` **[inferred from shapes; PLAN.md lists no larger size]**.
- **Expected gain.** For 80 steps (`T = 4`, `dt = 0.05`) the time of `coefficients` extrapolates to about 260 s against about 55 s with the incremental form, a factor 4 to 5 (estimate from the linear growth).
  The Chebyshev arithmetic gives up to a factor 2 in `evolve` (estimate). The two-sided Trotter form removes the `O(D^3)` diagonalization and gives the operators of the same circuit as the references.
- **Cost.** Incremental evolution: 2 hours. Two-sided Trotter evolution: 2 days, since the sectors of `pair_powers.py` are ordered differently from `NucleonBasis`.
- **Smallest validation.** The existing tests `tests/test_pair_powers.py` (products against `NucleonPairs` for ranks 2 to 5, `1e-10`, and the exact evolution for four pairs) and `tests/test_pair_blocks.py`.
  For the Trotter form the comparison is with the exact evolution after the extrapolation in `dt^2`.
- **Risks.** This is the machinery of the state-vector-equivalent engine applied to the two indices of an operator. The truncation is that of the operator method (rank), and a cutoff `delta` on matrix
  elements is not the cutoff on normal ordered coefficients of `pair_blocks.truncated_product`. The reviewer should decide whether this counts as path propagation. The physical limit of the
  products of pairs (accuracy only for `epsilon >= 4 MeV`, PLAN.md) is not changed.
- **Type.** Truncated operator method, evaluated with state-vector-equivalent kernels.

#### A4. Fourth-order Trotter product

- **What to change.** A function next to `symmetric_order` (`trotter.py:89-97`) that returns the five second-order steps with the times `s dt, s dt, (1 - 4 s) dt, s dt, s dt`, `s = 1/(4 - 4^(1/3))`. Every engine accepts
  it as it is, since a step is a list of (factor, time) and the middle time is negative.
- **Evidence.** Tables of Section 2 **[measured, exact two-nucleon sector]**: at the cost of the settled `dt = 0.005` the error is 1.3e-4 in place of 3.0e-3 (`a = 2 fm`), and at the cost of `dt = 0.0025` it is 9.2e-4 in place of 7.6e-3
  (`a = 1 fm`). For an error of 3e-3 at `a = 2 fm` about 90 stages per MeV^-1 are sufficient in place of 200.
- **Expected gain.** 2 times fewer rotations at an error of a few 1e-3 and 8 to 24 times smaller error at equal cost (measured without truncation). With truncation the angles of a stage are 2 to 5 times larger, which
  is the favorable direction of the measured dependence on `delta/dt` (Stage 3), and the extrapolation in `dt^2` is not required, which PROPAGATION_OPTIMIZATIONS.md, Section 5, expects to be unreliable with a cutoff. Both points are **[untested]**.
- **Cost.** Half a day with tests.
- **Smallest validation.** Fourth-order convergence against `expm` in the two-nucleon sector (the script `trotter_order4.py`), then the Majorana engine with `delta` at `l_max = 0`, `N_r = 2, 3` at equal numbers of rotations.
- **Risks.** At a coarse step the fourth-order product is worse (0.21 against 0.11 at `a = 1 fm`, 100 stages). The negative time step returns weight to rows, so the row count with a cutoff has to be measured.
- **Type.** Both (it changes only the list of rotations).

#### A5. Repairs of `prop_dict.py` if A1 is postponed

- **What to change.** `truncate` only on the rows changed by the rotation (`rotate` already has the list `anti`, `prop_dict.py:69`), test of the partner before `op[B] = ...` (`prop_dict.py:77-78`), and local counters in place of `TruncationRecord.remove` (`records.py:43-47`).
- **Evidence.** `truncate` is 47 to 51 percent of the time **[measured, `prof_dict.py`]**, and 99 percent of the new partners are removed at once **[measured]**.
- **Expected gain.** 2 times (measured share of the cleanup). **Cost.** 2 hours. **Validation.** The existing `tests/test_prop_dict.py` and equality of the records with the present engine.
- **Risk.** The semantics of `cut="rotation"` must stay "all rows below `delta` after the rotation": the first cleanup has to visit all rows of the source once.
- **Type.** Genuinely truncated operator propagation.

#### A6. Cutoff at the end of a step with a second, smaller cutoff inside the step

- **What to change.** A third value of `cut` in the fast engine: `delta/10` at creation and after a rotation, `delta` on all rows at the end of the step.
- **Evidence.** Table of Section 2 **[measured]**: 10 times smaller error at `l_max = 0`, `N_r = 2`; 1 to 3.4 times at equal rows at `N_r = 3`; no gain at equal cost at the settled size.
- **Expected gain.** Between none and 3 times in the error at equal stored rows; the rows inside a step are 5 to 7 times the stored rows.
- **Cost.** One hour once A1 exists. **Validation.** Against the exact Trotter evolution at `l_max = 0`, `N_r = 2, 3`, as in `cut_placement.py`.
- **Risk.** It is worth a test only together with a change of the basis or of the truncation rule, since alone it does not change the result at the settled size.
- **Type.** Genuinely truncated operator propagation.

### B. State-vector-equivalent engine (`prop_numba.py`); to be ranked separately

#### B1. Parity in the sector

- **What to change.** `quantum_number_codes` and `NucleonBasis.__init__`/`pairs` (`prop_numba.py:24-34`, `233-247`, `263-295`): keep only the states with the parity of the source, and in `pairs` select the spectators by
  code and parity. The code is additive and parity is a sum modulo 2, so parity needs a second key in the sort of the spectators (`prop_numba.py:277-282`).
- **Evidence.** Table of Section 1.4 **[measured]** and the column `reached` of `data/stage4_speed.csv` **[data]**. PLAN.md, "Propagation of the product of four annihilation operators", already notes that half of the nonzero
  coefficients at `l_max = 3` are rounding errors that a symmetry forbids.
- **Expected gain.** 2 times fewer states and amplitudes, 41 to 56 percent fewer stored pairs (memory 8 bytes per pair), and less than 2 times in the step time, since the kernel already skips pairs of zeros (`prop_numba.py:189`).
- **Cost.** Half a day. **Validation.** `tests/test_prop_numba.py` (full Fock space on 8 modes, pair evolution to `1e-11`), with identical correlators before and after.
- **Risk.** With the cutoff `l <= Lambda r` (mask) parity is still conserved; a source of mixed parity would need both sectors.

#### B2. Construction of the terms without dense matrices per pair of radii

- **What to change.** `two_body_terms` (`hamiltonian.py:133-153`): determine the nonzero pattern of the penalty once from `unit` and scale the coefficients by `n n'` in place of calling `different_radii_terms`
  on a dense `d^2 x d^2` matrix for every pair of radii; build `contact_matrix` in the same way from one angular tensor. `ope.spatial` (`ope.py:61-86`): cache the tensors `two(A, B)` per `(k, kappa, q, mu)`, which
  do not depend on the radii, and form the linear combination with `vk`, `tk`, `r1^2`, `r2^2`, `r1 r2` on the nonzero pattern only.
- **Evidence.** 8.98 of 11.5 s at `A = 3`, `l_max = 3`, `N_r = 5`, and 4.0 of 7.1 s in small `einsum` calls with one pion exchange at `l_max = 2`, `N_r = 5` **[measured]**. `data/stage8_ope_cost.csv`: preparation 27 s and
  peak memory 908 MB at `N_r = 10`, `l_max = 2`, with 22.8 MB of compiled arrays **[data]**.
- **Expected gain.** 5 to 10 times in the preparation at `N_r = 10` (estimate: 55 pairs of radii reduce to one dense pass), and the peak memory falls to that of one dense block. It also removes the `d^4` dense arrays
  (`d = 4 (l_max + 1)^2`; 800 MB per array at `l_max = 4`) that prevent `l_max >= 4`.
- **Cost.** 1 day. **Validation.** Equality of the list of terms with the present one (`tests/test_hamiltonian.py`, `tests/test_exact_ope.py`).
- **Risk.** Low. The same lists feed the Majorana and the `{1, c, c^dag, c^dag c}` engines, so the gain is shared.

#### B3. Memory of the pair lists

- **Evidence.** 8 bytes per rotation of two amplitudes; 234 MB for `A = 4`, `l_max = 2`, `N_r = 5` (31.1e6 pairs for 1.03e6 states, `data/stage4_speed.csv`) **[data]**. The amplitudes need 16 MB there.
- **Proposal.** After B1, nothing more now. Computing the partner index during the step would cost a binary search per pair (`_find`, `prop_numba.py:104-112`) in a kernel that needs 5 to 14 ns per rotation, so it is slower by an estimated factor 5 to 10.
  It is needed only if `A = 4` is run at `N_r >= 10`.

---

## 4. Items of PROPAGATION_OPTIMIZATIONS.md

| item | state in the code | value at the measured row statistics |
|---|---|---|
| 2.1 in-place update of pairs | yes, as a Python loop over a dictionary (`prop_dict.py:66-83`); no kernel | high, 44 to 59 times in a kernel **[measured]** |
| 2.1 parallel scan and apply | no | none at present: a rotation has about 2,600 candidate rows at the settled size (16 percent of 1.6e4), below the 4e4 to 2e5 rows at which that note reports thread overhead to dominate **[inferred]** |
| 2.2 partner tested before it is stored | no (`prop_dict.py:77-78`, removed by the next `truncate`) | high: 99 percent of the partners **[measured]** |
| 2.2 cutoff on the merged coefficient | yes | |
| 2.2 cleanup skipped when nothing can be removed | partly (`prop_dict.py:194`: only if no row anticommutes) | high: the cleanup is 47 to 51 percent of the time **[measured]** |
| 2.3 hash index with tags and partitions | no (Python dictionary); `prop_numba.py` needs none | index yes; partitions for parallel insertion no (0.02 percent of the events insert a row) **[measured]** |
| 2.4 row storage, dead rows, compaction | no | needed for the kernel; 73 bytes per row of capacity in the prototype against 132 in the dictionary **[measured]** |
| 2.5 one propagation for the whole operator | yes (one dictionary, several sinks) | |
| 2.6 records and row budget | yes (`records.py`); `peak_rows` is taken before the cleanup (`prop_dict.py:189`), so it counts rows that are removed at once (2,792 against 2,136 at the settled size) | |
| 2.7 kernel rules | not applicable to the dictionary engines; `prop_numba.py` uses one thread | |
| 2.8 tests | yes | |
| 3.1 readout over two singly occupied modes | yes (`Readout`, `prop_dict.py:110-146`); pruning in the last step no | small, as that note states |
| 3.2 weighted length | no | not an efficiency item (truncation rule) |
| 3.3 stochastic rounding | no | not an efficiency item; 2 to 12 times more rows in StatePrep2D |
| 3.4 frame | yes, as `prop_opbasis.py` and `prop_numba.py` | |
| 4.1 occupancy mask | measured only (`mask_skip` in `data/stage3_rows.csv`: 0.0046 at `t = 0.01`) | none **[data]** |
| 4.1 rows grouped by support | no | the scan per factor of the prototype is the inexpensive form: 2.9 to 1.3 times **[measured]**; lists per mode would save at most the remaining scan, about 1 s of 13 s **[inferred]** |
| 4.1 expand and merge per block | only in `prop_opbasis.apply_term` | low while 99 percent of the partners are discarded |
| 4.2 bit mask or index list | Python integer bit mask | bit mask with word-restricted tests and an XOR-linear hash (A1, elements 4 and 5); the lengths are at most 10 (`lengths` in `data/stage3_rows.csv`) |

---

## 5. Checked and not worth doing

1. **Exact application of `H_1` (orthogonal rotation of the Majoranas, or exact one-body exponential).** The Trotter error decreases by 3 percent (`a = 2 fm`) and 17 percent (`a = 1 fm`) **[measured, `trotter_split.py`]**; the splitting
   inside `H_1` contributes `7.9e-6` per step to the unitary at `dt = 0.005`. The quadratic rotations are 576 of 20,768 **[measured]**, so the number of rotations does not decrease either. In the Majorana
   form the exact rotation maps one monomial of length `k` to up to `(2 N_r)^k` monomials and needs the expand-and-merge form. It would be of interest only as part of a change of frame (interaction picture), which is the
   subject of another analyst.
2. **Threads inside a rotation or a factor.** About 2,600 candidate rows per rotation at the settled size **[inferred from measured counts]**; the cores are better used for independent runs (channels, `delta`, `dt`), as the scripts already do.
3. **Occupancy mask** (0.5 percent of the rotations skipped **[data]**) and **lists of rows per mode** beyond the scan per factor (time is in the lookups, not in the scan **[measured]**).
4. **Cutoff at the end of a step as a remedy at the settled size.** No gain at equal cost **[measured]** (A6 keeps it as a variant for later).
5. **Optimizing `pair_blocks.py`.** The blocks need 100 to 3000 times more coefficients than the state (PLAN.md, `data/explore_pair_blocks.csv`); a faster dense code does not change this.
6. **Single precision or shorter keys.** 73 bytes per row allow about 2e8 rows in 15 GB; the time per step (rows times rotations) is reached first: 1e7 rows at the settled size would need about 2e11 row visits per step.
7. **Merging the 7.4 rotations of a pair factor into one table.** Pair updates are 0.6 percent of the events **[measured]**.
8. **Parallel kernel for `prop_numba.py`.** A term has 32 to 611 pairs on average (rotations divided by blocks in `data/stage4_speed.csv`), and different terms act on the same amplitudes.

---

## 6. Correctness and measurement points

1. `data/stage3_error.csv`: all rows that end before `t = 1` at `l_max = 1` were stopped by the time budget of 60 s (`scripts/measure_dict.py:172`, `--seconds`), with at most 22,958 rows. The sentence of PLAN.md
   "not expected at the settled size with any number of rows that can be stored" was an extrapolation from 1 to 4 steps. The measurements of Section 2 support it up to `t = 0.05` (`delta = 1e-5`) and `t = 0.825` (`delta = 1e-4`).
2. PLAN.md, "Results of Stage 3", states that the truncation once per factor "exceeds 4e5 rows in the first step" at `l_max = 1`, `N_r = 1`, `delta = 1e-4`. The peak inside the first step is 2,883,584 rows **[measured, prototype and `prop_dict.py`, 81 s]**, and 262,144 for `delta = 1e-3`.
3. `prop_dict.py:189` records `peak_rows` before the cleanup. The number is correct for the memory of this engine and is larger than the number of rows that an engine with the test at creation stores.
4. `data/stage5_error.csv`, `wall_time`: the 43 s for 3S1 do not contain the 10.6 s of `compile_step` **[measured]**.
5. `evolve_annihilator` (`factorized.py:194-209`) is correct, and its intermediate dictionary is much larger than its result (Section 1.2).
6. `prop_numba.py`: the sector contains states of both parities (Section 1.4). The results are correct; `states`, `rotations`, and `memory_mb` in `data/stage4_speed.csv`, `data/stage8_ope_cost.csv`, and the tables of PLAN.md
   count about twice the number that the evolution uses, and the rates in rotations per second include rotations of two zeros.
7. Importing `rlm3d` creates `rlm3d/__pycache__` with `.pyc` files and Numba cache files (`cache=True` in `prop_numba.py` and `exact2b.py`). My first runs wrote there before I set `PYTHONDONTWRITEBYTECODE` and
   `NUMBA_CACHE_DIR`. The directory is ignored by `.gitignore`, `git status` is clean, and I did not delete it.
8. No error was found in the rotation, the sign, or the readout of `prop_dict.py`: an independent implementation agrees to rounding in all cases tested.

---

## 7. Ranked list

Ranked by the value for the goal of testing path propagation, and by the ratio of measured gain to cost.

**Genuinely truncated operator propagation**

1. **A1, fast row engine for Majorana monomials** (44 to 59 times measured, exact agreement, 2 to 3 days). It is the instrument for every other test at the settled size; alone it does not make the Majorana propagation accurate.
2. **A2 (a) and (b), rank cutoff at creation and cached term tables** (20 to 51 times measured; the compile time of 10.6 s and 131 s is measured and its reduction to below 1 s is an estimate; hours). **A2 (c)** follows A1.
3. **A4, fourth-order product** (8 to 24 times smaller Trotter error at equal cost, measured without truncation; half a day). The effect with a cutoff is the first experiment to run with A1.
4. **A3, incremental evolution in `pair_powers.py`** (factor 4 to 5 estimated for `T = 4`; 2 hours), and the two-sided Trotter evolution only if the products of pairs are continued.
5. **A5, repairs of `prop_dict.py`** (2 times; only if A1 is postponed).
6. **A6, cutoff at the end of a step** (1 to 3 times at small sizes, none at the settled size; as a variant inside A1).

**State-vector-equivalent engine**

1. **B1, parity in the sector** (2 times in states and memory, measured; half a day).
2. **B2, construction of the terms** (5 to 10 times in the preparation, estimated from the profile; 1 day; also used by the operator engines).
3. **B3, pair lists** (no action now).

**Not recommended:** exact `H_1`, threads inside a rotation, occupancy mask, lists per mode, optimization of `pair_blocks.py`, shorter keys (Section 5).

---

## 8. Files of this analysis

| file | content |
|---|---|
| `fastmaj.py`, `fastmaj_v1.py` | prototype engine (final and first version) |
| `test_fastmaj.py`, `test_fastmaj_final.log` | comparison with `prop_dict.propagate` (14 cases, final version) |
| `prof_dict.py` | time per row visit of `prop_dict.py`, split into `rotate` and `truncate` |
| `events.py` | types of events and time per event of the prototype |
| `bench_fastmaj.py`, `settled.csv`, `run_1e-4.log`, `run_1e-5.log` | settled size against the exact Trotter reference |
| `cut_placement.py`, `two_settled_1e-4.log` | position of the cutoff |
| `trotter_split.py`, `trotter_order4.py` | parts of the Trotter error, fourth-order product |
| `prof_opbasis.py`, `rank_at_append.py`, `rank_at_append.log` | dictionary engine for operators with `c^dag` |
| `prof_powers.py` | profile of `pair_powers.py` |
| `prof_setup.py` | preparation and step time of `prop_numba.py` |
| `scanfloor.py` | cost of a bare scan |

The counts of factors and rotations by type, the parity table, the compile times, and the memory per row were produced by inline scripts; they use `trotter_step`, `group_key`, `NucleonBasis`, and `prop_opbasis.compile_step` and can be
repeated from the descriptions in Sections 1.1, 1.2, and 1.4.
