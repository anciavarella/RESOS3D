# Review of the three reports on path propagation, and the final plan

Reviewer. Date: 2026-12-24. Repository state: commit `731d526`. Nothing was edited, created, or deleted in `/home/user/RESOS3D`
(`git status` is clean; the files in `rlm3d/__pycache__` date from 17:30 UTC, before this review started). No package was installed.

Files of this review: `reports/path_propagation/scripts/review/`
(`eff/fastmaj_u.py`, `eff/rev_majorana.py`, `eff/rev_*.log`, `eff/test_fastmaj.log`, `ext/extend.py`, `ext/extend_pairs.log`, `ext/extend_nn.log`, `env.sh`).

Status labels: **V** = verified by me (re-run or independent test), **R** = read in the cited log or data file and found consistent, **P** = plausible, not checked,
**W** = wrong or overstated (see Section 2).

Scope categories (rule of the task, with the classification of `PLAN.md`, "Results of Stage 5" and "Propagation of the product of four annihilation operators"):
**(a)** the stored object is an operator expansion that is not the state of `A` nucleons (Majorana monomials; strings that contain `c^dag`);
**(b)** the stored object is the state of `A` nucleons, in the lattice basis or a rotated basis, with or without a cutoff;
**(c)** support for path propagation (engine speed, records, post-processing).

---

## 0. Tests that I ran (they change several verdicts)

All runs use the analyst's prototype engine after I repeated its validation (item 1), with `a = 2 fm`, `omega = 4 MeV`, 3S1, `C(0) = 1`, `dt = 0.005`.
`N_s` is the number of pair amplitudes of the sector, which is the size of the exact evolution (4, 9, 25, 100 for 8, 12, 20, 80 modes).

1. **Prototype engine.** `test_fastmaj.py` repeated: 14 cases, final rows, removed rows, and removed weight equal to `prop_dict.propagate`, largest difference of the correlator `1.4e-15`.
   Without truncation at 8 modes the prototype agrees with the exact Trotter evolution of the pair sector to `3e-14` for the second-order and for a fourth-order circuit (my script).
   Event counts at the settled size repeated: `2.667e8` anticommuting events, `2.641e8` (99.0 percent) removed at creation.
2. **Fourth-order product with the cutoff** (not tested by the analyst). Error against the exact evolution, cutoff after every rotation, equal number of rotations (`dt_4 = 5 dt_2`).

   | modes | `T` | `delta` | S2: error, rows (mean / end) | S4: error, rows (mean / end) |
   |---|---|---|---|---|
   | 8 | 1 | `1e-4` | 0.78, 3229 / 4150 | 0.32, 3885 / 4562 |
   | 8 | 1 | `1e-4`, cut per step | 0.075, 5059 / 6912 | 0.0092, 6429 / 7104 |
   | 12 | 0.2 | `1e-4` | 0.247, 1668 / 4874 | 0.140, 3798 / 9968 |
   | 12 | 0.2 | `3e-5` | 0.081, 5570 / 18530 | 0.040, 11861 / 33592 |
   | 12 | 0.2 | `1e-5` | 0.031, 15007 / 52044 | 0.019, 30562 / 91242 |
   | 12 | 0.2 | `3e-6` | 0.0144, 39789 / 142594 | 0.0116, 76746 / 232091 |

   Without truncation the Trotter error is smaller by a factor of 34 (8 modes, `T = 1`) and 17 (12 modes, `T = 0.2`). With the cutoff at 12 modes the fourth-order
   product has half the error and twice the rows at equal `delta`, and on the curve error against rows it is on the second-order curve (interpolated second-order error at
   9968, 33592, and 91242 end rows: 0.136, 0.047, 0.020; fourth order: 0.140, 0.040, 0.019). **No gain at an equal number of rows.** At 8 modes the gain appears because nearly all 8192 monomials are stored.
3. **Cap on the number `u` of singly occupied modes** (literature item 2.2; not tested by any analyst). The cap is applied when a monomial is created; `u <= 2` is `u <= A`.

   | modes | time | rule | largest error | rows (mean / end) |
   |---|---|---|---|---|
   | 8 | 1 | `delta = 1e-5` | 0.033 | 6449 / 7267 |
   | 8 | 1 | `u <= 4`, no `delta` | 3.5e-4 | 6143 / 6144 |
   | 8 | 1 | `u <= 2`, no `delta` | 0.059 | 2043 / 2048 |
   | 8 | 1 | length cap 6 and 8 with `delta = 1e-4` | 2.4, 2.4 | 1194, 2448 |
   | 12 | 0.2 | `delta = 1e-4`, `3e-5`, `1e-5` | 0.247, 0.081, 0.031 | 1668, 5570, 15007 (mean) |
   | 12 | 0.2 | `u <= 2` with `delta = 1e-4`, `3e-5`, `1e-5`, `3e-6`, `1e-6` | 0.25, 0.106, 0.071, 0.051, 0.033 | 496, 1089, 1900, 3291, 5003 (mean) |
   | 12 | 0.2 | `u <= 4` with `delta = 1e-5`, `3e-6` | 0.033, 0.013 | 10364, 22832 (mean) |
   | 12 | 0.2 | `u <= 2`, no `delta` | 0.013 | 71861 / 73728 |
   | 12 | 0.2 | `u <= 4` inside the step and `u <= 2` at its end, no `delta` | 3.1e-5 | 72457 / 73728 (peak 565248) |
   | 80 (settled) | 0.05 | `delta = 3e-5` | 0.189 | 28187 / 53273 |
   | 80 | 0.05 | `delta = 1e-5` (analyst's run) | 0.165 | end 358386 |
   | 80 | 0.05 | `u <= 2` with `delta = 1e-5`, `3e-6`, `1e-6` | 0.174, 0.106, 0.075 | end 22748, 57860, 144000 |
   | 80 | 0.05 | `u <= 4` inside, `u <= 2` at the end, `delta = 1e-5` | 0.170 | end 22248 (peak 107264) |
   | 80 | 0.1 and 0.135 | `u <= 2`, `delta = 1e-5` | 0.57 and 1.0 | end 184270 at `t = 0.135`, increasing |

   The cap is the best rule tested. At 12 modes `u <= 2` needs about 3 times fewer rows than `delta` alone at equal error (1.3 to 1.7 times for `u <= 4`). At the settled size and `t = 0.05` it needs
   about 3 times fewer rows at an error of 0.19 and 16 times fewer at 0.17, and it reaches 0.106 and 0.075 with 5.8e4 and 1.4e5 rows, where `delta` alone has 0.165 with 3.6e5 rows. It does not change the conclusion: at 12 modes 2.3e4 rows are needed for 1.3 percent at `t = 0.2` (`N_s = 9`),
   and at the settled size the error is 0.57 at `t = 0.1` with more than 1e5 rows (`N_s = 100`). The relaxed cap of the published rule matters only when `delta` is not the
   dominant truncation, which requires the storage of all `2^(N-A)` patterns of doubly occupied modes.
4. **Extension of the correlator in time** (literature item 2.6). The exact correlator is given up to `t_max`, extended to `4/epsilon`, and its Fourier transform is compared with the exact one
   (relative error). `zero` sets the correlator to zero after `t_max`. The order of the model is chosen from the given data alone.

   | system | `epsilon` | `t_max` | `zero` | linear prediction | ESPRIT |
   |---|---|---|---|---|---|
   | 3 pairs, `l_max = 0`, `N_r = 12`, threshold | 1 | 0.5 | 0.108 | 0.052 (best order 0.017) | 1.6 |
   | | 1 | 1.0 | 0.030 | 0.001 | 1.5 |
   | 4 pairs, same | 1 | 0.5 | 0.180 | 0.012 | 1.9 |
   | | 1 | 1.0 | 0.040 | 0.003 | 1.9 |
   | 3 and 4 pairs, the rank-4 product as input | 1 | 0.5 | | best order 0.062 and 0.056, median over orders 6.5 and 0.15 | above 1 |
   | | 1 | 1.0 | | best order 0.058 and 0.025, median 0.074 and 0.052 | above 0.4 |
   | two nucleons, `a = 1 fm`, `l_max = 2`, `N_r = 10`, `omega = 4`, five energies | 2 | 0.5 | 0.44 | 0.24 | 0.85 |
   | | 2 | 1.0 | 0.14 | 0.17 (best order 0.14) | 0.94 |
   | two nucleons, `a = 2 fm`, `l_max = 2`, `N_r = 5` | 2 | 0.5 | 0.37 | 0.105 | 0.84 |
   | | 2 | 1.0 | 0.15 | 39 (unstable; best order 0.087) | 0.92 |

   The extension itself is wrong at late times in every case (largest error 0.1 to 0.2 for a late correlator of 0.1 to 0.2). For the full correlator of three and four pairs the transform at
   the threshold is dominated by early times (`zero` alone has 3 to 4 percent at `t_max = 1`), and linear prediction reduces this to 0.1 to 0.7 percent with a noise of `1e-3`.
   For two nucleons in the trap, for which the complete estimator has been validated, the error stays at 9 to 24 percent with `t_max` up to half of the required time. ESPRIT fails in all cases.
   The amplitude was not computed (no LSZ reduction), and `PLAN.md` gives an increase of the error by a factor of 6 to 39 from the full correlator to the amplitude at `epsilon = 1 MeV`.
5. **Spectral width for a Chebyshev expansion in operator space** (literature item 2.9). Range of the eigenvalues of `H` over all particle numbers: -16.5 to 50.9 MeV at 8 modes and
   -15.8 to 98.7 MeV at 12 modes, compared with a width of 25 and 33 MeV in the sector of two nucleons.
6. **Other repetitions.** Rank cutoff at creation: identical products and ratios 20, 48, and 1.2 (12, 20, 16 modes). `compile_step` of `prop_opbasis.py`: 8.5 s at the settled size.
   Parity in `prop_numba.py`: no stored pair connects different parities; 1850 of 3700 and 4374 of 8154 states in one parity. Cited rows of `data/stage3_error.csv` and
   `data/explore_dd_propagation.csv`, and the logs behind Tables 1 and 2 and D3 and D8 of the bases report, agree with the reports.

---

## 1. Verdict table

### Report "efficiency"

| proposal | cat. | verdict | reason | evidence |
|---|---|---|---|---|
| A1 fast row engine for Majorana monomials | (c) for (a) | **accept** | It is the instrument for every test of the Majorana propagation beyond 12 modes. It does not change the number of rows, as the analyst states. | **V** equality with the dictionary engine (14 cases), exact agreement without truncation, 99.0 percent of events removed at creation; **R** all stopped rows of `data/stage3_error.csv` ended on the time budget (peak rows at most 43,392). Speed 44 to 59 times: **P** (my timings under load were 18 to 33 s for 20 steps, consistent). Elements 4 and 5 (factor 2 to 4) are an estimate. |
| A2 (a) rank cutoff at creation in `evolve_annihilator` | (c) for (a) | **accept** | Exact (the rank never decreases under a number-conserving factor) and one hour of work. | **V** identical products, ratios 20 and 48 at `r_max = 2`. The ratio is 1.2 at `r_max = 3`, so the gain is specific to a low rank. |
| A2 (b) cached term tables in `prop_opbasis.compile_step` | (c) for (a) | **accept** | Removes a setup time that grows to minutes at `l_max = 2`. | **V** 8.5 s at the settled size. "Below 1 s" is an estimate. |
| A2 (c) fast engine for strings with `c^dag` | (c) for (a) | **accept with changes** | Only if Anthony continues the operators with `c^dag` (decision D3). The limit is the number of coefficients of rank 3 and 4, not the speed. | **R** counts in `data/explore_dd_counts.csv`. The factor 30 to 60 is an estimate. |
| A3 repairs of `pair_powers.py`, two-sided Trotter evolution of blocks | (c) | **reject** (keep the 2-hour incremental fix only if these scripts are run again) | It speeds up a branch with a recorded negative result at the settled `epsilon` (`PLAN.md`, "Dependence on epsilon"). The two-sided form evaluates operator blocks with state-vector kernels and adds no test of the propagation. | **P** profile numbers not repeated. |
| A4 fourth-order Trotter product | (c) | **accept with changes**, low priority | Useful where the Trotter error is the largest error (references, runs without truncation). In a truncated Majorana run it gives no gain at equal rows, and the truncation error (0.1 to 1) is far above the Trotter error (3e-3). | **V** Trotter error without truncation at `l_max = 0` (factors 34 and 17). **W** the expected benefit with a cutoff (test 2). The table at `a = 1 fm` was not repeated. |
| A5 repairs of `prop_dict.py` | (c) | **reject** | Duplicate of A1, which I recommend. | **R** |
| A6 cutoff at the end of a step, with a second cutoff inside | (a) rule | **accept**, merged into plan item 3 | It is one of the two open decisions of Stage 3 and costs one hour in the fast engine. Alone it does not help at the settled size. | **V** at 8 modes (0.78 to 0.075, 0.033 to 0.0032). **R** the rows for 12 and 80 modes. |
| B1 parity in the sector of `prop_numba.py` | (b) engine | **listed separately**, low priority | Not a switch of method and not an improvement of path propagation. | **V** |
| B2 construction of the terms without dense matrices | (b) engine, shared setup | **listed separately**, low priority | The same term lists feed the operator engines, but the setup is not a limit at the sizes where those engines run. | **P** |
| B3 pair lists | (b) engine | **drop** | The analyst proposes no action. | |
| "Not worth doing" list (exact `H_1`, threads, occupancy mask, lists per mode, `pair_blocks.py`, shorter keys, merged factor table, parallel `prop_numba.py`) | | **agree** | | **R**; exact `H_1` not repeated. |

### Report "bases"

| proposal | cat. | verdict | reason | evidence |
|---|---|---|---|---|
| D1 to D5 diagnosis of the Majorana failure | (c) | **accept as documentation** | `w_vac = 2^-(N-A)` and the count `C(2N, N-A)` are correct (checked by hand: 1/64 and 8008 for 8 modes). | **V** arithmetic, **R** log. D4 is an argument about weight and not a measurement of rows (Section 2, item 6). |
| P1 operators with the wavefunction of the deuteron | changes `O` | **accept with changes**: a decision item for Anthony (it is already "Proposal, not decided" in `PLAN.md`), not counted as a gain of path propagation | The gain (factor 1.5 to 2) was measured on a category (b) object with a filter that stands in for the operator, and part of it is a larger signal, as the analyst states. | **R** Table 1. |
| P2 cutoff in the eigenmodes of `H_1` | **(b)** | **reject as a method** | The stored object is the state of `A` nucleons in a rotated basis with amplitude truncation. In addition the gain was measured at `epsilon = 4 MeV`, `T = 1`, one energy, on an exactly evolved state, and the cost per string increases by `N_r^3` (64 to 512), which exceeds the gain. | **R** logs agree with Tables 1 and 2. |
| P3 natural orbitals that follow the operator | **(b)** | **reject** | As P2, with a larger implementation and a smaller gain at the largest size tested (1.6 to 2 at `N_r = 8`). | **R** |
| P4 strings coupled to total angular momentum | (b) for `c c c c`, (a) for blocks | **accept with changes**: only the count for the blocks with `c^dag`, compared with the coupled state, and only after decision D3 | For `c c c c` it is `rlm3d/exact4b.py`, the reference. For the blocks the count is cheap, but the state is reduced by the same symmetry (Section 2, item 4). | **R** `data/explore_dd_count.csv`. |
| P5 connected amplitude with a source term | **(b)** | **reject** | `T` has as many coefficients as the state, and the result in the lattice basis is worse than the cutoff on the full amplitude (9.8 against 5.9 percent). | **R** |
| P6 angular grid | (c), basis change | **reject for now** | The number of terms is not the limit of any path propagation run (the failure is at `l_max = 0`), and the grid has 4 to 6 times more amplitudes at `l_max = 1`. It stays the fallback of `CLAUDE.md`. | **R** |
| P7 (a), (b) records that refer to the vacuum sector | (c) | **accept**, plan item 4 | Hard rule 2 requires a truncation error with every result, and the Hilbert-Schmidt weight is known not to indicate it. | Conjecture, to be tested. |
| P7 scan of the letter `n - x` | (a) study | **accept as optional** | It documents the path from the Majorana letters to the basis of Stage 5. It cannot improve on `x = 0`. | Not tested. |
| Rejected by the analyst with a test: cumulant form, form `half` with a cutoff, fixed set below an energy, shell cutoff | (b) | **agree** | | **R** `cumulant_*.log`, values agree. |
| Rejected without a test: interaction picture for Majorana monomials, other Gaussian reference, Jacobi coordinates, oscillator basis, dimer modes, `omega = 0` | | **agree** (Jacobi coordinates and the oscillator basis are also outside the scope) | | Argument only. |

### Report "literature"

| proposal | cat. | verdict | reason | evidence and reference |
|---|---|---|---|---|
| 2.1 Dirac propagation | (b) for a vacuum correlator | **accept as a citation**, no experiment | Published form of the result of Stage 5. It does not store fewer coefficients than the state. | arXiv:2611.32902 **confirmed** (title and abstract). |
| 2.2 cap on unpaired Majoranas | (a) | **accept**, plan item 3, **needs decision D1** | Best rule tested (test 3). `CLAUDE.md` defines the method "without any vacuum-aware pruning", and this rule uses the vacuum. | **V** my test. arXiv:2511.02809 **confirmed** (authors, journal, definition of the unpaired count). The relaxation `S + 2` and the value `1e-5` were not confirmed by a search. arXiv:2503.18939 **confirmed**. |
| 2.3 closed form of a number-conserving factor | (a) | **reject as a separate item** | For commuting rotations the sequence is exact, so the closed form is the cutoff once per factor, which is measured (0.44 against 0.78, and 2.9e6 rows inside the density factor). | arXiv:2612.19244 **not confirmed** (two searches returned no such paper). |
| 2.4 readout-aware error theory | (c) | **accept**, merged with P7 in plan item 4 | Same content as record (b) of P7. | arXiv:2610.26222 **confirmed** (title; signed contributions of omitted components). |
| 2.5 control run at weak coupling | (c) | **accept**, one run in plan item 3 | Documents the regime; hours. | arXiv:2601.05226 **confirmed** (authors, Frobenius norm, runtime). |
| 2.6 extension of the correlator in time | (c) | **accept with changes**, plan item 5, lower rank than in the report | Post-processing that changes the time the propagation has to reach. My pilot is negative for two nucleons and for ESPRIT, and mixed for the pairs (test 4). | arXiv:2607.24924, 2610.03696, 2506.13760 **confirmed** (titles, authors, methods). |
| 2.7 item 2, cluster form in the Schrodinger picture | **(b)** | **reject** | It is an expansion of states in connected amplitudes, and the bases analyst tested it (`cumulant.py`): not better than rank 2 at 1 MeV, errors up to 61 times `C(0)`. | **R** |
| 2.7 item 4, time-dependent coupled cluster | other method | **reject** | Switch of method. | Not checked. |
| 2.8 symmetry merging, coupled coefficients | (a) count | merged with P4 | | arXiv:2512.12094 not checked. |
| 2.9 Chebyshev expansion in operator space | (a) integrator | **reject for now** | The number of applications is set by the spectral width over all particle numbers, which is 3 times that of the two-nucleon sector at 12 modes and grows with the number of modes (test 5). Larger effective steps gave no gain at equal rows (test 2). | arXiv:2612.15253 **confirmed** (title, Chebyshev and Jacobi-Anger). |
| 2.10 stochastic rounding | (a) | **reject** (low value) | 200 to 800 steps and a sum with cancellations; the analyst expects a large variance. | Not checked. |
| 2.11 frame changes | (b) or covered by D4 | **reject** | See P2 and P3. | Not checked. |
| 2.12 operator growth at low density | | citation only | | Not checked. |

---

## 2. Corrections

1. **Efficiency, A4.** "With truncation the angles of a stage are 2 to 5 times larger, which is the favorable direction": at equal `delta` the error is smaller, but the number of rows is larger
   by the same amount. At 12 modes the fourth-order product is on the second-order curve of error against rows (test 2). The fourth-order product is an improvement for runs without truncation only.
2. **Literature, 2.2.** "Expected: a clear gain over `k_max` and `delta`": against the length cap the gain is large (2.4 against 0.059 at fewer rows). Against `delta` it is a factor of 1.3 to 3.5 in
   rows at 12 modes and 3 to 16 at the settled size at `t = 0.05`, and the error still reaches 0.57 at `t = 0.1` at the settled size. The rule also conflicts with the wording of `CLAUDE.md`
   ("without any vacuum-aware pruning"), which the report does not mention.
3. **Literature, 2.9.** "The number of applications is of the order of the spectral width times `T`, which is comparable to the number of Trotter steps": the relevant width is that of the
   commutator with `H` on operators that connect all particle numbers (the eigenvalues of `H` over all particle numbers span 115 MeV at 12 modes, against 33 MeV for two nucleons, and the span increases with the number of modes).
4. **Literature, 2.8, and bases, P4.** "A reduction by one to two orders of magnitude changes that comparison": the state of `A` nucleons has the same reduction (17 to 200 for `l_max = 6`,
   `data/explore_dd_count.csv`, used by `rlm3d/exact4b.py`). The comparison has to be made between coupled blocks and the coupled state.
5. **Literature, 2.7.** "The cluster form in the Schrodinger picture has not been tested": the bases analyst tested it. It removes the growth by orders of magnitude for four pairs
   (largest error 2.4 against 1.2e3) but is not accurate (0.23 to 0.73 at 1 MeV), and the next order is worse.
6. **Bases, summary item 1 and D4.** "No rotation of the single-particle modes changes it" is proven for the weight of the vacuum sector and for the length. The number of monomials above
   `delta` in a rotated frame was not measured. I agree with the rejection, since the readout needs the `2^(N-A)` patterns in every frame, but the statement is an argument.
7. **Bases, summary item 2.** "Factors of 2 to 10" refer to a category (b) object, to the Fourier transform at one energy with `epsilon = 4 MeV` and `T = 1`, and to a cutoff applied to an exactly
   evolved state. At `a = 2 fm` the error in time at an equal number of strings is not smaller in the eigenbasis (0.084 at 0.90 against 0.074 at 0.95, `sp_6_point.log`). At `a = 1 fm`, `l_max = 0`
   it is (0.012 at 0.14 against 0.011 at 0.78). The cost per string (`N_r^3`) is not included.
8. **Literature, 2.6.** "The test is cheap and decisive" and rank 2 of the list: the pilot shows that the result depends on the system and on the quantity (test 4). ESPRIT, which the report
   names first, fails in all cases.
9. **Efficiency, ranking.** A2 (a) is listed with "20 to 51 times measured". This holds for `r_max = 2`. At `r_max = 3` the ratio is 1.2.

---

## 3. Final plan

### Decisions by Anthony before the work starts

- **D1.** Whether a truncation rule that uses the vacuum (cap on the number of singly occupied modes) is admitted in the Majorana study as a labelled variant. `CLAUDE.md` currently defines the method without vacuum-aware pruning. Items 3 and 4 depend on it in part.
- **D2.** Whether the fast engine for Majorana monomials enters the repository as a stage with its own branch. `PLAN.md`, "Results of Stage 5", states that the dictionary engine is sufficient to document the failure. Items 1 and 3 depend on it.
- **D3.** Whether the operators with `c^dag` (separately evolved products) are continued. Their result at the settled `epsilon` is negative. Item 6 depends on it.
- **D4.** Operators that contain the wavefunction of the deuteron (P1, already open in `PLAN.md`, "Exact reference for two deuterons"). No item below depends on it.

### Phase 1. Instruments

**Item 1. Fast engine for Majorana monomials (A1).**
- Goal. Run the Majorana propagation at 12 to 80 modes in minutes.
- What is done. New module `rlm3d/prop_rows.py` with the interface of `prop_dict.propagate` and the records of `records.py` (flat rows, hash index, test of the partner before it is stored, cleanup of changed rows, one scan per factor). `tests/test_prop_rows.py`, `scripts/measure_rows.py` with new data files. The prototype is `reports/path_propagation/scripts/efficiency/fastmaj.py`.
- Question and number. Does it reproduce the dictionary engine? Success: correlator to `1e-12`, equal final rows, removed rows, and removed weight for the 14 cases of `test_fastmaj.py`, and at least 30 times faster at the settled size. The prototype meets this.
- Reference. `prop_dict.propagate` at `l_max = 0`, `N_r = 2, 3`, `l_max = 1`, `N_r = 1, 5`; `PairBasis.trotter_correlator` to `1e-11` without truncation at `l_max = 0`, `N_r = 2`.
- Effort. 2 to 3 days. Dependencies: D2.
- Expectation. Success as an instrument. No change of the number of rows.

**Item 2. Two repairs of the dictionary code for operators with `c^dag` (A2 a, b).**
- What is done. Optional rank argument in `prop_opbasis.apply_term` used by `factorized.evolve_annihilator`; cached tables in `prop_opbasis.compile_term`.
- Number. Identical dictionaries and tables; `compile_step` below 1 s at the settled size (now 8.5 to 10.6 s).
- Reference. Existing `tests/test_factorized.py`, `tests/test_prop_opbasis.py`.
- Effort. Half a day. Dependencies: none (useful only if D3 is yes).

### Phase 2. Truncation rules of the Majorana propagation (the open decisions of Stage 3)

**Item 3. Scan of the rules.**
- Goal. Determine the best rule and the number of rows it needs, and close the decisions "truncation parameters" and "position of the truncation" with measurements.
- What is done. In the engine of item 1: `cut` in {rotation, factor, step, `delta/10` inside the step}, the cap `u <= A + 2 s` with `s = 0, 1` (at creation, and relaxed inside a step), the length cap as the comparison, one run each with the couplings multiplied by 0.1 and 0.01 (literature 2.5). Sizes: `l_max = 0` with `N_r = 2, 3, 5`; `l_max = 1` with `N_r = 1`; the settled size up to `t = 0.2`.
- Question and number, fixed in advance. `R` = mean stored rows for a largest error of 0.01 up to `T = 1 MeV^-1`, divided by `N_s`, at `l_max = 0`, `N_r = 3` and `5` (`N_s = 9` and 25). **Success** if some rule has `R <= 100` at `N_r = 5` and `R(N_r = 5) <= R(N_r = 3)`. **Failure** otherwise, and then no further work on the Majorana engine is proposed.
- Reference. Exact Trotter evolution of the pair sector with the same circuit (`PairBasis.trotter_correlator`), at every size listed.
- Effort. 2 to 3 days. Dependencies: item 1; D1 for the cap.
- Expectation. Failure by a large margin. Pilot: `R` is about 2500 for 1.3 percent at `t = 0.2` at 12 modes with the best rule, and at the settled size the error is 0.57 at `t = 0.1`. The result is a table that replaces the extrapolation of Stage 3, with the cap as the best rule (about 3 times fewer rows than `delta` alone at 12 modes, and 3 to 16 times at the settled size at `t = 0.05`).

**Item 4. Truncation record that refers to the vacuum sector (P7 a, b; literature 2.4).**
- What is done. For every removed monomial with `u = A`, the engine adds its coefficient times its readout value to one complex number per sink and step. The fraction `2^-(N-A)` is stored with the record.
- Question and number. Does the accumulated value indicate the error? Success: within a factor of 3 of the true error for at least 80 percent of the entries (size, rule, time) of item 3 at `l_max = 0`. Failure: it is reported as not an indicator, as the Hilbert-Schmidt weight.
- Reference. The errors of item 3.
- Effort. 1 day. Dependencies: items 1 and 3.
- Expectation. Uncertain. It is the first-order error and omits the later evolution of the removed part. Optional addition: the scan of the letter `n - x` in `prop_opbasis.py` at 8 modes (1 to 2 days), for the write-up only.

### Phase 3. Required evolution time

**Item 5. Extension of exact correlators in time (literature 2.6).**
- Goal. State the time `t_max` and the accuracy that a propagation has to reach, which is the target for every method with errors that grow in time.
- What is done. A script that cuts exact correlators at `t_max = 0.5, 1, 2 MeV^-1`, adds errors of `1e-4` and `1e-3`, extends them with linear prediction and the positive-semidefinite (maximum-entropy) form, and applies the existing estimators. No propagation code. Inputs: the two-nucleon reference (`a = 1 fm`, `l_max = 16`, wall 24 fm) and `data/explore_nd_lanczos_*.npz`. Pilot: `reports/path_propagation/scripts/review/ext/extend.py`.
- Question and number. Success: with `t_max <= 1 MeV^-1`, an error of `1e-3`, and an order chosen from the data alone, `p cot(delta)` of two nucleons at `epsilon = 2 MeV` agrees with the full-time value within 3 percent at 0 to 10 MeV, **and** the quartet scattering length at `epsilon = 1 MeV` is within 0.2 fm of the full-time value (5.07 fm). Failure otherwise, and the item is closed.
- Reference. The same correlators at the full time.
- Effort. 1 to 2 days. Dependencies: none.
- Expectation. Failure for `t_max = 0.5`, which is the time that the rank-4 products reach. Pilot: 9 to 24 percent error for two nucleons with `t_max` up to 1, and ESPRIT is not usable.

### Phase 4. Operators with `c^dag` (only if D3 is yes)

**Item 6. Count of coupled coefficients, then the fast engine for these strings (P4, A2 c).**
- What is done. A count script in the form of `scripts/count_four_nucleons.py` for the reduced coefficients of the ranks 3 and 4 of `(c c)(t)` at `l_max = 1, 2`, `N_r = 3` to 5, compared with the coupled state. Only if the count succeeds: the string layout in the engine of item 1 (1 to 2 days).
- Number. Success: coupled coefficients of rank up to 4 are at most 10 times the coupled state at `l_max = 2`. Now the blocks are 100 to 3000 times the state (`data/explore_pair_blocks.csv`).
- Reference. Enumeration at small sizes, as `tests/test_count_four_nucleons.py`.
- Effort. 1 day for the count. Dependencies: D3, item 2; item 5 decides whether an accuracy up to `t` of 0.5 is of any use.
- Expectation. Failure, since the state is reduced by the same symmetry.

### Low priority, listed separately

- Fourth-order Trotter product (A4), half a day, for the references and for runs without truncation only.
- State-vector-equivalent engine `rlm3d/prop_numba.py`: parity in the sector (B1, half a day) and construction of the terms (B2, 1 day). These are not improvements of path propagation.

### Order

D1 to D3, then item 1, item 3, item 4, with items 2 and 5 at any time, and item 6 last. The total is about 8 to 10 working days without item 6.

---

## 4. What the plan does not promise

Nothing in the three reports, and nothing in my tests, gives a credible route to storing fewer coefficients than the state of `A` nucleons with a controlled error at `epsilon` of 1 to 2 MeV.
For Majorana monomials the argument of the bases report (the vacuum sector carries the fraction `2^-(N-A)` of the weight, and each pair amplitude is read from `2^(N-A)` monomials) and the
measurements agree: the best rule found needs thousands of rows per pair amplitude at 12 modes and fails after a tenth of the evolution time at the settled size. For operators with `c^dag`
the rank cutoff is a short-time expansion with more coefficients than the state, the bounded cumulant form was tested and is not accurate, and the extension in time does not bridge the
gap from 0.5 to 4 MeV^-1 in the pilot. All proposals that did reduce the number of coefficients (eigenmodes of `H_1`, natural orbitals, coupled strings for `c c c c`, low-energy sources) act on
the state of `A` nucleons, change it by factors of 2 to 10 at small sizes, and are outside the scope. The realistic outcome of the plan is a negative result that is measured and not
extrapolated (items 3 and 5), a truncation record that may indicate the error (item 4), one truncation rule that needs 3 to 16 times fewer rows than the cutoff alone (the cap on singly occupied modes), and
constant factors in the engines (44 to 59 times for the Majorana engine).

---

## 5. Rejected proposals

| proposal | source | reason |
|---|---|---|
| P2 cutoff in the eigenmodes of `H_1` | bases | Category (b): state of `A` nucleons in a rotated basis. |
| P3 natural orbitals | bases | Category (b). |
| P5 connected amplitude with a source term | bases | Category (b); worse in the lattice basis. |
| P4 for `c c c c` | bases, literature 2.8 | It is the exact reference `rlm3d/exact4b.py`. |
| Cluster or cumulant form of the state of `N` pairs | literature 2.7 (2), bases Section 4 | Category (b), and tested with a negative result. |
| Time-dependent coupled cluster, effective Hamiltonian with induced terms | literature 2.7 (4), 2.11 | Switch of method. |
| Jacobi coordinates, oscillator basis with a cutoff on quanta | bases Section 5 | State methods (the analyst rejected them). |
| Frame changes for the amplitudes (2.11) | literature | Category (b). |
| Chebyshev expansion in operator space | literature 2.9 | Inside the scope, rejected on the spectral width and on test 2. |
| Closed form of a factor | literature 2.3 | Equal to the cutoff per factor, which is measured; reference not confirmed. |
| Stochastic rounding | literature 2.10 | Large variance expected; no measured benefit. |
| Angular grid | bases P6 | Not the limiting quantity; more amplitudes. |
| A3 two-sided Trotter evolution of blocks, A5 repairs of `prop_dict.py` | efficiency | Support for a branch with a negative result; duplicate of A1. |
| Imaginary time, energies below threshold | (`PLAN.md` option 3) | Excluded by the decision of 2026-12-24. No report proposed it. |

No report proposed a state-vector, tensor-network, Lanczos, Monte Carlo, or integral-equation calculation as the method. The proposals of category (b) above are the ones that
would have replaced path propagation by a truncated state under another name.
