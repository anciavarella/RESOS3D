# Plan for the tests of the proposed truncation methods

This plan is for a cloud session on the branch `mean-field-truncation-tests`. It tests the proposals for a more accurate mean field truncation of `PLAN.md`, "Proposals for the mean field truncation on the cubic lattice" (2026-12-27). The goal is a note in `writeup/` that states which of the proposed techniques reduces the error of the propagation and which of them can be used for a large nucleus.

## Scope

- **Candidates.** The techniques that keep the truncated evolution in time. Part A is the evolution of the probe (`rlm3d/probe_cubic.py`), which is the method for the response of a nucleus. Part C is the separate operators, with a smaller set of tests.
- **Reference and not a candidate.** The projection with the metric of the nucleus is not a method of this project (Anthony, 2026-12-27, "maybe for another project"). It is computed in the small boxes only as the reference for what the kept operators can reach with the best closure (Part B). No density of three or four nucleons is added to the package for it.
- **Not part of this work.** The speed and memory of the engines (`SPEED_PLAN.md`, branch `cubic-engines-speed-and-memory`). The tests use the present code paths with their default arguments. If that branch is merged into `main` before this work starts, `main` is merged into this branch first, and the engine `"numba"` may then be used for the runs at `L = 4` after its tests pass.

## Before the work

1. Follow `PLAN.md`, "Rules for every cloud session". The branch exists, so that no new branch is created. Work on this branch, push it, and do not open a pull request.
2. Read the sections of `PLAN.md` from "Density response of a model of helium-4 from the evolution of the probe" to "Proposals for the mean field truncation on the cubic lattice", the docstring of `rlm3d/probe_cubic.py`, `rlm3d/exact_box.py`, `tests/test_exact_box.py`, and `scripts/measure_nucleon_number.py`.
3. The scripts of the agents are in `reports/mean_field_truncation/scripts/`. They were written in a temporary folder, are not part of the package, and their comments do not follow the `mimic` skill. They are run from their own folder with `PYTHONPATH` set to the root of the repository, and they are the record of the earlier measurements and a starting point.

   | folder | content |
   |---|---|
   | `probe_closure/` | `exp2.py`, `exp2b.py`: best closure for classes of operators. `exp1.py`: correlator corrected by the estimate. `exp3.py`: divided evolution |
   | `probe_formulations/` | `exp1.py`: divided evolution and corrected correlator. `exp7.py`: spectrum of the truncated generator. `exp2.py` to `exp6.py`: projection |
   | `review/` | `gen.py`: spectrum of the generator. `split.py`: divided evolution without the use of a symmetry. `proj.py`: projection at rank 1 |
   | `separate_field/` | `e1b.py`, `e1c.py`: transition field. `e5.py`: `Lambda` for one operator on a bound pair |

4. Every number of the section of `PLAN.md` on the proposals was measured outside the repository. A number is used in the note only after it is reproduced in this work.

## Protocol

The protocol is fixed before the results are compared and is not changed for a single technique. A change that is found to be necessary is recorded in `PLAN.md` with its reason and applied to all techniques.

- **Benchmark 1, dependence on the number of nucleons.** Open boxes with `a = 2 fm`, `g = (20, -15.654) MeV`, `q = (0, 0.79, 0.79) fm^-1`, the elastic part subtracted, and the cases `(A, sites)` = (4, 8), (4, 12), (8, 8), (12, 8), and (16, 8) of `scripts/measure_nucleon_number.py`, with the exact state. The case (8, 12) is added if it fits in the memory and the time of the session. The second interaction
  `g = (0, -9.978) MeV` is run for (4, 8) and (8, 8) only as a check, since its nucleons form clusters.
- **Benchmark 2, approximate state.** The cases (4, 8) and (16, 8) with the determinant multiplied by pair functions (`correlated_state`). The present rule with `lambda` gives 54 percent at 10 MeV for (16, 8) with this state.
- **Benchmark 3, nucleus of realistic size.** Helium-4 in the periodic box with `L = 4`, `a = 2 fm`, the interaction fitted to helium-4, the three momenta 0.79, 1.11, and 1.36 fm^-1, and the product of pair functions (`scripts/measure_response.py approximate`). Only the techniques that pass Benchmark 1 are run here.
- **Quantities for every run.** The error of `S(q, w)` for `w` of 0 to 80 MeV in percent of the largest exact value at `epsilon` = 5, 10, and 20 MeV, at the time of the rule for the last time (`stopping_time`) and the smallest one for all times. The estimate of the rule. `t05`, the largest time with an error of `C(t)` below 5 percent. The largest growth rate of the generator (A0). The number of
  coefficients, the time of a step, and the densities of the nucleus that are required.
- **Baselines.** The rank 1 with the field, the rank 2 with the field, and the rank 2 with `lambda` (`2:pairs`), which have to reproduce the recorded values of `data/explore_nucleon_number.csv` before a new technique is run.
- **Exact validation (hard rule 2).** Every new term is compared with a sum over all operators and components in the Fock space or with `ExactNucleus` at a small size before it is used in a benchmark, as `test_contraction_of_two_pairs` does for `lambda`.
- **Implementation.** Every technique is an option of `Probe` or a new form of `scripts/measure_nucleon_number.py` (`--forms`), and the defaults do not change. Results are appended to a new file `data/explore_truncation.csv` with a column for the technique, and the existing data files are not changed.
- **Combination.** After the single tests, the techniques with a gain are combined in pairs, since the divided evolution and a new term of the closure act on different parts of the error.

### Criteria

A technique **reduces the error** if, on Benchmark 1 with the exact state at `epsilon = 10 MeV` and the time of the rule, its error is below that of the rank 2 with `lambda` for at least three of the four cases with 8 to 16 nucleons and is not larger by more than 1 percent (absolute) for 4 nucleons.

A technique **can be used for a large nucleus** if all of the following hold.

1. The number of coefficients and the cost of a step do not depend on `A`, and they are at most those of the rank 2 (`N^4` and `N^5`), or the larger cost is stated with the largest box that it permits.
2. The densities of the nucleus that it requires are those of one and two nucleons, or quantities that are obtained from sampled positions of an approximate state with a statistical error that is measured (`rlm3d/sampled_cubic.py`).
3. On Benchmark 2 its error for (16, 8) with the approximate state is not larger than twice its error with the exact state.
4. Its error on Benchmark 1 does not increase systematically from 8 to 16 nucleons.
5. The rule for the last time selects a time at which the error is at most 1.5 times the smallest error, or the technique has no growing modes.

The note reports each criterion separately for each technique, including those that fail.

## Part A. Evolution of the probe

### A0. Diagnostics (first, no new method)

- **Growth rates of the generator.** The largest real part of the eigenvalues of the truncated generator (hopping plus `Probe.derivative`) for the rank 2 with the field and with `lambda`, with the full matrix for 8 sites (dimension 4160, `review/gen.py`) and with Arnoldi vectors for 12 sites and for `L = 4`. A function `growth_rate` is added to `rlm3d/probe_cubic.py` and is tested against the full matrix at 8
  sites. Earlier value: 5.65 and 5.96 MeV for 4 nucleons on 8 sites, with only real frequencies for the rank 1 and for the rank 2 without the field.
- **Overlap of the growing modes with the probe.** The weight of `Theta` and of the readout on the growing modes, and the correlator with these modes removed at the time zero. This decides whether the growth is the reason that `epsilon = 5 MeV` is not reached, which was not shown.
- **Consistency with the number of nucleons.** In the space of `A` nucleons, `sum_p c^dag_p y c_p = (A - 2) y` for an operator `y` of rank 2. The replacement of the left side by the present rule is compared with `(A - 2) y` for a random `y` and the exact state. The size of the violation is recorded for each `A`.
- **Outcome.** A table of the growth rate and the violation against `A`. It is the first table of the note and determines the order of A2 to A6. If the growth rate is below 2 MeV for 8 to 16 nucleons, the damping (A6) is run last.

### A1. Divided evolution

- **Change.** `C(t) = <Psi| Theta(t/2) Theta(-t/2)^dag |Psi>` with both operators truncated. `Theta(-s)` follows from an evolution with `-dt`, and the relation to `Theta(s)` by time reversal and inversion is used only after it is tested.
- **Small boxes.** The vectors `Theta(s)^dag |Psi>` are formed with `ExactNucleus` (`review/split.py`), and a new estimate of the error is the largest difference of `<a(s_1)|a(-s_2)>` for all `s_1 + s_2 = t`.
- **Large nucleus.** The overlap of two operators of rank 2 requires the density of four nucleons. It is computed as the average of `conj(f_+(R)) f_-(R)` over sampled positions `R` with `f(R) = (Theta^dag Psi)(R)/Psi(R)`, with the sampler of `rlm3d/sampled_cubic.py`. This is implemented for helium-4 at `L = 4` only if the technique passes Benchmark 1, and the statistical error is measured for 1000,
  10,000, and 100,000 samples.
- **Exact test.** Without a truncation all divisions of the time give the same correlator for two nucleons, and the overlaps agree with the exact `C(s_1 + s_2)` at early times.
- **Earlier value.** For (8, 8) with `lambda` at 10 MeV, 22 to 7 percent at the best time and 10 to 12 percent later, and no gain for 4 nucleons.

### A2. Term of rank 2 from the cumulant of three nucleons

- **Change.** In the reconstruction of Nakatsuji and Yasuda, the cumulant of three nucleons is approximated by an antisymmetrized product of two `lambda` that are joined by the matrix `(2 gamma - 1)^-1` in the natural orbitals of `rho`. Linearized about the nucleus, this adds a term of rank 2 to `dY/dt` that is linear in `lambda` and in `Y`. The present rule produces only a term of rank 1 from `lambda`.
  The normalization of Tohyama and Schuck divides the term by `1 + Tr|lambda|^2/4`. Both forms are tested.
- **Derivation first.** The term is derived in the notation of the docstring of `rlm3d/probe_cubic.py` and written in an appendix of the note before the code. Sources: Donsa et al., arXiv:2303.04576, Eqs. 19 to 26, and Tohyama and Schuck, arXiv:1904.06780. The review of the proposals derived that the cumulant of three nucleons of the nucleus enters the rule of contractions for the rank 3 only through a
  constant. The new term is therefore not part of that rule, and the derivation has to state which approximation of the evolution of the densities it corresponds to.
- **Exact test.** The term against a sum over all operators and components at 3 sites, and its value zero for a determinant.
- **Cost.** Stated after the derivation. If it exceeds `N^6`, it is run only in the small boxes and fails criterion 1.

### A3. Replacement that is consistent with the number of nucleons

- **Change.** If A0 finds a violation, the replacement is corrected such that the rank 3 operator `sum_p c^dag_p y c_p` is mapped to `(A - 2) y` (the correction for the consistency of the contraction of Lackner et al., arXiv:1411.0495, written for the operator). The correction uses only `rho`, `lambda`, and `A`.
- **Exact test.** The identity above to `1e-10` for a random `y`, and no change of the replacement for a determinant.
- **If A0 finds no violation**, this item is recorded as not required.

### A4. Terms `c^dag_k c_k' n_l n_x` in the evolution

- **Change.** A third array `Z[k, k', l, x]` with `N^4/2` coefficients, with the source from `theta` and `Y` restricted to this class, and the rule of contractions for the rank 4, `C z - C^2 z/2 + Lambda z + C^3 z/6 - C Lambda z` (the term with the cumulant of three nucleons is omitted and its omission is stated). The readout requires the density of three nucleons with two diagonal indices, which is
  computed with `ExactNucleus` in the small boxes and from sampled positions for a large nucleus.
- **Exact test.** The error of `C(t)` without the field increases as `t^4` in place of `t^3`, and the equations agree with `rlm3d/separate_field.py` at rank 3 restricted to the class.
- **Expectation.** The diagnostic of the proposals indicates that the closure and not the class of operators is the limit, so that `t05` may increase without a gain of the response at 10 MeV. A result without a gain is reported as such.

### A5. Correction with products of two `lambda`

- **Change.** The first neglected contribution to `dC/dt` contains the complete contractions of the removed normal ordered term of rank 3 with `Theta^dag`. The part with one `lambda` from each of the two operators requires no new density. It is added to `d theta/dt`.
- **Derivation first**, with the generalized Wick theorem, in the appendix of the note. Cost about `N^6`, so that it is tested in the small boxes and its cost at `L = 4` is estimated before a run there.
- **Exact test.** The contraction against the Fock space at 3 sites for an exact state of 4 nucleons.

### A6. Damping of the normal ordered part of rank 2

- **Change.** The part of `Y` that remains after its contraction with `rho` is subtracted is damped with a rate `gamma`, and the response is extrapolated to `gamma = 0` from three values. The rates are fixed from A0 as 0.5, 1, and 2 times the largest growth rate.
- **Test.** For two nucleons without a field the limit `gamma = 0` is exact. The dependence on `gamma` is shown in a figure.
- **Risk.** The arguments in the literature are for diffusive systems, and the response of a nucleus in a small box consists of a small number of levels.

### A7. Densities that are stationary under the truncated equations

- **Change.** `rho` and `lambda` are determined such that the ground state densities do not change under the truncated equations of motion, starting from the exact ones, and are used in the field. The size of their difference from the exact densities is recorded.
- **Run** only on Benchmark 2, since the purpose is the sensitivity to the state at `A = 16`. If the iteration does not converge in 200 steps, this is recorded and the item is ended.

### A8. Correlator corrected by the estimate

- **Change.** `C(0) - i int_0^t <Theta(s) J> ds` in place of `C(t)`, with its own estimate and rule for the last time. No cost.
- **Earlier value.** 3.5 to 2.4 percent for (4, 8), and no gain for 8 nucleons. It is run on all benchmarks since it is free, and on Benchmark 3 in every case.

## Part B. Reference of the best closure (small boxes only)

For each case of Benchmark 1 where it fits, the response from the diagonalization of `H` in the span of `O |Psi>` is computed for the operators of rank 1 and, for (4, 8) and (8, 8), of rank 2 (`probe_closure/exp2b.py`, `review/proj.py`). The values are a column of the tables of the note with the label "best closure for these operators". They show how much of the error of each technique is caused by the
closure. Earlier values at 10 MeV: 0.7, 7.0, and 1.6 percent at rank 1 for (4, 8), (8, 8), and (16, 8), and 0.6 percent at rank 2 for (8, 8). This code stays in `reports/` and `scripts/` and is not added to the package.

## Part C. Separate operators (after Part A, and only if time remains)

The proposals found that the error of the correlator increases as about `t^5.8` and that no field reaches `T = 1 MeV^-1` for nucleons at one site. These tests therefore determine whether a gain of a factor of 1.5 in the time holds in the engines, and they are not expected to change the conclusion on the separate operators.

- **C0. Scaling of the error.** The error of the correlator against `V` and the hopping scaled separately at `L = 2`, `A = 3`, with the Trotter circuit and the state with the same circuit as the reference. Earlier value: `(V t)^2 (t_h t)^3.8`. This finding came from one agent and was not repeated.
- **C1. Transition field.** `rho_tr = Phi (E^T Phi)^-1 E^T` in `rlm3d/separate_sparse.py` (`_rhs`) as a new value `"transition"` of the field, with the modes of the sink as an argument. Also the fixed density of the modes of the source, which gave most of the gain. A regularization at the times where `E^T Phi` is singular is the switch to the density of the bra if the smallest singular value is below a
  threshold that is fixed before the runs. Runs: weight 3 and 5, `L` = 2 and 3, `A` = 3 and 4, `a = 4 fm`, nucleons at one site and separated nucleons, in the form of the table "Results for nucleons at one site". Exact test: for a determinant as the bra and a determinant as the ket the removed terms have a vanishing matrix element.
- **C2. `Lambda` in the pair operators** (`PairField.derivative` in `rlm3d/pair_cubic.py`), tested against `TwoDeuterons.exact` at `L = 2`. It is run only if C1 shows a gain.

## Order of the work

1. Baselines and A0. 2. A8 and A1 in the small boxes. 3. Part B. 4. A3 (if required), A2, and A5. 5. A4 and A6. 6. A7. 7. Combinations. 8. Benchmark 3 for the techniques that pass. 9. The note. 10. Part C if time remains.

Each technique is committed with its test and its rows of `data/explore_truncation.csv`. A technique whose derivation or exact test fails is recorded in `PLAN.md` with the reason and is not run on the benchmarks. If the time of the session ends, the finished techniques are recorded and the note is written for them, with the others listed as not tested.

## The note

`writeup/truncation_note.tex`, written with the `mimic` skill, with figures made with the `plotstyle` skill (`scripts/plot_truncation.py`, figures in `figures/`).

1. The method and the present rule, and the result that this rule is the complete rule of contractions for the rank 3.
2. The diagnostics of A0.
3. One subsection for each technique with its equations, its exact test, and its result.
4. A table of all techniques against the criteria, with the error at 10 and 20 MeV for each case of Benchmark 1, Benchmark 2, and Benchmark 3, and the column of the best closure.
5. A figure of the error against `A` for the baselines and the techniques that reduce the error, and a figure of the response of helium-4 at `L = 4` for the best technique against the exact one.
6. A section on a large nucleus that states, for each technique that reduces the error, the densities it requires, the cost at `L` = 4 to 6, and what was not tested (a box of normal size, more than 16 nucleons, an open shell with an approximate state).
7. The techniques that do not work, with their numbers.

The note does not state that a technique can be used for a large nucleus unless all five criteria are met. The limits of the benchmarks (boxes of at most 6 fm for more than four nucleons, one momentum, a response with a small number of levels) are stated in the note.

## Results to record

A new section of `PLAN.md` after "Proposals for the mean field truncation on the cubic lattice" with the tables of the note, the commands in `scripts/README.md`, the new files in the file layout, and the note in the table of `CLAUDE.md`. The open decision "Accuracy of the response for more nucleons" in `CLAUDE.md` is updated with the result, and the selection of a technique as the method of the project is
left as a decision for Anthony.

## Verification

- `python -m pytest`, with the new tests of every term.
- The baselines reproduce `data/explore_nucleon_number.csv`, and the default arguments of the scripts give the recorded values.
- Every number of the note is in `data/explore_truncation.csv` or a file that the note names, and no file in `data/` or `figures/` is overwritten or deleted.
- The note compiles with `pdflatex`.
