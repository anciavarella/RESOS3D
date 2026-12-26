# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

The code is written in the stages of `PLAN.md`, with one cloud session per stage. The package
`rlm3d/` contains the basis, the Hamiltonian, its Majorana form, and the Trotter factors (Stage 1),
the sources, the exact two-nucleon reference, the estimator, and the tuning (Stage 2), the
dictionary engine of the Majorana propagation (Stage 3), the dictionary engine in the basis `{1, c,
c^dag, c^dag c}` (Stage 5), the fast engine in this basis (Stage 4), the results of the first
milestone (Stage 6, `writeup/milestone_note.tex`), the exact reference and the estimators with one
pion exchange (Stage 7, `writeup/ope_estimator_note.tex`), the propagation with one pion
exchange (Stage 8), the results with one pion exchange (Stage 9,
`writeup/ope_results_note.tex`), the exact reference for three nucleons (Stage 10), the estimator for neutron-deuteron scattering (Stage 12, `writeup/nd_estimator_note.tex`), the results in its quartet
channel (Stage 13, `writeup/nd_results_note.tex`), the propagation of the triton (Stage 11), the fast engine for Majorana monomials with the scan of its truncation rules (Stage 14), and the truncation record for the vacuum sector with the extension of correlators in time (Stage 15). The results of the Majorana propagation are in `writeup/majorana_note.tex`. The results of the separately evolved operators are in `writeup/separate_note.tex`. Read `PLAN.md` before any work, and follow its rules for cloud sessions. Add
further commands to the list below when they are introduced. Each open decision below is settled
with Anthony at the stage that `PLAN.md` assigns to it, and a session does not choose for him.

## Commands

All commands are run from the root of the repository.

- `python -m pytest` runs all tests (about two minutes). `python -m pytest tests/test_majorana.py`
  runs one file.
- `python scripts/count_rotations.py [--out FILE]` counts the factors and rotations of `H_2` for
  `l_max <= 2`. An existing file is not overwritten.
- `python scripts/scan_reference.py PART` with `basis`, `time`, or `settled` produces the scans of
  Stage 2 in `data/`. Rows that are already in the files are skipped. Set
  `OMP_NUM_THREADS=1` when several scripts run at the same time.
- `python scripts/measure_dict.py PART L_MAX N_R [options]` with `error` or `rows` measures the
  dictionary engine and appends to `data/stage3_*.csv` (`--help` lists the options). The part `bound`
  gives the number of monomials without truncation.
- `python scripts/measure_opbasis.py L_MAX N_R [options]` does the same for the basis
  `{1, c, c^dag, c^dag c}` and appends to `data/stage5_error.csv`.
- `python scripts/measure_fast.py error L_MAX N_R [options]` and
  `python scripts/measure_fast.py speed A L_MAX N_R` measure the fast engine and append to
  `data/stage4_*.csv`.
- `python scripts/measure_rows.py error L_MAX N_R [options]`, `python scripts/measure_rows.py scan L_MAX N_R --rules NAME ... --deltas DELTA ...`, and
  `python scripts/measure_rows.py speed L_MAX N_R [options]` measure the Majorana propagation with the engine `rlm3d/prop_rows.py` and append to
  `data/stage14_error.csv` and `data/stage14_speed.csv` (`--help` lists the rules of the truncation). The part `ratio` prints the number of rows for an error of 0.01.
- `python scripts/measure_mean_field.py scan L_MAX N_R --rules NAME ... --deltas DELTA ... [--processes N]` measures the replacement of removed Majorana monomials by shorter ones with a mean field (`rlm3d/prop_mean_field.py`) and appends to
  `data/explore_mean_field.csv` (`--help` lists the options, and the rules are in `RULES`). The part `ratio` prints the number of rows for an error of 0.01.
- `python scripts/measure_mean_field_triton.py N_R [options]` applies these rules to the operator `c c c` of the triton and appends to `data/explore_mean_field_triton.csv`.
- `python scripts/measure_separate_field.py scan N_R A [options]` computes correlators of `A` nucleons from separately evolved operators with a cutoff of the rank and a mean field from the other nucleons (`rlm3d/separate_field.py`) and appends to `data/explore_separate_field.csv`.
  The part `summary` prints the times up to which the error is small.
- `python scripts/measure_pair_scattering.py N_R A [options]` compares the mean field, the projection, and the common exponent (`rlm3d/pair_scattering.py`) for the correlator of `A` nucleons with `l_max = 1` by default and appends to `data/explore_pair_scattering.csv`.
- `python scripts/measure_weight.py PART N_R A WEIGHT [options]` with `scan` or `cutoff` measures the error of the correlator of `A` nucleons as a function of the largest weight of the separate operators `c(t)` and the number of products above a cutoff `delta`, and appends to `data/explore_weight.csv` or `data/explore_weight_cutoff.csv`. The part `count` prints the numbers of products.
- `python scripts/measure_separated.py N_R WEIGHT ORBITAL ... [options]` measures the error of the separate operators `c(t)` for pairs that are separated in space, with a cutoff of the weight and of the coefficients, compares it with the contribution of the interaction between the pairs, appends to `data/explore_separated.csv`, and saves the correlators in `data/explore_separated_*.npz`.
- `python scripts/measure_operator_product.py N_R WEIGHT ORBITAL ... [options]` computes the correlator from the separate operators `c(t)` without the state of `A` nucleons (`rlm3d/operator_product.py`), compares it with the exact evolution in the sector of the source, appends to `data/explore_operator_product.csv`, and saves the correlators in `data/explore_operator_product_*.npz`.
- `python scripts/measure_residual.py N_R WEIGHT ORBITAL ... [options]` compares the error of the correlator from the separate operators with an estimate that requires no exact reference (`residual` in `rlm3d/operator_product.py`) and appends to `data/explore_residual_phase.csv`.
- `python scripts/measure_tuned.py N_R WEIGHT ORBITAL ... [--reference] [--no-trap] [options]` computes the correlator from the separate operators with the tuned couplings and the estimate of the error, appends to `data/explore_tuned.csv` or `data/explore_tuned_free.csv` (without the penalty), and saves the correlators. `python scripts/transform_error.py [--energies MIN MAX] [--trap]` prints the error of their Fourier transform.
- `python scripts/measure_nd_separate.py compute A_FM L_MAX WALL [options]` computes the neutron-deuteron correlators of the quartet channel from separate operators `c(t)` with weight 3 (`rlm3d/nd_separate.py`) and the exact ones, and saves them in `data/explore_nd_separate_*.npz` (5 to 30 minutes). The part `analyze` applies the LSZ reduction for pairs at a point and for sources with the deuteron and appends to `data/explore_nd_separate.csv`.
- `python scripts/measure_nd_field.py N_R L_MAX [--weight5]` compares the deletion of the terms of rank 3 with the mean field of the pair for these correlators and appends to `data/explore_nd_field.csv`. Set `OMP_NUM_THREADS=1` when several of these scripts run at the same time.
- `python scripts/measure_dd_separate.py compute A_FM L_MAX WALL [options]` computes the correlators of two deuterons with `S = 2` from separate operators with weight 3, 4, and 5 (`rlm3d/dd_separate.py`) and the exact ones, and saves them in `data/explore_dd_separate_*.npz` (7 to 40 minutes). The part `analyze` applies the LSZ reduction and appends to `data/explore_dd_separate.csv`.
- `python scripts/measure_pair_field.py N_R L_MAX DISTANCE [options]` computes the correlator of two deuterons with `S = 2` from two pair operators with a mean field from the other pair (`rlm3d/pair_field.py`) and appends to `data/explore_pair_field.csv` (a few seconds to 70 minutes). Set `OMP_NUM_THREADS=1`, since the script uses several processes.
- `python scripts/plot_majorana.py` draws the figures of `writeup/majorana_note.tex` from the data of Stages 14 and 15 and `data/explore_mean_field.csv` and does not overwrite existing files.
- `python scripts/plot_separate.py` draws the figures of `writeup/separate_note.tex` from the data of the separately evolved operators and does not overwrite existing files.
- `python scripts/measure_lost.py run [--seconds S] [--processes N]` repeats the runs of Stage 14 at `l_max = 0` with the record of the removed vacuum amplitudes and appends to `data/stage15_lost.csv` (about 25 minutes with 3 processes). The part `check` does this for 1S0 and for `l_max = 1` and appends to `data/stage15_lost_check.csv` (about 7 minutes). The part `summary [--check]` prints the comparison with the error.
- `python scripts/extend_correlators.py PART T_MAX ...` with `nn` or `nd` extends exact correlators from `T_MAX` and appends the scattering observables to `data/stage15_extend_nn.csv` or `data/stage15_extend_nd.csv`. The part `compute` writes the two-nucleon spectra, and `summary` prints the tables.
- `python scripts/milestone.py PART` with `phase SET`, `time`, `cm`, `omega0`, or `engine` computes the
  results of the first milestone and appends to `data/stage6_*.csv`.
  `python scripts/plot_milestone.py` draws the figures and does not overwrite existing files.
- `python scripts/scan_ope.py CHANNEL SET [--tuning forward|tau]` computes the scans with one pion
  exchange and appends to `data/stage7_ope_<channel>.csv`. `python scripts/plot_ope.py` draws the figure.
- `python scripts/measure_ope.py error A_FM N_R L_MAX [options]` and
  `python scripts/measure_ope.py cost A N_R L_MAX` measure the fast engine with one pion exchange and
  append to `data/stage8_ope_*.csv`.
- `python scripts/ope_results.py CHANNEL [options]` computes the phase shifts with one pion exchange with and
  without the excited states of the center of mass and appends to `data/stage9_ope_<channel>.csv`.
  `python scripts/plot_ope_results.py` draws the figures and does not overwrite existing files.
- `python scripts/scan_triton.py FORM A_FM L_MAX [options]` tunes the three-body coupling of the triton in the exact
  reference (`constant`, `profile`, or `raw`) and appends to `data/stage11_triton.csv`. With `--cutoff LAMBDA` the angular momenta are
  restricted to `l <= LAMBDA r`, and the file is `data/stage11_triton_cutoff.csv`. The files of Stages 10 and 12
  contain profiles with a wrong weight (`PLAN.md`, "Correction of the three-body tuning").
- `python scripts/triton_free.py A_FM LAMBDA WALL [options]` computes the triton with the cutoff `l <= LAMBDA r` and the
  three-body coupling tuned without the penalty, and appends to `data/stage11_triton_free.csv`.
- `python scripts/triton_kinetic.py A_FM LAMBDA WALL [--momentum K]` computes the kinetic energy of the center of mass of the triton and
  appends to `data/stage11_kinetic.csv`.
- `python scripts/measure_triton.py engine A_FM N_R L_MAX [options]` and `python scripts/measure_triton.py majorana N_R [options]` measure the
  propagation of the triton and append to `data/stage11_engine.csv` and `data/stage11_majorana.csv`.
- `python scripts/scan_nd.py COUPLING A_FM L_MAX WALL [options]` computes the neutron-deuteron amplitude of the quartet
  channel (`pair` or `radial` coupling) and appends to `data/stage12_nd.csv`.
- `python scripts/nd_phase.py A_FM L_MAX WALL [options]` computes `k cot(delta)` of the quartet channel at `omega = 1 MeV`
  and saves the amplitudes in `data/stage12_matrix_*.npz`. An existing file is read.
- `python scripts/check_nd_sources.py A_FM L_MAX WALL [options]` compares the neutron-deuteron amplitude of different
  operators, computes the overlap with the deuteron on the lattice, and appends to `data/stage12_sources.csv`.
- `python scripts/scan_three_body_cutoff.py A_FM L_MAX [--wall W]` computes the three-body coupling at the first radius
  and appends to `data/stage11_cutoff.csv`.
- `python scripts/nd_results.py` computes the scattering length and `k cot(delta)` from the files `data/stage12_matrix_*.npz` and
  appends to `data/stage13_nd_results.csv`. `python scripts/plot_nd.py` draws the figures of Stage 13 and does not overwrite existing files.
- `python scripts/measure_nd.py A_FM N_R L_MAX [options]` measures the fast engine for the quartet channel and appends to
  `data/stage13_nd_engine.csv`.
- `python scripts/measure_factorized.py A_FM N_R L_MAX [options]` compares the correlator of two deuterons with `S = 2` from separately evolved operators `c(t)` with the exact
  evolution and appends to `data/explore_dd_factorized.csv`. The part `counts` writes the numbers of coefficients.
- `python scripts/measure_dd_integral.py A_FM N_R L_MAX [options]` solves the integral equation in time for two deuterons with `S = 2` and appends to `data/explore_dd_integral.csv`.
- `python scripts/dd_trap.py A_FM N_R L_MAX --trap W` computes their scattering length from the energy in a harmonic trap and appends to `data/explore_dd_trap.csv`.
- `python scripts/measure_dd.py A_FM N_R L_MAX [options]` propagates the product of four operators `c` for two deuterons with `S = 2` with the cutoff `delta` and appends to `data/explore_dd_propagation.csv`.
- `python scripts/measure_pair_blocks.py A_FM N_R L_MAX [options]` multiplies separately evolved products `c c` for two deuterons after the removal of small coefficients and appends to `data/explore_pair_blocks.csv`.
  `python scripts/measure_three_pairs.py A_FM N_R L_MAX PAIRS [options]` does the same with a cutoff of the rank for two or three pairs and appends to `data/explore_three_pairs.csv`.
- `python scripts/measure_pair_powers.py A_FM N_R L_MAX [options]` multiplies the pairs with a cutoff of the rank for up to four pairs and several values of `epsilon`, appends to `data/explore_pair_powers.csv`, and saves the correlators in `data/explore_pair_powers_*.npz`.
- `python scripts/measure_pair_exponent.py A_FM N_R L_MAX [options]` evolves up to four pairs with a truncated exponent, compares it with the Trotter step for different numbers and lengths of the segments, and appends to `data/explore_pair_exponent.csv`.
- `python scripts/fit_complex_energy.py [options]` fits `p cot(delta)` of two nucleons at complex energies with `epsilon` up to 8 MeV, with errors added to the exact correlator, and appends to `data/explore_complex_energy.csv`.
- `python scripts/fit_nd_complex_energy.py [options]` does the same for the neutron-deuteron amplitude of the quartet channel in the continuum with three forms of the fit and appends to `data/explore_nd_complex_energy.csv`.
- `python scripts/nd_correlator_errors.py PART A_FM L_MAX WALL [options]` with `compute` saves the neutron-deuteron correlators of the quartet channel as Lanczos coefficients in `data/explore_nd_lanczos_*.npz` (5 to 10 minutes), and with `analyze` adds errors to them,
  applies the LSZ reduction at `epsilon` up to 8 MeV, and appends to `data/explore_nd_correlator_errors.csv`.
- `python scripts/count_four_nucleons.py [--a A_FM] [--l-max L ...] [--wall W ...] [--cutoff LAMBDA]` counts the amplitudes of two deuterons with `S = 2` and total orbital angular momentum zero and appends to `data/explore_dd_count.csv`.
- `python scripts/count_pair_blocks.py [--l-max L ...] [--n-r N ...]` counts the coefficients of the separately evolved products `c c` coupled to a total angular momentum and appends to `data/explore_pair_blocks_coupled.csv`.
- `python scripts/scan_nd_size.py A_FM L_MAX WALL [options]` computes the neutron-deuteron scattering length of the quartet channel at small sizes and appends to `data/explore_nd_size.csv`.
- `python scripts/dd_reference.py compute A_FM L_MAX WALL [options]` computes the correlators of two deuterons with `S = 2` from the exact state of four nucleons and saves the Lanczos coefficients in `data/explore_dd_reference_*.npz` (4 to 30 minutes),
  and `python scripts/dd_reference.py analyze A_FM L_MAX WALL` computes the scattering length from this file and appends to `data/explore_dd_reference.csv`. With `--operators deuteron` the pairs contain the wavefunction of the deuteron, and the files are `data/explore_dd_deuteron*`. `--lattice-mass` uses the kinetic mass of the lattice in the analysis, and the part `energies` prints the norms and the lowest energies of the sources.
- `python scripts/ope_separable.py` computes the number of separable terms of one pion exchange and appends to `data/explore_ope_separable.csv`.
- `python scripts/measure_cubic.py PART L ...` with `rows L SOURCE`, `separate L A`, `operators L A`, `sparse L A`, `propagate L`, or `phase L` applies the mean field propagation on the periodic cubic lattice with `L^3` sites (`rlm3d/cubic.py`) and appends to `data/explore_cubic_*.csv`. `rows` replaces removed Majorana monomials,
  `separate` evolves the operators `c(t)` separately with the state of `A` nucleons, `operators` does this up to weight 3 without this state (`rlm3d/separate_cubic.py`), `sparse` does this for weight 5 with a cutoff `delta` of the coefficients (`rlm3d/separate_sparse.py`), `propagate` evolves the pair with total momentum zero (`rlm3d/prop_cubic.py`) and computes the phase shift, and `phase` computes the exact phase shifts of the pair (`--help` lists the options).
- `python scripts/scan_time_window.py PART` with `nn A_FM L` or `nd [--a A] [--wall W] [--eps E ...]` applies the RESOS estimator to exact correlators that are known up to a time `T` with `epsilon` changed with `T`, and appends to `data/explore_time_window_nn.csv` or `data/explore_time_window_nd.csv` (1 to 6 minutes). The part `summary` prints both files.
- `python scripts/measure_pair_cubic.py run A_FM L [--distance D | --momentum0] [options]` compares the correlator of two deuterons with `S = 2` on the cubic lattice from two pair operators with a mean field (`rlm3d/pair_cubic.py`) with the exact one and appends to `data/explore_pair_cubic.csv` (seconds for `L = 3`, and 5 to 25 minutes for each form for `L = 4`). Forms with the ending `:p` use definite momenta. The errors for `epsilon` of 1 to 10 MeV are in `data/explore_pair_cubic_eps.csv`, and the correlators in `data/explore_pair_cubic_corr_*.npz`. The part `summary` prints the file.
- `python scripts/measure_dd_cubic.py compute A_FM L [--binding B]` saves the exact correlator of two deuterons with zero momentum on the cubic lattice as Lanczos coefficients in `data/explore_dd_cubic_*.npz` (seconds for `L <= 5`, 2 minutes for `L = 6`), and the part `analyze` applies the RESOS estimator (`rlm3d/dd_cubic.py`) and appends to `data/explore_dd_cubic.csv`.
- `python writeup/check_matrix_elements.py` compares the formulas of the note with quadrature.

## Goals

The project computes time-ordered correlators in 3D pionless EFT and extracts scattering
observables from them with Real-time Estimators for Scattering Observables (RESOS). The RESOS papers
are in `..\DeuteronScattering\References\` (`RESOSLetter.pdf`, `RESOSFormalism.pdf`,
`RESOSLongPaper.pdf`). The sibling project `..\DeuteronScattering` is the 1+1D implementation
(quimb and IBM hardware), and its `CLAUDE.md` describes the estimator and the conventions used there.

1. Two interactions are studied. The first is leading order pionless EFT (contact interactions).
   The second adds one pion exchange.
2. The single-particle basis is `|r l m>`, where `r` is a point of a radial lattice and `l, m` are
   the orbital angular momentum quantum numbers. Nucleons also carry spin and isospin.
3. The Hamiltonian is written in second quantization in this basis.
4. The center of mass is confined with the energy penalty `omega^2 r_CM^2` added to the Hamiltonian.
5. The time evolution is performed with operator propagation in the basis `{1, c, c^dag, c^dag c}`
   (changed on 2026-12-22 from Majorana-based Pauli path propagation). Determining how accurately and
   at what cost Majorana propagation computes these correlators remains a goal of the project, and it
   is studied with the dictionary engine at small sizes.

The first milestone is the NN two-body problem with the leading order contact interaction. The
correlators and the RESOS phase shifts are compared with an exact two-body calculation. One pion
exchange and systems with more nucleons follow after this milestone.

## Hard rules

1. **All comments, docstrings, notes, and READMEs are written with the `mimic` skill.** Load the
   skill before writing or editing them.
2. **Exact validation is required.** Every propagation routine is checked against an exact result
   (sparse-matrix evolution in the same truncated basis, or a few-body solution) at a small basis
   size before it is used at larger sizes. The truncation error of the propagation is reported
   together with every result.
3. **Do not delete data or figures.** Look at a file before overwriting it. The folder is a git
   repository with the remote `https://github.com/anciavarella/RESOS3D.git`. Commit or push only
   when Anthony asks. The one standing exception is a cloud session that works on a stage of
   `PLAN.md`. It may commit to and push its own branch `stage-N-<name>`. It does not open a pull
   request, does not merge, and does not push to `main`.
4. **Every git branch that a session creates has a name that describes the work done in it** (for
   example `separated-nucleon-test`). Generated names without a relation to the work are not used
   (Anthony, 2026-12-25).

## Environment

Python is the conda environment `stateprep` at `C:\Users\Work\anaconda3\envs\stateprep`
(Python 3.11, numpy, scipy, matplotlib, jupyter, quimb, qiskit). It is not on the Git Bash `PATH`.
Call it as `/c/Users/Work/anaconda3/envs/stateprep/python.exe` (Bash) or
`C:\Users\Work\anaconda3\envs\stateprep\python.exe` (PowerShell). Do not use the conda base
environment, the `C:\ProgramData\Anaconda3` install, or the Windows Store `python` alias. Ask before
installing or upgrading packages.

A cloud session runs on Linux and does not have this conda environment. It uses the Python of the
session with `pip install -r requirements.txt` (numpy, scipy, numba, matplotlib, pytest), and asks
before adding a package to that file. The copies of the `mimic` and `plotstyle` skills in
`.claude/skills/` are the ones a cloud session loads. The sibling project `..\DeuteronScattering`
and the RESOS papers are not in this repository, and the estimator formulas needed here are in
Section V of `writeup/hamiltonian_basis_note.tex`.

## Structure of the calculation

These points follow from the goals above and constrain any implementation.

- A mode is labeled by `(r, l, m, spin, isospin)`. The number of modes is
  `4 N_r (l_max + 1)^2`. Therefore, the cutoff `l_max` and the radial lattice size `N_r` determine
  the cost.
- The basis is centered on a fixed origin, so the Hamiltonian is rotation invariant but not
  translation invariant. The penalty `omega^2 r_CM^2` controls the center-of-mass motion. With
  `r_CM = (1/A) sum_i r_i`, the penalty contains a one-body term (`r_i^2`, diagonal in `r, l, m`)
  and a two-body term (`r_i . r_j`, which changes `l` by one unit on each particle). The prefactor
  depends on the particle number `A`, which is fixed in each correlator.
- The kinetic term is diagonal in `l, m` and couples neighboring radial points, with the
  centrifugal term `l(l+1)/r^2` on the diagonal.
- A contact interaction between two particles is local in `r` but couples all `l, m` in the
  single-particle basis. Therefore, `l_max` acts as an angular regulator of the contact interaction
  and the dependence of the results on `l_max` has to be studied.
- One pion exchange contains a tensor force, which couples orbital angular momentum to spin.
- In Majorana propagation the operator is evolved in the Heisenberg picture as a sum of Majorana
  monomials, and the sum is truncated (for example by monomial length or coefficient size). No
  Jordan-Wigner ordering of the modes is required. The correlators are vacuum matrix elements such
  as `<0| O(t) O^dag(0) |0>`, so only the monomials with a nonvanishing vacuum expectation value
  contribute to the final result.
- `PROPAGATION_OPTIMIZATIONS.md` records the optimizations of the Pauli-path propagation engine of
  the StatePrep2D project that apply to the Majorana propagation (in-place update of pairs, hash
  index, truncation records, rules for Numba kernels), the Majorana identities that replace the
  Pauli algebra, and the parts of that engine that do not apply. Read it before the engine is
  designed.

## Settled decisions

- Center of mass and infrared regulator. The radial lattice is infinite and has no outer wall. The
  infrared regulator comes from the finite evolution time and from the truncation of the Majorana
  propagation. The hierarchy `a << b << R` is used, where `a` is the radial spacing,
  `b = (M omega)^(-1/2)` is the width of the center-of-mass ground state, and `R` is the largest
  relative separation reached in the evolution. An angular cutoff `l_max ~ R/b` is expected to be
  required. The center-of-mass energy is removed in two ways, which are compared. The first
  subtracts `3 omega/2` analytically, and the second measures it from a separate correlator in the
  same basis.
- Radial lattice. The grid is uniform with `r_n = n a` for `n = 1, 2, ...`, and the point `r = 0`
  is excluded. The modes are defined with the reduced radial wavefunction `u = r R`, so the field
  operator is `psi(r) = sum_{n l m} c_{n l m} Y_{l m}(r_hat) / (r_n sqrt(a))`. The kinetic term uses
  the nearest-neighbor stencil
  `-(1/2 m a^2)(u_{n+1} - 2 u_n + u_{n-1}) + l(l+1)/(2 m r_n^2) u_n`. A single global `l_max` is
  used at all radii.
- Contact interaction. The leading order contact is written in the Wigner form
  `H_C = (1/2) int d^3r [C_S (psi^dag psi)^2 + C_T (psi^dag sigma psi)^2]`, normal ordered. In the
  two-nucleon channels this gives `C_{1S0} = C_S - 3 C_T` and `C_{3S1} = C_S + C_T`. The full
  interaction, including the pair terms with every pair angular momentum `L <= 2 l_max` about the
  origin, is used, so that the same Hamiltonian applies to systems with more than two nucleons. The
  reduced form that keeps only the `L = 0` pair term is not used. The couplings `C_S` and `C_T` are
  tuned with the RESOS estimator applied to the exact two-body correlator in the same truncated
  basis, and they depend on the radius (next item). A discrete variable representation in angle, with the modes `|r, Omega_q>` on an angular
  quadrature grid, is kept as a fallback in case the number of terms in the `|r l m>` basis is too
  large.
- Couplings that depend on the radius (2026-12-22). The couplings are functions `C_S(r_n)` and
  `C_T(r_n)`, since the cutoff `l_max/r` of a single `l_max` depends on the radius and constant
  couplings do not give a constant `p cot(delta)` (`PLAN.md`, "Results of Stage 2"). In each channel
  `C_ch(r_n)` is determined on the exact two-nucleon problem by the condition that the `0s` state has
  the target amplitude at `E = -5 MeV` without a transition to other center-of-mass states
  (`wigner_couplings` in `rlm3d/tuning.py`). The targets are `a_s = 5.42 fm` for 3S1 and `-23.7 fm`
  for 1S0. The profile depends on `a`, `l_max`, and `omega` and is computed again if one of them is
  changed. The source of the correlator contains the factor `C_ch(r)`, and the amplitude is
  `T(E) = <0s|C_ch|0s> + G(E)` in place of `C_ch + C_ch^2 G(E)` (`amplitude_from_correlator`).
- Numerical parameters for the first milestone (2026-12-22). The first comparison with the Majorana
  propagation uses `a = 2 fm`, `N_r = 5` (wall at 10 fm), `omega = 4 MeV`, `epsilon = 4 MeV`,
  `T = 1 MeV^-1`, `dt = 0.005 MeV^-1`, and `l_max = 1`, followed by `l_max = 2`. This size does not
  satisfy `a << b` or `omega >> epsilon`, and it tests the propagation and not the phase shift. The
  accurate reference uses `a = 1 fm`, `l_max = 16`, `omega = 4 MeV`, `epsilon = 2 MeV`, and a wall at
  24 fm.
- Interpolating operators and estimator (starting point). The interpolating operator is the local
  pair operator of the contact interaction with the center of mass in the trap ground state,
  `O^dag_{ST} = int d^3R phi_0s(R) P^dag_{ST}(R)`, where `phi_0s` is the oscillator ground state
  for mass `M = 2m` and `P_{ST}` is the pair `psi psi` at one point projected onto spin `S` and
  isospin `T`. One component is computed per channel, `T_z = 0` (np) for 1S0 and `S_z = +1` for
  3S1. The other components are used only to check the symmetry of the truncated propagation. With
  `G(E)` the Fourier transform of the correlator, the estimator is `T(E) = C_ch + C_ch^2 G(E)` and
  `p cot(delta) = -(4 pi/m) Re T^{-1}`. The unitarity relation `Im T^{-1} = m p/(4 pi)` is used as a
  check. The correlator at `C = 0` gives the free bubble `I(E)` and the alternative form
  `T^{-1} = 1/C_ch - I(E)`. The off-diagonal correlators between the `0s` source and a `1s`
  center-of-mass source are part of the first milestone and measure the mixing of the
  center-of-mass and relative motion.
- Form of the estimator at finite `epsilon` (2026-12-22). The phase shift is obtained from
  `p cot(delta) = Re[-(4 pi/m) T^-1(E) + i sqrt(m (E + i epsilon))]` (`p_cot_delta_complex` in
  `rlm3d/estimator.py`), and the imaginary part of the bracket measures the violation of unitarity. This
  replaces `-(4 pi/m) Re T^-1` of the previous item, which contains a shift from the complex momentum at
  `E + i epsilon` and is kept only for comparison.
- Center-of-mass penalty. The penalty is
  `H_pen = (m omega^2/2A) [sum_i r_i^2 + sum_{i != j} r_i . r_j]`, where the one-body term is
  exact (`r_n^2`, diagonal) and the two-body term is projected onto the truncated basis. The
  two-body term couples all pairs of radii and is expected to dominate the cost of the propagation.
  Therefore, at small basis sizes, it is compared with the case `omega = 0`, where the center of
  mass is free and its motion is divided out analytically. For a Gaussian center-of-mass source of
  width `b`, the factor is `(1 + i t/(2 M b^2))^(-3/2)` (corrected in Stage 2, for a source
  proportional to `exp(-R^2/(2 b^2))`). With the penalty, `omega` is chosen in the
  window `b = (M omega)^(-1/2) >> a`, `omega >> epsilon`, and `l_max >~ R(T) sqrt(M omega)`. The
  independence of `p cot(delta)` from `omega` is used as a systematic check.
- One pion exchange (after the first milestone). The local potential
  `V_pi(r) = (g_A^2 m_pi^2/(48 pi f_pi^2)) tau_1.tau_2 [sigma_1.sigma_2 Y(r) + S_12(r_hat) T(r)]`,
  with `Y = e^{-x}/r`, `T = (1 + 3/x + 3/x^2) e^{-x}/r`, and `x = m_pi r`, is used. Both `Y` and `T`
  are multiplied by the local regulator `f(r) = 1 - exp(-(r/R_0)^4)` with `R_0` between about 1.0 and
  1.2 fm. The delta function term in `sigma_1.sigma_2` is dropped and absorbed into `C_S`, since
  `tau_1.tau_2 sigma_1.sigma_2 = -3` in both the 1S0 and 3S1 channels. The
  constants are `g_A = 1.27`, `f_pi = 92.2 MeV`, and the isospin averaged `m_pi = 138 MeV`, without
  charge dependence. In the `|r l m>` basis the potential is diagonal in both radii and is expanded
  in multipoles of `r_hat_1 . r_hat_2` up to `k = 2 l_max`.
- Plan for one pion exchange (2026-12-22, `PLAN.md`, Stages 7 to 9). One pion exchange is iterated to
  all orders in the Hamiltonian, and the couplings `C_ch(r_n)` are tuned again at `E = -5 MeV`. The
  target amplitude at the tuning energy and the target phase shifts are taken from the solution of the
  Schrodinger equation in the continuum with the same regulated potential and a short-range term
  fitted to `a_s`. The energy of the deuteron is a prediction. 1S0 is done before 3S1 with its
  coupling to 3D1.
- Estimator and parameters with one pion exchange (2026-12-22, `PLAN.md`, "Results of Stage 7"). The
  sources contain the full potential and the relative motion at four fixed momenta, and the amplitude is
  interpolated to the momentum of the energy (`rlm3d/ope_estimator.py`, estimator `full`). The
  couplings are tuned such that the amplitude between states with zero momentum at `E = -5 MeV` is
  that of the continuum (condition `forward`). The regulator is `R_0 = 1.2 fm`. The accurate reference
  uses `a = 0.6 fm`, `l_max = 16`, `omega = 4 MeV`, `epsilon = 2 MeV`, and a wall at 24 fm.
- Estimator for 3S1 and wall with one pion exchange (2026-12-22, `PLAN.md`, "Results of Stage 9"). For 3S1
  the matrix of amplitudes contains the states `1s` and `0d` of the center of mass, and the `0s` part of `p K^-1`
  is used (`rlm3d/cm_mixing.py`, estimator `coupled`). The estimator `full` with the `0s` state alone is reported
  as a check and is used for 1S0. The wall is at 36 fm for energies above 10 MeV and at 24 fm below.
- Parameters of the propagation with one pion exchange (2026-12-22, `PLAN.md`, "Results of Stage 8"). The
  engine is compared with the reference for `T = 2 MeV^-1`, `epsilon = 4 MeV`, and the extrapolation in
  `dt^2` from `dt = 0.0025` and `0.00125 MeV^-1`. The largest size is `a = 1 fm`, `N_r = 10`, and
  `l_max = 2`. The phase shifts are obtained with the exact reference.
- Propagation and references. The method under study is Heisenberg propagation of `O(t)` as a sum
  of Majorana monomials. Vacuum-aware pruning is allowed (changed on 2026-12-25, see "Vacuum-aware pruning" below). In the single-mode basis
  `{c, c^dag, n, 1-n}`, every product that contains `c^dag` or `n` on some mode gives zero in
  `<0| O(t) O^dag |0>` at all later times and can be dropped exactly after each Trotter step. The
  propagation with this pruning is the Schrodinger evolution of the bra `<0| O` in the Fock basis.
  For `A = 2` it is the exact two-body evolution, with about `N_modes^2/2` amplitudes, and it is
  the exact reference. It is run with the same Trotter circuit, which isolates the truncation error,
  and in continuous time, which isolates the Trotter error. For `A > 2`, the sparse Fock-space
  evolution of `<0| O` with amplitude truncation is the method against which the cost of Majorana
  propagation is compared. The operator propagation is also tried in the single-mode basis
  `{1, c, c^dag, c^dag c}` in place of the Majorana basis, with the same truncation by coefficient
  size and by the number of modes with an operator other than the identity. The action of a Trotter
  factor on a product of these operators has to be derived (it is not the two-term rotation of a
  Majorana monomial), and the two bases are compared at an equal number of stored terms.
- Trotter scheme. A symmetric second-order Trotter formula is used with the split `H = H_1 + H_2`.
  `H_1` contains the one-body terms (radial hopping, centrifugal term, and one-body trap) and `H_2`
  contains the two-body terms (contact, two-body penalty, and later one pion exchange). The
  quadratic monomials from the normal ordering of the two-body terms remain in the factors of `H_2`,
  so that every factor gives zero on the vacuum. Contact terms at
  different radii commute. The constants from writing `1 - 2n` in Majorana form are tracked so that
  the vacuum energy is zero. The quadratic part is first Trotterized. Its exact application as an
  orthogonal rotation of the Majoranas is tried later as a variant.
- Factors of the Trotter step (2026-12-22). The grouped form is used. The Hermitian fermion terms
  that commute and share monomials form one factor, and equal monomials of a factor are merged into
  one rotation. The groups are the terms on the same four modes, the terms
  `n_b (c^dag_a c_c + h.c.)` with equal `a, c`, and all terms `n_a n_b`. Each factor conserves the
  particle number and gives zero on the vacuum, and the number of rotations is equal to the number
  of merged monomials (counts in `PLAN.md`). The rotations of different groups are not interleaved,
  since a single quartic monomial does not conserve the particle number. The form with one factor
  per fermion term is kept in `rlm3d/trotter.py` as a check.
- Truncation rule. Monomials are dropped if the magnitude of their coefficient is below `delta` or
  their Majorana length exceeds `k_max`. The length cap is not used since 2026-12-25 (see below). The discarded Hilbert-Schmidt weight is reported with every
  result. It does not bound the error of the vacuum correlator, so the comparison with the exact
  reference is the error measure. The branch coefficient is `sin 2 theta ~ dt/(m a^2)`, so `delta`
  and `dt` are scanned together.
- Vacuum-aware pruning (2026-12-25, `PLAN.md`, "Results of Stage 15", decision D1). Truncation rules of the Majorana propagation may use the vacuum. The cap `u <= A` at the end of a Trotter step is part
  of the method, where `u` is the number of modes that carry one of their two Majorana operators and `A` is the number of nucleons (`u_step` in `rlm3d/prop_rows.py`). It is applied by default, and `u_step=None` (`--u-step none` in `scripts/measure_rows.py`) switches it off. It is exact for the vacuum correlators, since every factor
  conserves the number of nucleons. A cap on `u` within a step (`u_max`) is not exact, and its error is reported like that of the other truncations. The dictionary engine `rlm3d/prop_dict.py` contains no pruning that uses the vacuum and remains the reference.
- Position and parameters of the truncation in the Majorana propagation (2026-12-25, `PLAN.md`, "Results of Stage 14"). The cutoff `delta` is applied after every rotation. The length cap `k_max` is not used. No value of `delta` that was tested gives an accurate correlator at the settled size beyond a few steps, and none is fixed for this size.
- Truncation record of the Majorana propagation (2026-12-25, `PLAN.md`, "Results of Stage 15"). The record of the removed vacuum amplitudes (`direct` in `scripts/measure_lost.py`, argument `lost` of `rlm3d/prop_rows.py`) is reported with every run that has no exact reference. It estimates the size of the error within a factor of 3 in about
  90 percent of the cases and is not a bound. It is not used with a cap `u <= A` within a step. The comparison with the exact reference remains the error measure where the reference exists.
- Operators with `c^dag` (2026-12-25, decision D3). The work on the products of separately evolved operators has ended after the count of the coupled coefficients (`PLAN.md`, "Results of items 2 and 6 of the plan of improvements"). The code and the data are kept. Anthony reopened the work on separately evolved operators later on 2026-12-25 for the test of a mean field with operators of a higher rank (`PLAN.md`, "Mean field for separately evolved operators and for three nucleons").
- Operators that contain the wavefunction of the deuteron (2026-12-25, decision D4). They are implemented in the exact reference and do not decrease the spread of the scattering length of two deuterons (`PLAN.md`, "Operators with the wavefunction of the deuteron in the reference for two deuterons"). The work on this scattering length in the exact reference has ended, and the exact correlators are kept as the reference for the propagation.

- Language (2026-12-22). The code is custom Python, with Numba kernels for the fast engine. No
  existing propagation package is used.
- Order of development (2026-12-22). A dictionary engine without optimization is written and
  validated against the exact reference before the fast engine. The row statistics measured with it
  are used to settle the structure of the fast engine.
- File layout and data file naming (2026-12-22). The package is `rlm3d/`, with `tests/`,
  `scripts/`, `data/`, and `figures/`. The modules and the data file names are listed in `PLAN.md`.
- Delivery (2026-12-22). Each cloud session pushes one branch `stage-N-<name>`, and Anthony reviews
  and merges it.

- Order of the stages (2026-12-22). Stage 5 is done before Stage 4.
- Fast engine (2026-12-22). The fast engine `rlm3d/prop_numba.py` is written for the basis
  `{1, c, c^dag, c^dag c}` with at most `A` modes, which is the evolution of `<0| O` in the space of `A`
  nucleons, and not for Majorana monomials (`PLAN.md`, "Results of Stage 4"). This replaces the open
  choices of Section 4 of `PROPAGATION_OPTIMIZATIONS.md`.
- Three nucleons (2026-12-23, `PLAN.md`, "Decisions for three nucleons"). In Stages 10 to 13 the coupling in 3S1 is
  fitted to the pole of the deuteron at -2.22 MeV (`three_nucleon_couplings` in `rlm3d/tuning.py`), and the results for
  two nucleons keep `a_t = 5.42 fm`. A constant `D` and a profile `D(r_n)` of the three-body coupling are both tested in
  Stage 10. The quartet channel is computed before the doublet channel.
- Estimator for the scattering of a bound state (2026-12-23). RESOS obtains the amplitude with LSZ reduction. The
  source is an interpolating operator with the quantum numbers of the neutron and the deuteron, the overlap with the
  deuteron is obtained from the two-nucleon correlator, and the external propagators are divided out.
- Three nucleons after Stage 10 (2026-12-23, `PLAN.md`, "Results of Stage 10"). The profile `D(r_n)` is used
  (`tune_profile` in `rlm3d/exact3b.py`), and the constant `D` is not used. The triton uses `a = 1.5 fm`, `l_max = 12`,
  `omega = 4 MeV`, and a wall at 9 fm. It is a test case and not a physical result, since its center of mass is not
  separated. Stage 12 is done before Stage 11, with the quartet channel first. Before the doublet channel, an angular
  cutoff `l <= min(l_max, Lambda r)` is tested in the exact reference. The single `l_max` stays the settled choice until
  the result of this test is reviewed.
- Neutron-deuteron scattering, quartet channel (2026-12-23, `PLAN.md`, "Results of Stage 12"). For three nucleons the coupling
  `C(L, r_n)` is used (`rlm3d/pair_coupling.py`), and the results for two nucleons keep `C(r_n)`. The estimator uses the overlap `Z`
  measured on the lattice. The parameters are `omega = 1 MeV`, `epsilon = 1 MeV`, `a = 2 fm`, `l_max = 12`, a wall at 24 fm, and
  `E <= 1 MeV`, with `a = 1.5 fm` and a wall at 18 fm as a check. This does not satisfy `omega >> epsilon`. The next steps are the
  interpolation to the momentum of the energy, the test of the cutoff `l <= min(l_max, Lambda r)`, and the doublet channel, in this order.
- Scope of Stage 13 and the triton (2026-12-23, `PLAN.md`, "Decisions before Stage 13"). Stage 13 contains only the quartet channel, with
  walls beyond 24 fm at `a = 2 fm`, and the doublet channel is paused. For further work on the triton, the cutoff `l <= Lambda r` and `D(r_n)` tuned
  without the penalty (`free_profile` in `rlm3d/pair_coupling.py`) are used. All other calculations keep the single `l_max`.
- Wall and momenta in the quartet channel (2026-12-23, `PLAN.md`, "Results of Stage 13"). The wall is at 30 fm, and the number of momenta in the
  interpolation is chosen such that the largest one is about 0.32 fm^-1 (five at 30 fm). This replaces the wall at 24 fm and four momenta. The other
  parameters of Stage 12 are kept. Stage 11 is done next.
- Real time only (2026-12-24). The project studies only evolution in real time. Evolution in imaginary time is not used for the systems with more nucleons.
- Cubic lattice (2026-12-26, `PLAN.md`, "Mean field propagation on a cubic lattice"). The mean field propagation is also studied on a cubic lattice (`rlm3d/cubic.py`) with periodic boundary conditions, the nearest neighbor stencil, and constant couplings fitted to `a_s` on the infinite lattice. The lattice is used alongside
  the basis `|r l m>` to compare their performance, and it does not replace this basis. The scalability of the engines is done first, followed by the test of the separate operators at a spacing of 3 to 4 fm (`PLAN.md`, "Engines for larger cubic lattices").
- Trotter step on the cubic lattice (2026-12-26). The kinetic term is outside and the contact interaction in the middle. The links are applied in the x, y, and z directions with even before odd links, and in the opposite order in the second half (`trotter_terms` in `rlm3d/cubic.py`).
- RESOS only (2026-12-26). Scattering observables are extracted with RESOS. Finite volume methods such as that of Luscher are not used.
- Exact state of four nucleons (2026-12-24, `PLAN.md`, "Exact reference for two deuterons"). The exact evolution of four nucleons with total orbital angular momentum zero (`rlm3d/exact4b.py`, `rlm3d/dd_estimator.py`) is used only as a reference for the
  propagation methods. It is not a method under study.

## Open decisions

Each of these is settled with Anthony at the stage named, and the outcome is recorded in this file.

- Doublet channel, paused (`PLAN.md`, "Correction of the three-body tuning"). The kinetic energy of the center of mass of the triton is
  0.6 of the exact value at `a = 1 fm`, and the ratio of the penalty is 0.76. A second three-body term that corrects this kinetic energy
  has not been tested. The method for the doublet channel is open, and this size is too expensive for scattering in the present code.

- Deuteron-deuteron scattering (`PLAN.md`, "Four nucleons, exploratory calculations"). The product of separately evolved operators `c(t)` with a cutoff below
  four annihilation operators does not give the connected correlator. An integral equation for the
  amplitude with one pair at a point (`rlm3d/dd_integral.py`) gives it for contact interactions with `S = 2`. The propagation of the product `c c c c` with a cutoff is a sparse state vector and stores about 90 percent of the coefficients for an error of 1 percent (`rlm3d/dd_propagation.py`). Separately evolved products `c c` (`rlm3d/pair_blocks.py`) require many more coefficients than the state of four nucleons, and those that are complete for two pairs are accurate for three and four pairs only at short times, which corresponds to `epsilon >= 4 MeV` (`rlm3d/pair_powers.py`). A truncated exponent (`rlm3d/pair_exponent.py`) is unitary and accurate for short segments, and it does not reduce the size of the state. With the estimator for the neutron and the deuteron, `epsilon >= 4 MeV` does not give the scattering length, since the interpolation to the complex momentum of the energy fails and errors of the full correlator are increased by a factor of 20 or more (`PLAN.md`, "Errors of the correlators in the LSZ reduction at a large epsilon"). The exact reference for `S = 2` exists (`rlm3d/exact4b.py`), and its scattering length has a spread of about 1 fm between the fits. The form with one pion exchange, the channel, and the treatment of the inelastic channels are open.
- Replacement of removed monomials by a mean field (`PLAN.md`, "Replacement of removed monomials by a mean field"). The replacement of `Z_k = 1 - 2 n_k` by its vacuum value reduces the error of the truncation by a factor of 60 to 5000 at `l_max = 0` and of 10 to 400 at `l_max = 1`. Applied to all monomials it is the evolution of the state of `A` nucleons. Whether these rules are admitted as Majorana
  propagation, and which one, is open. The truncation record of Stage 15 is not valid for them.
- Mean field for separately evolved operators, ended by Anthony on 2026-12-26 (`PLAN.md`, "Note on the separately evolved operators"). The code, the data, and `writeup/separate_note.tex` are kept, and the following is the record of the results (`PLAN.md`, "Mean field for separately evolved operators and for three nucleons"). The goal is to compute systems for which the state of `A` nucleons cannot be stored, and the small systems are used only to test the truncation. With the field, the time with a small error increases with the rank and does not decrease from 4 to 8
  nucleons at `l_max = 0`. At `l_max = 1` the field increases it only by a factor of about 2. The product is evaluated exactly with bras and kets of about `A/2` nucleons (`rlm3d/operator_product.py`, `PLAN.md`, "Product of separately evolved operators without the state of `A` nucleons"). The treatment of the scattering of pairs is open. The common exponent `O exp(S(t))` with up to two moved nucleons (`PLAN.md`, "Scattering of pairs at `l_max = 1`") increases the time by a factor of 2 to 3 relative to the field at `l_max = 1` and does not require this state in principle. This time is about 20 times shorter than `T = 1 MeV^-1`. It is not a path propagation and is not developed further (Anthony, 2026-12-25). A larger cutoff of the weight of the separate operators `c(t)` is studied instead. The time with a small error increases by 0.01 to 0.025 MeV^-1 for each increase of the weight by 2 at `l_max = 1` and does not decrease systematically with `A` from 4 to 8 (`PLAN.md`, "Larger cutoff of the weight for separately evolved operators"). A larger weight alone does not reach `T = 1 MeV^-1`. For separated pairs (`PLAN.md`, "Separated nucleons with a cutoff of the weight and of the coefficients"), the weight 5 with the field of the densities of the separate nucleons has an error below 0.01 up to about 0.8 to 1.2 MeV^-1 for three pairs at `l_max = 0` and up to 0.2 to 0.4 MeV^-1 for two pairs at `l_max = 1`. The three pairs have equal spin. For pairs with different spin the error at `l_max = 0` is below 10 percent of the interaction between the pairs only up to 0.24 to 0.44 MeV^-1. The evolution with the weight 5 does not compute terms with the weight 7 (`rlm3d/contractions.py`, `PLAN.md`, "Faster evolution with the weight 5 and comparison at the same radius"). For pairs at the same radius at `l_max = 1`, the time with an error below 10 percent of the interaction does not decrease systematically from 4 to 8 nucleons. It is 0.17 to 0.21 MeV^-1 at 4 fm and 0.36 MeV^-1 at 6 fm with the weight 5. The integrated residual of the equation of motion estimates the error without an exact reference (`PLAN.md`, "Estimate of the error without an exact reference"). It agrees with errors between 0.001 and 0.3 within a factor of 2.5 at `l_max = 1` and of 5 at `l_max = 0`, and it is not a bound. The interaction between pairs at 6 fm or more in these results is mostly that of the penalty (`PLAN.md`, "Tuned couplings and the contribution of the penalty"). With the tuned couplings and without the penalty, the error of the Fourier transform at 0 to 20 MeV relative to the interaction between two pairs at the same radius of 6 or 10 fm is 9 to 20 percent for `epsilon = 4 MeV` and 2 to 4 percent for 10 MeV. For the neutron and the deuteron in the quartet channel (`PLAN.md`, "Neutron-deuteron scattering with separately evolved operators and sources with the deuteron"), weight 5 is exact and weight 3 does not give the scattering length. The field of the pair does not reduce the error. Sources with the wavefunction of the deuteron reduce the error of the amplitudes at real momenta by a factor of 4 at `epsilon = 4 MeV`, and they require the interpolation `on_shell_weights` with `deuteron=True`. For two deuterons with `S = 2` (`PLAN.md`, "Two deuterons with separately evolved operators of weight 5"), weight 5 is more accurate than weight 3 only up to about 0.2 MeV^-1, and the amplitudes have errors of 40 to 200 percent for `epsilon` of 1 to 4 MeV. Pair operators `c c` with up to one `c^dag` and a mean field from the other pair (`PLAN.md`, "Pair operators with a mean field from the other pair") reduce the error by a factor of 2.5 to 4 up to about 0.2 MeV^-1 at `l_max = 1` and by 1.3 to 1.8 in most cases at `l_max = 2`, where they are not more accurate than weight 5 up to 0.2 MeV^-1. The integrated error for a wall at 8 fm and `epsilon = 4 MeV` is 23 percent of the interaction at `l_max = 1` and 61 percent at `l_max = 2`.
- Cubic lattice, next step (`PLAN.md`, "Engines for larger cubic lattices"). The time with a small error of the separate operators at weight 3 is about `1/|V|` for nucleons at one site. Weight 5 increases it by a factor of 1.3 to 1.6 (`PLAN.md`, "Separate operators at weight 5 on the cubic lattice"). A larger spacing and separated nucleons increase it, and it is shorter than `T = 1 MeV^-1` in all cases. The spacing, the sources, and a larger weight are open.
- Required time of the correlators (`PLAN.md`, "Accuracy of the RESOS estimator for correlators at short times"). The quartet scattering length requires `epsilon` of 1 to 2 MeV and about 3 MeV^-1 (2 with an extension in time), which is 5 to 25 times longer than the separate operators reach. At `epsilon = 8 MeV` the amplitude at fixed momenta is accurate within 10 percent at 0.5 MeV^-1, and the interpolation to the complex momentum of the energy fails. Whether this interpolation is improved or the time is increased by other means is open.
- Next step of the project. All items of the plan of improvements and the decisions D1 to D4 are done or ended (`PLAN.md`, "Decisions of 2026-12-25" and the sections after it). The work in the basis `|r l m>` is done, and the work continues on the cubic lattice (Anthony, 2026-12-26). The pair operators with a mean field from the other pair
  extend the time with a small error by a factor of 1.2 to 1.8 on the lattice, and the error of the Fourier transform at `epsilon = 4 MeV` is 11 to 38 percent for `L = 4`. The smallest error is that of two deuterons with zero momentum and the field in both operators (`PLAN.md`, "Pair operators with a mean field on the cubic lattice"). At `epsilon` of 1 to 2 MeV the transform error is 29 percent or more over 0 to 10 MeV and 2 to 13 percent at the threshold, and operators with definite momenta are not more accurate (`PLAN.md`, "Pair operators on the cubic lattice at small `epsilon`, and with definite momenta"). The RESOS estimator for two deuterons on the lattice exists (`PLAN.md`, "RESOS estimator for two deuterons on the cubic lattice with exact correlators"). With exact correlators and `epsilon >= 1 MeV` in boxes of up to 24 fm the scattering length is 2.3 to 4.4 fm depending on the fit, and it is determined mostly by the kinematic term. Therefore, this scattering length is not accessible with the pair operators. The next step is open. A response function at short times (`epsilon` of 10 MeV or more) was proposed and not started.
