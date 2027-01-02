# Commands of the scripts

All commands are run from the root of the repository with the environment of `CLAUDE.md`. The scripts append to files in `data/` or
write new ones there. The sections named below are those of `PLAN.md`. The commands for the tests, for `scripts/ope_separable.py`, and for
`writeup/check_matrix_elements.py` are in `CLAUDE.md`.

## Two nucleons with the contact interaction (Stages 1 to 6)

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
- `python scripts/milestone.py PART` with `phase SET`, `time`, `cm`, `omega0`, or `engine` computes the
  results of the first milestone and appends to `data/stage6_*.csv`.
  `python scripts/plot_milestone.py` draws the figures and does not overwrite existing files.
- `python scripts/fit_complex_energy.py [options]` fits `p cot(delta)` of two nucleons at complex energies with `epsilon` up to 8 MeV, with errors added to the exact correlator, and appends to `data/explore_complex_energy.csv`.

## Majorana propagation (Stages 14 and 15)

- `python scripts/measure_rows.py error L_MAX N_R [options]`, `python scripts/measure_rows.py scan L_MAX N_R --rules NAME ... --deltas DELTA ...`, and
  `python scripts/measure_rows.py speed L_MAX N_R [options]` measure the Majorana propagation with the engine `rlm3d/prop_rows.py` and append to
  `data/stage14_error.csv` and `data/stage14_speed.csv` (`--help` lists the rules of the truncation). The part `ratio` prints the number of rows for an error of 0.01.
- `python scripts/measure_mean_field.py scan L_MAX N_R --rules NAME ... --deltas DELTA ... [--processes N]` measures the replacement of removed Majorana monomials by shorter ones with a mean field (`rlm3d/prop_mean_field.py`) and appends to
  `data/explore_mean_field.csv` (`--help` lists the options, and the rules are in `RULES`). The part `ratio` prints the number of rows for an error of 0.01.
- `python scripts/measure_mean_field_triton.py N_R [options]` applies these rules to the operator `c c c` of the triton and appends to `data/explore_mean_field_triton.csv`.
- `python scripts/plot_majorana.py` draws the figures of `writeup/majorana_note.tex` from the data of Stages 14 and 15 and `data/explore_mean_field.csv` and does not overwrite existing files.
- `python scripts/measure_lost.py run [--seconds S] [--processes N]` repeats the runs of Stage 14 at `l_max = 0` with the record of the removed vacuum amplitudes and appends to `data/stage15_lost.csv` (about 25 minutes with 3 processes). The part `check` does this for 1S0 and for `l_max = 1` and appends to `data/stage15_lost_check.csv` (about 7 minutes). The part `summary [--check]` prints the comparison with the error.

## One pion exchange (Stages 7 to 9)

- `python scripts/scan_ope.py CHANNEL SET [--tuning forward|tau]` computes the scans with one pion
  exchange and appends to `data/stage7_ope_<channel>.csv`. `python scripts/plot_ope.py` draws the figure.
- `python scripts/measure_ope.py error A_FM N_R L_MAX [options]` and
  `python scripts/measure_ope.py cost A N_R L_MAX` measure the fast engine with one pion exchange and
  append to `data/stage8_ope_*.csv`.
- `python scripts/ope_results.py CHANNEL [options]` computes the phase shifts with one pion exchange with and
  without the excited states of the center of mass and appends to `data/stage9_ope_<channel>.csv`.
  `python scripts/plot_ope_results.py` draws the figures and does not overwrite existing files.

## Triton (Stages 10 and 11)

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
- `python scripts/scan_three_body_cutoff.py A_FM L_MAX [--wall W]` computes the three-body coupling at the first radius
  and appends to `data/stage11_cutoff.csv`.

## Neutron-deuteron scattering (Stages 12, 13, and 15)

- `python scripts/scan_nd.py COUPLING A_FM L_MAX WALL [options]` computes the neutron-deuteron amplitude of the quartet
  channel (`pair` or `radial` coupling) and appends to `data/stage12_nd.csv`.
- `python scripts/nd_phase.py A_FM L_MAX WALL [options]` computes `k cot(delta)` of the quartet channel at `omega = 1 MeV`
  and saves the amplitudes in `data/stage12_matrix_*.npz`. An existing file is read.
- `python scripts/check_nd_sources.py A_FM L_MAX WALL [options]` compares the neutron-deuteron amplitude of different
  operators, computes the overlap with the deuteron on the lattice, and appends to `data/stage12_sources.csv`.
- `python scripts/nd_results.py` computes the scattering length and `k cot(delta)` from the files `data/stage12_matrix_*.npz` and
  appends to `data/stage13_nd_results.csv`. `python scripts/plot_nd.py` draws the figures of Stage 13 and does not overwrite existing files.
- `python scripts/measure_nd.py A_FM N_R L_MAX [options]` measures the fast engine for the quartet channel and appends to
  `data/stage13_nd_engine.csv`.
- `python scripts/extend_correlators.py PART T_MAX ...` with `nn` or `nd` extends exact correlators from `T_MAX` and appends the scattering observables to `data/stage15_extend_nn.csv` or `data/stage15_extend_nd.csv`. The part `compute` writes the two-nucleon spectra, and `summary` prints the tables.
- `python scripts/fit_nd_complex_energy.py [options]` does the same for the neutron-deuteron amplitude of the quartet channel in the continuum with three forms of the fit and appends to `data/explore_nd_complex_energy.csv`.
- `python scripts/nd_correlator_errors.py PART A_FM L_MAX WALL [options]` with `compute` saves the neutron-deuteron correlators of the quartet channel as Lanczos coefficients in `data/explore_nd_lanczos_*.npz` (5 to 10 minutes), and with `analyze` adds errors to them,
  applies the LSZ reduction at `epsilon` up to 8 MeV, and appends to `data/explore_nd_correlator_errors.csv`.
- `python scripts/scan_nd_size.py A_FM L_MAX WALL [options]` computes the neutron-deuteron scattering length of the quartet channel at small sizes and appends to `data/explore_nd_size.csv`.

## Two deuterons and products of pairs (exploratory)

- `python scripts/measure_factorized.py A_FM N_R L_MAX [options]` compares the correlator of two deuterons with `S = 2` from separately evolved operators `c(t)` with the exact
  evolution and appends to `data/explore_dd_factorized.csv`. The part `counts` writes the numbers of coefficients.
- `python scripts/measure_dd_integral.py A_FM N_R L_MAX [options]` solves the integral equation in time for two deuterons with `S = 2` and appends to `data/explore_dd_integral.csv`.
- `python scripts/dd_trap.py A_FM N_R L_MAX --trap W` computes their scattering length from the energy in a harmonic trap and appends to `data/explore_dd_trap.csv`.
- `python scripts/measure_dd.py A_FM N_R L_MAX [options]` propagates the product of four operators `c` for two deuterons with `S = 2` with the cutoff `delta` and appends to `data/explore_dd_propagation.csv`.
- `python scripts/measure_pair_blocks.py A_FM N_R L_MAX [options]` multiplies separately evolved products `c c` for two deuterons after the removal of small coefficients and appends to `data/explore_pair_blocks.csv`.
  `python scripts/measure_three_pairs.py A_FM N_R L_MAX PAIRS [options]` does the same with a cutoff of the rank for two or three pairs and appends to `data/explore_three_pairs.csv`.
- `python scripts/measure_pair_powers.py A_FM N_R L_MAX [options]` multiplies the pairs with a cutoff of the rank for up to four pairs and several values of `epsilon`, appends to `data/explore_pair_powers.csv`, and saves the correlators in `data/explore_pair_powers_*.npz`.
- `python scripts/measure_pair_exponent.py A_FM N_R L_MAX [options]` evolves up to four pairs with a truncated exponent, compares it with the Trotter step for different numbers and lengths of the segments, and appends to `data/explore_pair_exponent.csv`.
- `python scripts/count_four_nucleons.py [--a A_FM] [--l-max L ...] [--wall W ...] [--cutoff LAMBDA]` counts the amplitudes of two deuterons with `S = 2` and total orbital angular momentum zero and appends to `data/explore_dd_count.csv`.
- `python scripts/count_pair_blocks.py [--l-max L ...] [--n-r N ...]` counts the coefficients of the separately evolved products `c c` coupled to a total angular momentum and appends to `data/explore_pair_blocks_coupled.csv`.
- `python scripts/dd_reference.py compute A_FM L_MAX WALL [options]` computes the correlators of two deuterons with `S = 2` from the exact state of four nucleons and saves the Lanczos coefficients in `data/explore_dd_reference_*.npz` (4 to 30 minutes),
  and `python scripts/dd_reference.py analyze A_FM L_MAX WALL` computes the scattering length from this file and appends to `data/explore_dd_reference.csv`. With `--operators deuteron` the pairs contain the wavefunction of the deuteron, and the files are `data/explore_dd_deuteron*`. `--lattice-mass` uses the kinetic mass of the lattice in the analysis, and the part `energies` prints the norms and the lowest energies of the sources.

## Separately evolved operators (exploratory, ended on 2026-12-26)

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
- `python scripts/plot_separate.py` draws the figures of `writeup/separate_note.tex` from the data of the separately evolved operators and does not overwrite existing files.

## Cubic lattice (exploratory, 2026-12-26)

- `python scripts/measure_cubic.py PART L ... [options]` applies the mean field propagation on the periodic cubic lattice with `L^3` sites (`rlm3d/cubic.py`) and appends to `data/explore_cubic_*.csv`. `--help` lists the options. The parts are the following.
  - `rows L SOURCE` replaces removed Majorana monomials.
  - `separate L A` evolves the operators `c(t)` separately with the state of `A` nucleons.
  - `operators L A` does this up to weight 3 without this state (`rlm3d/separate_cubic.py`).
  - `sparse L A` does this for weight 5 with a cutoff `delta` of the coefficients (`rlm3d/separate_sparse.py`). The form of the group of links is given with `--links` (`block` is the default), and the rows are appended to `data/explore_cubic_sparse_links.csv`. The earlier results with `hash` are in `data/explore_cubic_sparse.csv`.
  - `propagate L` evolves the pair with total momentum zero (`rlm3d/prop_cubic.py`) and computes the phase shift.
  - `phase L` computes the exact phase shifts of the pair.
- `python scripts/scan_time_window.py PART` with `nn A_FM L` or `nd [--a A] [--wall W] [--eps E ...]` applies the RESOS estimator to exact correlators that are known up to a time `T` with `epsilon` changed with `T`, and appends to `data/explore_time_window_nn.csv` or `data/explore_time_window_nd.csv` (1 to 6 minutes). The part `summary` prints both files.
- `python scripts/measure_pair_cubic.py run A_FM L [--distance D | --momentum0] [options]` compares the correlator of two deuterons with `S = 2` from two pair operators with a mean field (`rlm3d/pair_cubic.py`) with the exact one and appends to `data/explore_pair_cubic.csv` (seconds for `L = 3`, and 5 to 25 minutes for each form for `L = 4`).
  The forms are given with `--runs RANK:FIELD ...`, and those with the ending `:p` use definite momenta. The errors for `epsilon` of 1 to 10 MeV are in `data/explore_pair_cubic_eps.csv`, and the correlators in `data/explore_pair_cubic_corr_*.npz`. The part `summary` prints the file.
- `python scripts/measure_dd_cubic.py compute A_FM L [--binding B]` saves the exact correlator of two deuterons with zero momentum as Lanczos coefficients in `data/explore_dd_cubic_*.npz` (seconds for `L <= 5`, 2 minutes for `L = 6`). The part `analyze` applies the RESOS estimator (`rlm3d/dd_cubic.py`) and appends to `data/explore_dd_cubic.csv`.

## Density response on the cubic lattice (exploratory, 2026-12-26 and 2026-12-27)

- `python scripts/measure_response.py PART A_FM L --q QX QY QZ [options]` computes the density response of a model of helium-4 from the evolution of the probe (`rlm3d/probe_cubic.py`) and compares it with the exact response. The forms are given with `--forms RANK:FIELD ...`. The parts are the following.
  - `run` uses the exact state and appends to `data/explore_response.csv` (less than a minute for rank 1, and 3 minutes without and 5 minutes with the field for rank 2 at `L = 4`).
  - `approximate` uses an approximate state of the nucleus and a rule for the last time and appends to `data/explore_response_approximate.csv`.
  - `sampled` with `[--samples N ...] [--batches B]` uses densities from sampled positions (`rlm3d/sampled_cubic.py`) and appends to `data/explore_response_sampled.csv` (about 25 minutes at `L = 4`).
  - `exact` prints the exact strengths, and `summary` prints the file of `run`.
  - the engine numba is the default for 27 or more sites, and `--picture direct` and `--dtype complex64` select faster forms of the evolution for rank 2 (1.5 to 3 minutes with the field at `L = 4`). For options that are not the defaults (also `--engine numpy`) the names of the data files contain these options, and the rows are appended to `data/explore_response_options.csv` or, for the other parts, to the file with the additional name `_options`.
- `python scripts/plot_response.py` draws the figure of the response and does not overwrite an existing file.
- `python scripts/check_binding.py` computes upper bounds of the energies of 4, 8, and 16 nucleons for the interaction of the model of helium-4 and appends to `data/explore_binding.csv`.
- `python scripts/measure_nucleon_number.py run NX NY NZ A [--g G_0 G_1] [--states STATE ...] [--forms FORM ...]` compares the density response of 4 to 16 nucleons from the evolution of the probe with the exact one in small open boxes (`rlm3d/exact_box.py`) and appends to `data/explore_nucleon_number.csv` (seconds for 4 nucleons, and 5 to 10 minutes and 5 GB of memory for 16).
  The form `2:pairs` contains the correlations of two nucleons. The part `summary` prints the file.

## Speed of the engines on the cubic lattice (2026-12-27)

- `python scripts/benchmark_probe.py [--L L ...] [--forms ENGINE:PICTURE:SCHEME:DTYPE ...] [--pairs]` measures the time of a step and the memory of the evolution of the probe for random input and appends to `data/explore_speed_probe.csv` (less than 2 minutes for `L` = 3 and 4, and about 5 minutes and 10 GB for `complex64` at `L = 5`). Set `NUMBA_NUM_THREADS` and `OMP_NUM_THREADS`. The memory is read from `/proc`, so that this part runs only on Linux.
  With `--rank3 [--boxes NXxNYxNZ ...] [--densities KIND ...]` the rank 3 is measured for both engines without the memory, and the rows are appended to `data/explore_speed_rank3.csv` (about a minute for 8 and 12 sites, and 2 minutes for `4x2x2` with `field`).
- `python scripts/benchmark_sparse.py [--L L ...] [--A A] [--links FORM ...] [--threads N ...]` measures the time of a step of the separate operators with weight 5 by kernel and appends to `data/explore_speed_sparse.csv` (about a minute). With `--rank2` the weight 3 is compared with the dense arrays, and the rows are appended to `data/explore_speed_sparse_rank2.csv` (1 to 2 minutes for `L <= 6`).

## Tests of the truncation methods (TRUNCATION_PLAN.md, 2026-12-27)

- `python scripts/measure_truncation.py run NX NY NZ A [--g G_0 G_1] [--states STATE ...] [--techniques NAME ...] [--cache DIR]` runs the techniques of `rlm3d/probe_truncation.py` for the cases of `measure_nucleon_number.py` and appends to
  `data/explore_truncation.csv`. A technique is a form (`1:field`, `2:field`, `2:pairs`) followed by options that are joined by `+`. The options are `divided` (A1), `sign`, `inverse`, and `normalized` (A2), `consistent` (A3), `class` (A4), `crossed` (A5), `damped` (A6), and `stationary` (A7).
  The corrected correlator (A8) is written with every run as `NAME+corrected`. The ground states are stored in the folder of `--cache`. The runs take seconds to minutes for 8 sites, and 10 to 20 minutes for `divided` with 16 nucleons or 12 sites.
  - `diagnose NX NY NZ A` appends the growth rates of the truncated generator, the weight of the modes that increase, and the violation of the relation for the number of nucleons to `data/explore_truncation_generator.csv` (A0, 5 minutes for each form at 8 sites).
  - `helium A_FM L --q QX QY QZ [--techniques NAME ...]` runs the forms for the model of helium-4 in the periodic box with the product of pair functions and appends to `data/explore_truncation_helium.csv` (20 to 40 minutes for each form of rank 2 at `L = 4` with numpy, and less with the kernels, which are the default at this size). `--engine`, `--picture`, and `--dtype` are those of `measure_response.py`, also for `helium-divided`, and for options that are not the defaults the names of the files contain `_options` or the options.
  - `helium-divided A_FM L --q QX QY QZ` is the divided evolution for the same model, with the overlaps from the sum over all positions and from sampled positions (`data/explore_truncation_helium_sampled.csv`).
  - `convergence NX NY NZ A` compares the change of the response between consecutive ranks with the true error and appends to `data/explore_truncation_convergence.csv`.
  - The case `4 2 2 8` (8 nucleons on 16 sites) uses vectors that are stored by their symmetric part. It requires 10 GB, one hour for the ground state and the response (stored in the folder of `--cache`), 20 minutes of setup for each run, and three hours for `2:pairs+divided` with `--t-max 0.6`.
  - The forms `3:none`, `3:field`, `3:pairs`, and `3:triples` are the full rank 3 of `rlm3d/probe_rank3.py` (Anthony, 2026-12-28), without a field, with `rho`, with `rho` and `lambda`, and with the cumulant of three nucleons in addition. The only option is the corrected correlator.
    The arrays of the expectation values are stored in the folder of `--cache`. With the kernels (the default for 8 or more sites) one step of `3:field` takes 0.1, 0.8, and 5 s on 8, 12, and 16 sites, and one step of `3:pairs` takes 2 and 10 s on 8 and 12 sites (4 threads). The expectation values of three nucleons (`expectation_three` in `rlm3d/exact_box.py`) take 0.4 s for 8 nucleons on 8 sites and 16 s on 12 sites. `diagnose` with `--forms 3:field` gives the growth rate from the norm of a random operator.
  - `baselines` compares the rows of the baselines with `data/explore_nucleon_number.csv`, `criteria [--eps EPS]` prints the table of the errors and the criteria of the plan, and `summary` prints the file.
- `python scripts/measure_closure.py NX NY NZ A [--ranks RANK ...] [--states STATE ...]` computes the response from the diagonalization of `H` in the space of the operators of rank 1 or 2 on the state (the best closure, Part B) and appends to `data/explore_truncation.csv` with the technique `closure:RANK`.
- `python scripts/measure_separate_scaling.py` measures the dependence of the error of the separate operators on the interaction and the hopping (C0) and appends to `data/explore_separate_scaling.csv` (5 minutes).
- `python scripts/measure_cubic.py sparse L A --field transition` (or `source`) uses the transition density or the fixed density of the modes of the source in the replacement for the separate operators (C1).
- `python scripts/plot_truncation.py` draws the figures of `writeup/truncation_note.tex` and does not overwrite an existing file.

## Inelastic scattering of two deuterons (DD_SCATTERING_PLAN.md, 2026-12-29)

- `python scripts/measure_dd_inelastic.py PART A_FM L [S] [options]` computes the inelastic amplitudes of two deuterons with `S = 2` or 0 (`--help` lists the options and the files). The parts are run in the following order.
  - `exact A_FM L S [--shells N] [--t-max T] [--single]` saves the recursions of all channels. It takes less than 2 minutes for `L <= 4`, several minutes for `L = 5`, and up to an hour for `L = 6` with 4 cores. `--single` is used for `L = 6`, and for `S = 0` also for `L = 5`.
  - `tune A_FM L` appends the couplings, the energies of the clusters, and the kinetic mass of the triton to the table of the couplings.
  - `window A_FM L S` applies RESOS and the packets to the exact correlators (seconds).
  - `truncate A_FM L S --source SOURCE [--truncations NAME ...] [--dt DT] [--t-max T] [--delta DELTA] [--seconds S] [--memory GB] [--every N]` saves the correlators of the truncations and appends their errors. The steps are `dt` = 0.01, 0.005, and 0.0025 MeV^-1 for `a` = 4, 3, and 2 fm. The name `circuit` is the exact
    evolution with the same Trotter circuit (`L <= 3`). A run that exceeds `--seconds` or `--memory` (default 5 GB, only on Linux) is saved up to its last complete step.
  - `amplitudes A_FM L S` applies both estimators to all of these files, and `summary` determines the smallest `epsilon` and the largest time with an error below 20 percent. `comparison` saves the errors of the correlators and of the inelastic probability in one table, and `conclusion` saves for each `epsilon` the largest time up to which the error is below 20 percent for all energies. They are run in this order after all other parts.
- `python scripts/measure_dd_large.py PART A_FM L [E] [options]` computes exact correlators of two deuterons with `S = 2` in boxes with up to `L = 12` with the symmetry of the cube (`rlm3d/dd_wedge.py`). The part `shells` gives the RESOS amplitude of each shell and `S` at the real energy, and the part `separated` gives `S` from packets that are separated at `t = 0`. The part `momentum` interpolates the amplitudes of the stored shells to the complex momentum and is run after all shells of a box are finished. With `--elastic` the part `shells` computes only the overlaps with the first 12 shells of two deuterons. The part `packet` uses the older selection of the packets, which is not reliable. One run requires up to 12 minutes and 4 GB for `L = 12`.
- `python scripts/measure_dd_singlet.py PART A_FM L [E] [options]` computes the S matrix of `dd` and `tp` for `S = 0` from exact correlators in larger boxes (`rlm3d/dd_wedge_singlet.py`). The part `shells` uses RESOS with the matrix of both channels, and the part `packet` uses one packet in each channel.
- `python scripts/measure_dd_pair_large.py A_FM L --dt DT --t-max T [options]` compares the pair operators with the rank 2 (`rlm3d/pair_large.py`) with the exact evolution for the breakup in boxes with up to `L = 8` (`data/explore_dd_pair_large.csv`).
- `python scripts/plot_dd_large.py` draws the figures of the larger boxes from the results of `measure_dd_large.py` and does not overwrite an existing file.
- `python scripts/plot_dd_inelastic.py [A_FM] [L]` draws the figures of `writeup/dd_inelastic_note.tex` and does not overwrite an existing file.
- `PYTHONPATH=. python reports/dd_inelastic/triton_check.py`, `packet_check.py`, and `free_packet_check.py` in the same folder repeat the checks of the formulas of the plan (less than two minutes in total). Their output is in the files `.txt`.

## Closures with the metric of the nucleus (CLOSURE_PLAN.md, 2026-12-29)

- `python scripts/measure_projection.py run NX NY NZ A [--sets P1 P2n P2 P3] [--states exact correlated] [--cache DIR]` runs the evolution of the probe that is projected with the metric of the nucleus (`rlm3d/probe_projection.py`) with both generators and appends to `data/explore_closure.csv`.
  The runs take seconds for 4 and 8 nucleons on 8 sites, 10 minutes for each state of 16 nucleons, and 50 minutes and 4 GB for `P2` with 8 nucleons on 12 sites. The ground states are stored in the folder of `--cache`.
  - `limit NX NY NZ A --states correlated` gives the error of a complete set of operators, which is that of the state.
  - `noise NX NY NZ A [--samples N ...] [--seeds N]` uses matrices from sampled positions and appends to `data/explore_closure_noise.csv` (30 minutes and 8 GB for 16 nucleons).
  - `helium A_FM L --q QX QY QZ [--generators hamiltonian] [--limit]` is the model of helium-4 in the periodic box and appends to `data/explore_closure_helium.csv` (one minute for `P1` and `P2n`, and 8 minutes and 6 GB for each state with `P2`).
  - `spectators NX NY NZ A [--orders 1 2]` keeps the positions of the other nucleons fixed (Part 2, less than a minute for 4 and 8 nucleons and 2 minutes for 12 nucleons on 8 sites), `metric NX NY NZ A` uses the part of the generator of the rank 2 that is Hermitian in the exact metric
    (Part 3, 4 and 8 nucleons on 8 sites), and `rank3 NX NY NZ A [--forms 3:field 3:pairs]` is the rank 3 without its own interaction (Part 4).
  - `criteria [--eps EPS]` prints the table of the criteria, and `summary` prints the files.
- `python scripts/plot_closure.py` draws the figures of `writeup/closure_note.tex` and does not overwrite an existing file.

## Sampler for 4 to 16 nucleons (2026-12-30)

- `python scripts/measure_sampler.py box NX NY NZ A [--set SET] [--samples N ...] [--seeds N] [--cache DIR] [--no-clean]` computes the response with the projection and occupation states from the sampler of `rlm3d/nucleus_sampler.py`, compares it with the exact response, and appends to `data/explore_sampler.csv`.
  A seed takes about 10 s for the state and 1e5 samples. The sum over all occupation states with the same state (omitted with `--no-clean`) and the exact response take several minutes for 12 and 16 nucleons.
  - `helium A_FM L --q QX QY QZ` is the same for the model of helium-4 in the periodic box (a minute for each momentum).
  - `nucleus A_FM L 16 --q QX QY QZ [--field FACTOR]` is the closed shell of 16 nucleons in the periodic box, which has no exact response, and appends to `data/explore_sampler_nucleus.csv` (2 minutes for `P2n` and 1e5 samples at `L = 4`).
  - `summary` prints the files.

## Growth of the evolved probe in the space of operators (2026-12-30)

- `python scripts/measure_operator_growth.py growth NX NY NZ C [--scale S ...] [--f F ...] [--times T ...] [--no-components] [--single]` computes the number of strings and the operator entanglement and appends to `data/explore_operator_growth.csv` (seconds for up to 7e5 strings, a minute for each time for 2.4e7 strings). `--single` is required for 8 sites and `C = 2`.
  - `truncate NX NY NZ C A` gives the error of the response for the largest strings, the lowest ranks, and the largest terms at a cut and appends to `data/explore_operator_truncation.csv` (5 minutes for 2.4e7 strings). `summary` prints this file.
- `python scripts/measure_operator_split.py run NX NY NZ C A [--frames FRAME ...] [--forms FORM ...]` gives the same errors for the divided time and for one-body frames and appends to `data/explore_operator_split.csv` (10 minutes for each frame and form for 2.4e7 strings). `state NX NY NZ C A` uses a state that is not an eigenstate, and `summary` prints the file.
- `python scripts/measure_operator_frames.py NX NY NZ C A` compares a rotation and the phases of the interaction (`data/explore_operator_frames.csv`, a minute for up to 1.6e5 strings).
- `python scripts/measure_operator_layers.py NX NY NZ C A [--layers L ...] [--times T ...]` optimizes several layers (`data/explore_operator_layers.csv`, 5 minutes for up to 1.6e5 strings).
- `python scripts/measure_operator_evolution.py run NX NY NZ C A [--sizes N ...] [--forms KIND:LAYERS ...]` evolves a limited number of strings with fixed or optimized layers and appends to `data/explore_operator_evolution.csv` (up to a minute for each form for 1.6e5 strings, and much longer for optimized layers with 8.5e5 strings). `summary` prints the file.
- `python scripts/measure_hybrid.py run NX NY NZ C A [--sizes N ...] [--circuits S ...] [--step S]` computes the response from sparse strings and a circuit, and from the circuit alone for `--sizes 0`, and appends to `data/explore_hybrid.csv` (about a minute for up to 4900 states, and 13 minutes for 10,000 strings and 614,656 states). `summary` prints the file.
- `python scripts/measure_dressed_strings.py run NX NY NZ C A [--sizes N ...] [--dressing S ...]` evolves dressed strings classically and appends to `data/explore_dressed_strings.csv` (one to four minutes for each box). `summary` prints the file.
