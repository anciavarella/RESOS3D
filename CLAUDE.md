# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

The code is the package `rlm3d/`, with tests in `tests/`, scripts in `scripts/`, and results in `data/` and `figures/`. The
work was planned in the stages of `PLAN.md`, and Stages 0 to 15 are completed. The exploratory studies after them are recorded
in the later sections of `PLAN.md`. The results are summarized in the following notes in `writeup/`.

| note | content |
|---|---|
| `hamiltonian_basis_note.tex` | formulas of the Hamiltonian, the basis, the estimator, and the Majorana propagation |
| `milestone_note.tex` | two nucleons with the contact interaction (Stage 6) |
| `ope_estimator_note.tex`, `ope_results_note.tex` | one pion exchange (Stages 7 and 9) |
| `nd_estimator_note.tex`, `nd_results_note.tex` | neutron-deuteron scattering in the quartet channel (Stages 12 and 13) |
| `majorana_note.tex` | Majorana propagation (Stages 3, 11, 14, and 15) |
| `separate_note.tex` | separately evolved operators, ended on 2026-12-26 |

The propagation on a cubic lattice is in progress in a cloud session on the branch `claude/amazing-euler-xnj6km`, which is not
merged. Its code, results, and decisions are not described on `main`.

Read the status and the relevant sections of `PLAN.md` before any work, and follow its rules for cloud sessions. Each open decision
below is settled with Anthony, and a session does not choose for him.

## Commands

All commands are run from the root of the repository. The commands of the scripts are listed in `scripts/README.md`, and new
commands are added there.

- `python -m pytest` runs all tests (more than ten minutes). `python -m pytest tests/test_majorana.py` runs one file. The files are
  independent, so that groups of them can be run at the same time with `NUMBA_NUM_THREADS` and `OMP_NUM_THREADS` set such
  that the number of cores is not exceeded. On Anthony's computer `PYTHONNOUSERSITE=1` has to be set, since a plugin in the packages of
  the user otherwise stops `pytest` at the start.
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
   at what cost Majorana propagation computes these correlators is also a goal of the project. It was
   studied with the engines `rlm3d/prop_dict.py` and `rlm3d/prop_rows.py`, and the results are in
   `writeup/majorana_note.tex`.

The first milestone was the NN two-body problem with the leading order contact interaction, compared with
an exact two-body calculation. It was followed by one pion exchange and by systems with three and four nucleons.

## Hard rules

1. **All comments, docstrings, notes, and READMEs are written with the `mimic` skill.** Load the
   skill before writing or editing them.
2. **Exact validation is required.** Every propagation routine is checked against an exact result
   (sparse-matrix evolution in the same truncated basis, or a few-body solution) at a small basis
   size before it is used at larger sizes. The truncation error of the propagation is reported
   together with every result.
3. **Do not delete data or figures.** Look at a file before overwriting it. The folder is a git
   repository with the remote `https://github.com/anciavarella/RESOS3D.git`. Commit or push only
   when Anthony asks. The one standing exception is a cloud session, which may commit to and push its
   own branch. It does not open a pull request, does not merge, and does not push to `main`. Anthony
   reviews and merges the branch.
4. **Every git branch that a session creates has a name that describes the work done in it** (for
   example `separated-nucleon-test`). Generated names without a relation to the work are not used
   (Anthony, 2026-12-25). The form `stage-N-<name>` is used only if the work is a numbered stage of `PLAN.md`
   (Anthony, 2026-12-26).

## Environment

Python is the conda environment `stateprep` at `C:\Users\Work\anaconda3\envs\stateprep`
(Python 3.11, numpy, scipy, numba, matplotlib, pytest, jupyter, quimb, qiskit). It is not on the Git Bash `PATH`.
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
  the StatePrep2D project that apply to the Majorana propagation, the Majorana identities that replace the
  Pauli algebra, and the parts of that engine that do not apply. Read it before one of the engines is
  changed.

## Settled decisions

- Center of mass and infrared regulator. The radial lattice is infinite and has no outer wall in principle. The
  infrared regulator comes from the finite evolution time and from the truncation of the
  propagation. The exact references use a finite lattice with a wall, and the dependence on its position is
  studied. The hierarchy `a << b << R` is used, where `a` is the radial spacing,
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
- Interpolating operators and estimator for the contact interaction. The interpolating operator is the local
  pair operator of the contact interaction with the center of mass in the trap ground state,
  `O^dag_{ST} = int d^3R phi_0s(R) C_ch(R) P^dag_{ST}(R)`, where `phi_0s` is the oscillator ground state
  for mass `M = 2m` and `P_{ST}` is the pair `psi psi` at one point projected onto spin `S` and
  isospin `T`. One component is computed per channel, `T_z = 0` (np) for 1S0 and `S_z = +1` for
  3S1. The other components are used only to check the symmetry of the truncated propagation. With
  `G(E)` the Fourier transform of the correlator, the amplitude is `T(E) = <0s|C_ch|0s> + G(E)`, and the phase
  shift is obtained from `p cot(delta) = Re[-(4 pi/m) T^-1(E) + i sqrt(m (E + i epsilon))]`
  (`p_cot_delta_complex` in `rlm3d/estimator.py`, 2026-12-22). The imaginary part of the bracket measures the violation of
  unitarity. The form `-(4 pi/m) Re T^-1` contains a shift from the complex momentum at `E + i epsilon` and is kept
  only for comparison. The off-diagonal correlators between the `0s` source and a `1s`
  center-of-mass source measure the mixing of the center-of-mass and relative motion.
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
- One pion exchange. The local potential
  `V_pi(r) = (g_A^2 m_pi^2/(48 pi f_pi^2)) tau_1.tau_2 [sigma_1.sigma_2 Y(r) + S_12(r_hat) T(r)]`,
  with `Y = e^{-x}/r`, `T = (1 + 3/x + 3/x^2) e^{-x}/r`, and `x = m_pi r`, is used. Both `Y` and `T`
  are multiplied by the local regulator `f(r) = 1 - exp(-(r/R_0)^4)` with `R_0 = 1.2 fm`. The delta function term in
  `sigma_1.sigma_2` is dropped and absorbed into `C_S`, since
  `tau_1.tau_2 sigma_1.sigma_2 = -3` in both the 1S0 and 3S1 channels. The
  constants are `g_A = 1.27`, `f_pi = 92.2 MeV`, and the isospin averaged `m_pi = 138 MeV`, without
  charge dependence. In the `|r l m>` basis the potential is diagonal in both radii and is expanded
  in multipoles of `r_hat_1 . r_hat_2` up to `k = 2 l_max`.
- Tuning with one pion exchange (2026-12-22, `PLAN.md`, Stages 7 to 9). One pion exchange is iterated to
  all orders in the Hamiltonian, and the couplings `C_ch(r_n)` are tuned again at `E = -5 MeV`. The
  target amplitude at the tuning energy and the target phase shifts are taken from the solution of the
  Schrodinger equation in the continuum with the same regulated potential and a short-range term
  fitted to `a_s`. The energy of the deuteron is a prediction.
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
- Propagation and references. In Heisenberg propagation `O(t)` is a sum of Majorana monomials or of products of
  `{1, c, c^dag, c^dag c}`. In the single-mode basis `{c, c^dag, n, 1-n}`, every product that contains `c^dag` or `n` on some mode gives zero in
  `<0| O(t) O^dag |0>` at all later times and can be dropped exactly after each Trotter step. The
  propagation with this pruning is the Schrodinger evolution of the bra `<0| O` in the Fock basis.
  For `A = 2` it is the exact two-body evolution, with about `N_modes^2/2` amplitudes, and it is
  the exact reference. It is run with the same Trotter circuit, which isolates the truncation error,
  and in continuous time, which isolates the Trotter error. For `A > 2`, the evolution of `<0| O` in the
  Fock space is the method against which the cost of the operator propagation is compared.
- Fast engine (2026-12-22). The fast engine `rlm3d/prop_numba.py` is written for the basis
  `{1, c, c^dag, c^dag c}` with at most `A` modes, which is the evolution of `<0| O` in the space of `A`
  nucleons (`PLAN.md`, "Results of Stage 4"). The fast engine for Majorana monomials is `rlm3d/prop_rows.py`
  (Stage 14).
- Trotter scheme. A symmetric second-order Trotter formula is used with the split `H = H_1 + H_2`.
  `H_1` contains the one-body terms (radial hopping, centrifugal term, and one-body trap) and `H_2`
  contains the two-body terms (contact, two-body penalty, and later one pion exchange). The
  quadratic monomials from the normal ordering of the two-body terms remain in the factors of `H_2`,
  so that every factor gives zero on the vacuum. Contact terms at
  different radii commute. The constants from writing `1 - 2n` in Majorana form are tracked so that
  the vacuum energy is zero. The quadratic part is Trotterized. Its exact application as an
  orthogonal rotation of the Majoranas is not pursued, since the Trotter error is dominated by the commutator of
  `H_1` and `H_2` (`PLAN.md`, "Analysis of the propagation results and plan of improvements").
- Factors of the Trotter step (2026-12-22). The grouped form is used. The Hermitian fermion terms
  that commute and share monomials form one factor, and equal monomials of a factor are merged into
  one rotation. The groups are the terms on the same four modes, the terms
  `n_b (c^dag_a c_c + h.c.)` with equal `a, c`, and all terms `n_a n_b`. Each factor conserves the
  particle number and gives zero on the vacuum, and the number of rotations is equal to the number
  of merged monomials (counts in `PLAN.md`). The rotations of different groups are not interleaved,
  since a single quartic monomial does not conserve the particle number. The form with one factor
  per fermion term is kept in `rlm3d/trotter.py` as a check.
- Truncation rule. Monomials are dropped if the magnitude of their coefficient is below `delta`. The discarded
  Hilbert-Schmidt weight is reported with every result. It does not bound the error of the vacuum correlator, so the comparison with the exact
  reference is the error measure. The branch coefficient is `sin 2 theta ~ dt/(m a^2)`, so `delta`
  and `dt` are scanned together.
- Vacuum-aware pruning (2026-12-25, `PLAN.md`, "Results of Stage 15", decision D1). Truncation rules of the Majorana propagation may use the vacuum. The cap `u <= A` at the end of a Trotter step is part
  of the method, where `u` is the number of modes that carry one of their two Majorana operators and `A` is the number of nucleons (`u_step` in `rlm3d/prop_rows.py`). It is applied by default, and `u_step=None` (`--u-step none` in `scripts/measure_rows.py`) switches it off. It is exact for the vacuum correlators, since every factor
  conserves the number of nucleons. A cap on `u` within a step (`u_max`) is not exact, and its error is reported like that of the other truncations. The dictionary engine `rlm3d/prop_dict.py` contains no pruning that uses the vacuum and remains the reference.
- Position and parameters of the truncation in the Majorana propagation (2026-12-25, `PLAN.md`, "Results of Stage 14"). The cutoff `delta` is applied after every rotation. The length cap `k_max` is not used. No value of `delta` that was tested gives an accurate correlator at the settled size beyond a few steps, and none is fixed for this size.
- Truncation record of the Majorana propagation (2026-12-25, `PLAN.md`, "Results of Stage 15"). The record of the removed vacuum amplitudes (`direct` in `scripts/measure_lost.py`, argument `lost` of `rlm3d/prop_rows.py`) is reported with every run that has no exact reference. It estimates the size of the error within a factor of 3 in about
  90 percent of the cases and is not a bound. It is not used with a cap `u <= A` within a step. The comparison with the exact reference remains the error measure where the reference exists.
- Products of separately evolved operators `c c` (2026-12-25, decision D3). The work has ended after the count of the coupled coefficients (`PLAN.md`, "Results of items 2 and 6 of the plan of improvements"). The code and the data are kept. The later work with a mean field has also ended (last items of "Open decisions").
- Operators that contain the wavefunction of the deuteron (2026-12-25, decision D4). They are implemented in the exact reference and do not decrease the spread of the scattering length of two deuterons (`PLAN.md`, "Operators with the wavefunction of the deuteron in the reference for two deuterons"). The work on this scattering length in the exact reference has ended, and the exact correlators are kept as the reference for the propagation.
- Language (2026-12-22). The code is custom Python, with Numba kernels for the fast engine. No
  existing propagation package is used.
- File layout and data file naming (2026-12-22). The modules and the data file names are listed in `PLAN.md`,
  "File layout".
- Three nucleons (2026-12-23, `PLAN.md`, "Decisions for three nucleons"). The coupling in 3S1 is
  fitted to the pole of the deuteron at -2.22 MeV (`three_nucleon_couplings` in `rlm3d/tuning.py`), and the results for
  two nucleons keep `a_t = 5.42 fm`. A profile `D(r_n)` of the three-body coupling is used, and a constant `D` is not.
- Estimator for the scattering of a bound state (2026-12-23). RESOS obtains the amplitude with LSZ reduction. The
  source is an interpolating operator with the quantum numbers of the neutron and the deuteron, the overlap with the
  deuteron is obtained from the two-nucleon correlator, and the external propagators are divided out.
- Triton (2026-12-23, `PLAN.md`, "Correction of the three-body tuning"). The triton is a test case and not a physical result, since its
  center of mass is not separated at any size that was computed. For further work, the cutoff `l <= Lambda r` and `D(r_n)` tuned
  without the penalty (`free_profile` in `rlm3d/pair_coupling.py`) are used. All other calculations keep the single `l_max`.
- Neutron-deuteron scattering, quartet channel (2026-12-23, `PLAN.md`, "Results of Stage 12" and "Results of Stage 13"). For three nucleons the coupling
  `C(L, r_n)` is used (`rlm3d/pair_coupling.py`), and the results for two nucleons keep `C(r_n)`. The estimator uses the overlap `Z`
  measured on the lattice. The parameters are `omega = 1 MeV`, `epsilon = 1 MeV`, `a = 2 fm`, `l_max = 12`, a wall at 30 fm, and
  `E <= 1 MeV`, with `a = 1.5 fm` and a wall at 18 fm as a check. This does not satisfy `omega >> epsilon`. The number of momenta in the
  interpolation is chosen such that the largest one is about 0.32 fm^-1 (five at 30 fm).
- Real time only (2026-12-24). The project studies only evolution in real time. Evolution in imaginary time is not used for the systems with more nucleons.
- Cubic lattice (2026-12-26, `PLAN.md`, "Mean field propagation on a cubic lattice"). The mean field propagation is also studied on a cubic lattice (`rlm3d/cubic.py`) with periodic boundary conditions, the nearest neighbor stencil, and constant couplings fitted to `a_s` on the infinite lattice. The lattice is used alongside
  the basis `|r l m>` to compare their performance, and it does not replace this basis. The scalability of the engines is done first, followed by the test of the separate operators at a spacing of 3 to 4 fm (`PLAN.md`, "Engines for larger cubic lattices").
- Trotter step on the cubic lattice (2026-12-26). The kinetic term is outside and the contact interaction in the middle. The links are applied in the x, y, and z directions with even before odd links, and in the opposite order in the second half (`trotter_terms` in `rlm3d/cubic.py`).
- RESOS only (2026-12-26). Scattering observables are extracted with RESOS. Finite volume methods such as that of Luscher are not used.
- Exact state of four nucleons (2026-12-24, `PLAN.md`, "Exact reference for two deuterons"). The exact evolution of four nucleons with total orbital angular momentum zero (`rlm3d/exact4b.py`, `rlm3d/dd_estimator.py`) is used only as a reference for the
  propagation methods. It is not a method under study.

## Open decisions

Each of these is settled with Anthony before work that depends on it is started, and the outcome is recorded in this file.

- Doublet channel, paused (`PLAN.md`, "Correction of the three-body tuning"). The kinetic energy of the center of mass of the triton is
  0.6 of the exact value at `a = 1 fm`, and the ratio of the penalty is 0.76. A second three-body term that corrects this kinetic energy
  has not been tested. The method for the doublet channel is open, and this size is too expensive for scattering in the present code.
- Deuteron-deuteron scattering (`PLAN.md`, "Four nucleons, exploratory calculations" and the sections after it). The exact reference for `S = 2` exists (`rlm3d/exact4b.py`), and
  its scattering length has a spread of about 1 fm between the fits. No form of the operator propagation that was tested gives the amplitude at low energy with a controlled error at a lower
  cost than the state of four nucleons. The form with one pion exchange, the channel, and the treatment of the inelastic channels are open.
- Replacement of removed monomials by a mean field (`PLAN.md`, "Replacement of removed monomials by a mean field"). The replacement of `Z_k = 1 - 2 n_k` by its vacuum value reduces the error of the truncation by a factor of 60 to 5000 at `l_max = 0` and of 10 to 400 at `l_max = 1`. Applied to all monomials it is the evolution of the state of `A` nucleons. Whether these rules are admitted as Majorana
  propagation, and which one, is open. The truncation record of Stage 15 is not valid for them.
- Mean field for separately evolved operators, ended by Anthony on 2026-12-26 (`PLAN.md`, "Note on the separately evolved operators"). The code, the data, and `writeup/separate_note.tex` are kept.
  With a cutoff of the weight, with or without a mean field, the correlators are accurate only for times that are shorter than the estimator of
  bound states at low energy requires. The results are in the sections of `PLAN.md` from "Mean field for separately evolved operators and for three nucleons" to
  "Pair operators with a mean field from the other pair".
- Cubic lattice, next step (`PLAN.md`, "Engines for larger cubic lattices"). The time with a small error of the separate operators at weight 3 is about `1/|V|` for nucleons at one site. Weight 5 increases it by a factor of 1.3 to 1.6 (`PLAN.md`, "Separate operators at weight 5 on the cubic lattice"). A larger spacing and separated nucleons increase it, and it is shorter than `T = 1 MeV^-1` in all cases. The spacing, the sources, and a larger weight are open.
- Required time of the correlators (`PLAN.md`, "Accuracy of the RESOS estimator for correlators at short times"). The quartet scattering length requires `epsilon` of 1 to 2 MeV and about 3 MeV^-1 (2 with an extension in time), which is 5 to 25 times longer than the separate operators reach. At `epsilon = 8 MeV` the amplitude at fixed momenta is accurate within 10 percent at 0.5 MeV^-1, and the interpolation to the complex momentum of the energy fails. Whether this interpolation is improved or the time is increased by other means is open.
- Next step of the project. All items of the plan of improvements and the decisions D1 to D4 are done or ended (`PLAN.md`, "Decisions of 2026-12-25" and the sections after it). The work in the basis `|r l m>` is done, and the work continues on the cubic lattice (Anthony, 2026-12-26). The pair operators with a mean field from the other pair
  extend the time with a small error by a factor of 1.2 to 1.8 on the lattice, and the error of the Fourier transform at `epsilon = 4 MeV` is 11 to 38 percent for `L = 4`. The smallest error is that of two deuterons with zero momentum and the field in both operators (`PLAN.md`, "Pair operators with a mean field on the cubic lattice"). At `epsilon` of 1 to 2 MeV the transform error is 29 percent or more over 0 to 10 MeV and 2 to 13 percent at the threshold, and operators with definite momenta are not more accurate (`PLAN.md`, "Pair operators on the cubic lattice at small `epsilon`, and with definite momenta"). The RESOS estimator for two deuterons on the lattice exists (`PLAN.md`, "RESOS estimator for two deuterons on the cubic lattice with exact correlators"). With exact correlators and `epsilon >= 1 MeV` in boxes of up to 24 fm the scattering length is 2.3 to 4.4 fm depending on the fit, and it is determined mostly by the kinematic term. Therefore, this scattering length is not accessible with the pair operators. The next step is open. A response function at short times (`epsilon` of 10 MeV or more) was proposed and not started.
