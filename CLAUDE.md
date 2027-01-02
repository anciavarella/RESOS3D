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
| `truncation_note.tex` | tests of the proposed truncation methods for the evolution of the probe (2026-12-28) |
| `dd_inelastic_note.tex` | inelastic scattering of two deuterons on the cubic lattice with all truncations of the weight, and exact correlators in larger boxes (2027-01-01) |
| `closure_note.tex` | projection of the evolution of the probe with the metric of the nucleus, and three other closures (2026-12-29) |

The work in the basis `|r l m>` is done, and the work continues on a periodic cubic lattice (Anthony, 2026-12-26). The studies on
the lattice are in the sections of `PLAN.md` from "Mean field propagation on a cubic lattice" to "Correlations of two nucleons in
the replacement of the terms of rank 3", and no note in `writeup/` describes them. The last of them compute the density response of a nucleus from
the evolution of the probe (`rlm3d/probe_cubic.py`). The tests of the proposed truncation methods for this evolution are in `PLAN.md`, "Tests of the proposed truncation methods", and in `writeup/truncation_note.tex`.
The inelastic scattering of two deuterons is in `PLAN.md`, "Inelastic scattering of two deuterons", and in `writeup/dd_inelastic_note.tex`.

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

Items 2 and 4 describe the basis `|r l m>`. On the cubic lattice the modes are `(x, y, z, spin, isospin)`, and no penalty is used, since the
total momentum is conserved. The present observable on the lattice is a density response and not a scattering observable ("Settled decisions").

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

5. **States and operators are described in second quantization** (Anthony, 2026-12-30), in comments, notes, plans, and replies. States are written with creation operators on the vacuum, and amplitudes are matrix elements such as `<x|O^dag|Psi>` with an occupation state `|x>`.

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

These points follow from the goals above and constrain any implementation. The items on the modes, the penalty, the kinetic term, and
`l_max` apply to the basis `|r l m>`, and the last two items on the cubic lattice apply to `rlm3d/cubic.py` and the modules that use it.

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
- On the cubic lattice with `L^3` sites the number of modes is `4 L^3`. The center of mass separates exactly, and the contact
  interaction couples only modes at one site.
- In the evolution of the probe, the density operator is evolved in place of the operators `c(t)`. The number of coefficients is `N^2` for rank 1, `N^4`
  for rank 2, and `N^6` for rank 3 with `N = L^3` sites, and it does not depend on the number of nucleons. The state of the nucleus enters through its densities of one and two nucleons.
  For helium-4 a product of functions of the distances of the pairs is as accurate as the exact state, and a Hartree-Fock state is not. The last time `T` can be chosen
  without the exact response (`stopping_time` in `rlm3d/probe_cubic.py`), and its estimate of the error is not a bound (`PLAN.md`, "Approximate state of the nucleus and last time of the probe").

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
- Cubic lattice (2026-12-26, `PLAN.md`, "Mean field propagation on a cubic lattice"). The lattice (`rlm3d/cubic.py`) has periodic boundary conditions, the nearest neighbor stencil, and constant couplings fitted to `a_s` on the infinite lattice. It was introduced
  alongside the basis `|r l m>` to compare their performance. Later on the same day Anthony decided that the work in the basis `|r l m>` is done. Its code and data are kept.
- Trotter step on the cubic lattice (2026-12-26). The kinetic term is outside and the contact interaction in the middle. The links are applied in the x, y, and z directions with even before odd links, and in the opposite order in the second half (`trotter_terms` in `rlm3d/cubic.py`).
- RESOS only (2026-12-26). Scattering observables are extracted with RESOS. Finite volume methods such as that of Luscher are not used.
- Response function (2026-12-26, `PLAN.md`, "Density response of a model of helium-4 from the evolution of the probe"). The observable on the lattice is the density response averaged over `epsilon`, since it is defined at a finite `epsilon`. The scattering length of two deuterons
  is not determined by correlators with `epsilon >= 1 MeV` in the accessible boxes, also if they are exact (`PLAN.md`, "RESOS estimator for two deuterons on the cubic lattice with exact correlators").
- Interaction for more than four nucleons (2026-12-27, `PLAN.md`, "Binding of larger nuclei and sampled densities for helium-4"). The interaction that is fitted to helium-4 binds 16 nucleons too strongly. The method is tested with two weaker interactions, and a three-body repulsion is not pursued as the next step.
- Exact state of four nucleons (2026-12-24, `PLAN.md`, "Exact reference for two deuterons"). The exact evolution of four nucleons with total orbital angular momentum zero (`rlm3d/exact4b.py`, `rlm3d/dd_estimator.py`) is used only as a reference for the
  propagation methods. It is not a method under study.
- Engines on the cubic lattice (2026-12-27, `PLAN.md`, "Speed and memory of the engines on the cubic lattice"). The evolution of the probe uses the Numba kernels (`rlm3d/probe_kernels.py`) for 27 or more sites, and the separate operators use the block form of the
  links, for which `floor` applies to the summed coefficient. The hopping in the kernel (`picture="direct"`) is an option, since its step is limited to about 0.012 MeV^-1 at `a = 2 fm`. `complex64` is an option and is used for results at `L >= 5` only after its accuracy is measured at this size.
  The truncation techniques (`rlm3d/probe_truncation.py`) use the same kernels, and the rank 3 (`rlm3d/probe_rank3.py`) has its own kernels, which are the default for 8 or more sites (2026-12-29, `PLAN.md`, "Truncation techniques with the fast engines"). The terms with `lambda` in the rank 3 use the general contractions and require most of its time.
- Projection with the metric of the nucleus (Anthony, 2026-12-29, `CLOSURE_PLAN.md`). It is tested as a method of this project in the form of a truncated evolution of the operator, which replaces the decision of 2026-12-27 that set it aside. The tests are completed (`PLAN.md`, "Closures with the metric of the nucleus", `rlm3d/probe_projection.py`, `writeup/closure_note.tex`), and whether it becomes the method for the response is open.
- Focus of the project (Anthony, 2026-12-30). The project applies techniques of quantum information science to problems of nuclear dynamics, and it does not refine traditional many-body methods. Therefore, the optimization of the orbitals and further correlations in the approximate state of the nucleus are not pursued. The sampler
  (`rlm3d/nucleus_sampler.py`) is kept as it is.
- Strings and operator entanglement of the evolved probe (Anthony, 2026-12-30, `PLAN.md`, "Growth of the evolved probe in the space of operators"). The growth of the strings and of the bond dimension, the division of the time, moving operators, layers, a circuit with strings, and dressed strings as a classical method were tested in boxes with up to 8 sites (`rlm3d/operator_growth.py`,
  `rlm3d/operator_split.py`, `rlm3d/operator_layers.py`, and `rlm3d/sparse_strings.py`). The dressed strings decrease the error by a factor of 1.1 to 1.9 in most cases, and the error for nucleons remains at 19 to 57 percent at `epsilon = 10 MeV` with up to 10,000 strings. A combination of adaptively kept strings with the projection with the metric of the nucleus was proposed and is not pursued now.
- References for collisions (Anthony, 2027-01-02, `TDHF_TDCC_PLAN.md`). The long-term goal is the evolution in real time of collisions of larger nuclei, and two deuterons are a test of the code. TDHF and time-dependent coupled cluster are used only as references for now and are not methods of the project. They are tested only on the three-dimensional lattice, and no chain is simulated.

## Open decisions

Each of these is settled with Anthony before work that depends on it is started, and the outcome is recorded in this file.

- Doublet channel, paused (`PLAN.md`, "Correction of the three-body tuning"). The kinetic energy of the center of mass of the triton is
  0.6 of the exact value at `a = 1 fm`, and the ratio of the penalty is 0.76. A second three-body term that corrects this kinetic energy
  has not been tested. The method for the doublet channel is open, and this size is too expensive for scattering in the present code.
- Deuteron-deuteron scattering (`PLAN.md`, "Four nucleons, exploratory calculations" and the sections after it). The exact reference for `S = 2` exists (`rlm3d/exact4b.py`), and
  its scattering length has a spread of about 1 fm between the fits. No form of the operator propagation that was tested gives the amplitude at low energy with a controlled error at a lower
  cost than the state of four nucleons, and the same holds for the cubic lattice. The form with one pion exchange is open.
  Inelastic scattering on the cubic lattice was started on 2026-12-29 (`DD_SCATTERING_PLAN.md`, branch `dd-inelastic-scattering`). Anthony decided that the breakup for `S = 2` is computed first and `dd -> t p` for `S = 0` second, with RESOS and with packets, with local pairs and full deuterons as sources, and with all truncations of the weight. No result of a diagnostic ends this work.
  All stages are completed (2026-12-31, `PLAN.md`, "Inelastic scattering of two deuterons"). For the breakup at `a = 4 fm` the pair operators with rank 3 and the field of the first pair (`pair:3:second`) have an error below 20 percent of the inelastic probability of the box for `epsilon` of 2 to 20 MeV and `L` = 3 and 4. At `a = 2 fm` no truncation reaches the time of about 0.4 MeV^-1 that `epsilon = 10 MeV` requires, and for `dd -> t p` none does at `a` = 3 and 2 fm.
  With exact correlators neither RESOS nor the packets give a physical probability in boxes with `L <= 6`. Anthony chose larger boxes as the next step (2026-12-31, `PLAN.md`, "Larger boxes for two deuterons"). With the symmetry of the cube (`rlm3d/dd_wedge.py`) exact correlators for `S = 2` are computed for up to `L = 12`. Below the breakup both estimators satisfy the unitarity within about 10 percent in boxes with `L` = 10 and 12 and a size of at least 30 fm,
  where RESOS requires `epsilon = 0.5 MeV`, the interpolation to the complex momentum with the degree 1, and `S` at the real energy. Above the breakup the packets give an upper limit of about 0.25 for its probability up to 9 MeV, and RESOS gives no result. For `S = 0` (`rlm3d/dd_wedge_singlet.py`, up to `L = 10`) the unitarity is violated by up to 32 percent in the best case, and the probability of `dd -> t p` near 2 MeV is between 0.3 and 0.9 for different boxes and spacings.
  The kinetic energy of the triton corresponds to a mass that is too large by a factor of 8.3, 4.7, and 3.5 at `a` = 4, 3, and 2.5 fm, so that these spacings do not give a physical `dd -> t p`. In boxes with `L` = 6 and 8 the pair operators with rank 2 (`rlm3d/pair_large.py`) have errors of 25 to 54 percent in the elastic amplitude for times up to 0.6 MeV^-1, and the unitary estimator requires 5 to 10 MeV^-1.
  The next step for `S = 0` (a smaller spacing or another three-body interaction) is open. A faster evolution of the pairs with rank 3 and the cause of the larger errors for `S = 0` are open.
- Replacement of removed monomials by a mean field (`PLAN.md`, "Replacement of removed monomials by a mean field"). The replacement of `Z_k = 1 - 2 n_k` by its vacuum value reduces the error of the truncation by a factor of 60 to 5000 at `l_max = 0` and of 10 to 400 at `l_max = 1`. Applied to all monomials it is the evolution of the state of `A` nucleons. Whether these rules are admitted as Majorana
  propagation, and which one, is open. The truncation record of Stage 15 is not valid for them.
- Mean field for separately evolved operators, ended by Anthony on 2026-12-26 (`PLAN.md`, "Note on the separately evolved operators") and opened again on 2026-12-29 only for the inelastic scattering of two deuterons (`DD_SCATTERING_PLAN.md`). The code, the data, and `writeup/separate_note.tex` are kept.
  With a cutoff of the weight, with or without a mean field, the correlators are accurate only for times that are shorter than the estimator of
  bound states at low energy requires. The results are in the sections of `PLAN.md` from "Mean field for separately evolved operators and for three nucleons" to
  "Pair operators with a mean field from the other pair".
- Separate operators and pair operators on the cubic lattice (`PLAN.md`, sections from "Engines for larger cubic lattices" to "Pair operators on the cubic lattice at small `epsilon`"). The correlators are accurate only for times that are shorter than those that the scattering lengths require
  (`PLAN.md`, "Accuracy of the RESOS estimator for correlators at short times"). A larger weight, other sources, and an improved interpolation to the complex momentum of the energy at a large `epsilon` are open, and the work continued with the response function.
- Accuracy of the response for more nucleons (`PLAN.md`, "Error of the evolution of the probe for 4 to 16 nucleons in small boxes" and "Correlations of two nucleons in the replacement of the terms of rank 3"). With the correlations of two nucleons the error in small boxes is 2 to 4 percent for 4 nucleons at `epsilon = 10 MeV`.
  For 8 to 16 nucleons it is 7 to 11 percent at 20 MeV and is not controlled at 10 MeV. The remaining error is caused by the fluctuations of three nucleons and their correlations in the nucleus, and which of them dominates is not known. For helium-4 in the periodic box with `L = 4` the correlations of two nucleons give 8.9, 5.9, and 6.8 percent at 10 MeV for the three momenta, where the rank 2 with the field gives 4.4, 8.4, and 9.3 percent.
  Eight proposed techniques were tested (`PLAN.md`, "Tests of the proposed truncation methods", `TRUNCATION_PLAN.md`, 2026-12-28). None meets the five criteria for a large nucleus. The corrected correlator (`2:pairs+corrected` in `scripts/measure_truncation.py`) reduces the error at no cost in most cases, and the divided evolution
  reduces it by a factor of 1.4 to 2.1 for 8 and 16 nucleons and requires the density of four nucleons. The term from the cumulant of three nucleons, the consistent replacement, the operators `c^dag c n n`, the products of two `lambda`, the damping, and the stationary densities do not reduce the error. The generator of the rank 2 with the field has growth
  rates of 5 to 26 MeV, and the best closure for the same operators has an error of 0.6 to 7 percent. On larger lattices (Anthony, 2026-12-28) the error for 4 nucleons is 2.0 to 2.4 percent from 12 to 27 sites, and for 8 nucleons it decreases from 21.5 percent on 8 sites to 15.7 percent on 16 sites (10.0 with the corrected correlator and 7.0 with the divided evolution), so that the
  boxes with 8 sites overestimate the error. 12 and 16 nucleons on more than 8 sites have no exact reference in the memory of a session. The change of the response between two ranks is not an estimate of the error (ratio of the error to the change between 0.12 and 2.4, `data/explore_truncation_convergence.csv`).
  The full rank 3 (`rlm3d/probe_rank3.py`, `N^6` coefficients, forms `3:field`, `3:pairs`, and `3:triples`, `PLAN.md`, "Full rank 3", Anthony, 2026-12-28) has 3.8 percent at 10 MeV for 8 nucleons on 16 sites with the field alone and 8.3 percent on 12 sites with the correlations of two nucleons, where the rank 2 has 15.7 and 25.9 percent. It is less accurate than the rank 2 for 4 nucleons (4.4 against 2.2 percent on 16 sites)
  and for 12 nucleons on 8 sites. Its growth rates on 8 sites are 14 to 57 MeV, 2 to 3 times those of the rank 2, they increase about as the square of the density, and no part of the replacement that was tested can be removed without a loss of accuracy. The ratio of the error to the change from the rank 2 to the rank 3 is 0.4 to 1.3 on 8 sites.
  The projection with the metric of the nucleus (`PLAN.md`, "Closures with the metric of the nucleus", 2026-12-29) has 0.7 to 3.5 percent at 10 MeV for 8 to 16 nucleons with the operators `P2n` and the exact state, where the rank 2 with `lambda` has 10.4 to 34.2 percent. With an approximate state it has 6.5 percent for 16 nucleons and 0.8 to 1.1 percent for helium-4 at `L = 4`, and the state limits the error and not the
  set of operators. It has no growing modes in the form `hamiltonian`, and 1e5 independent positions are sufficient for 16 nucleons on 8 sites. The error for (16, 8) with the approximate state is more than twice that with the exact state, so that criterion 3 is not met. There is no reliable estimate of its error. A sampler for 4 to 16 nucleons exists (`rlm3d/nucleus_sampler.py`, `PLAN.md`, "Sampler for 4 to 16 nucleons", 2026-12-30). With 1e5 samples its noise is at most about 1 percent at 10 MeV, and the approximate state gives an error of 6 to 9 percent for 8 to 16 nucleons on 8 sites. Fixed positions of the other nucleons, the Hermitian part of
  the generator of the rank 2, and a rank 3 without its own interaction are less accurate and are ended.
  Whether the projection, the corrected correlator, the divided evolution, or the full rank 3 is used, and whether the work on the closure continues, is open. The approximate state is not improved further ("Settled decisions", "Focus of the project").
- Next step of the project. All items of the plan of improvements and the decisions D1 to D4 are done or ended (`PLAN.md`, "Decisions of 2026-12-25" and the sections after it), and the tests of the response that Anthony asked for are completed (2026-12-27). The next step is open.
  Proposals for the mean field truncation on the cubic lattice are ranked in `PLAN.md`, "Proposals for the mean field truncation on the cubic lattice". Those for speed and memory and those for the accuracy that keep the evolution in time are implemented and merged into `main`.
  The proposals for speed and memory are implemented and merged into `main` (`PLAN.md`, "Speed and memory of the engines on the cubic lattice").
  The proposals for the accuracy were tested following `TRUNCATION_PLAN.md` (completed on 2026-12-28, with the result in the item above), and the projection, which was set aside on 2026-12-27, was tested following `CLOSURE_PLAN.md` (completed on 2026-12-29, with the result in the item above).
  The transition field for the separate operators increases the time by a factor of 1.4 to 1.9 for nucleons at one site and does not change the conclusion on them.
