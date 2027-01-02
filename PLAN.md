# Plan for the simulation code of RLM3DBasis

## Context

This file contains the plan of the stages, the rules for cloud sessions, and the results of every stage and of the exploratory
studies after them. The plan was written on 2026-12-22, before the code existed, for the first milestone (the NN two-body
problem with the leading-order contact interaction, compared with an exact two-body calculation). The later stages and studies
were added when they were agreed with Anthony. The sections with plans and results are a dated record. A statement
in them can be replaced by a later section, and the decisions that are valid now are in `CLAUDE.md`.

Each piece of work is done in one cloud session, which sees only the GitHub repository `anciavarella/RESOS3D`. Therefore,
everything that a session needs has to be committed before it starts. If a decision is open, the session reports the
numbers and does not choose for Anthony.

## Status

Each session updates the line of its stage on its branch. The branches named in this file were merged into `main` and deleted on
2026-12-26. The branch `claude/amazing-euler-xnj6km` with the work on the cubic lattice was merged and deleted on 2026-12-27.

- Stage 0 (preparation of the repository). Files prepared on 2026-12-22.
- Stage 1 (basis, Hamiltonian, and Majorana form). Code and tests completed on 2026-12-22 on the
  branch `stage-1-hamiltonian`. Anthony chose the grouped form of the Trotter factors with the counts
  below.
- Stage 2 (exact two-body reference, sources, and estimator). Code, tests, and scans completed on
  2026-12-22 on the branch `stage-2-reference`. Anthony settled the coupling `C(r)`, the tuning
  targets, and the numerical parameters (section "Results of Stage 2").
- Stage 3 (dictionary engine and measurement). Code, tests, and measurements completed on 2026-12-22
  on the branch `stage-3-dict-engine`. The truncation of the Majorana propagation was
  settled on 2026-12-25 after Stage 14 (sections "Results of Stage 3" and "Decisions of 2026-12-25").
- Stage 4 (fast engine). Anthony chose the basis `{1, c, c^dag, c^dag c}` for the fast engine. Code,
  tests, and measurements completed on 2026-12-22 on the branch `stage-4-numba-engine`, after Stage 5
  (section "Results of Stage 4").
- Stage 5 (second operator basis). Derivation, code, tests, and comparison completed on 2026-12-22 on
  the branch `stage-5-opbasis`, before Stage 4 (section "Results of Stage 5").
- Stage 6 (first milestone). Calculations, figures, and the note `writeup/milestone_note.tex` completed
  on 2026-12-22 on the branch `stage-6-milestone`. The form of the estimator at finite `epsilon` was
  settled on 2026-12-22 (section "Results of Stage 6"). Merged into `main`.
- Stage 7 (one pion exchange in the exact reference). Code, tests, scans, and the note
  `writeup/ope_estimator_note.tex` completed on 2026-12-22 on the branch `stage-7-ope-reference` and
  merged into `main`. The proposal in "Results of Stage 7" was accepted by Anthony on 2026-12-22.
- Stage 8 (propagation with one pion exchange). Code, tests, and measurements completed on 2026-12-22 and
  merged (section "Results of Stage 8").
- Stage 9 (results with one pion exchange). Completed and merged on 2026-12-22
  (section "Results of Stage 9" and `writeup/ope_results_note.tex`).
- Stage 10 (triton in an exact reference). Code, tests, and scans completed on 2026-12-23 on the branch
  `stage-10-triton-reference` and merged (section "Results of Stage 10"). The proposal in this section was accepted by Anthony on
  2026-12-23.
- Stage 12 (estimator for neutron-deuteron scattering). The estimator, tests, and scans for the quartet channel were completed
  on 2026-12-23 on the branch `stage-12-nd-estimator` (section "Results of Stage 12"). The doublet channel is
  paused. The proposal was accepted on 2026-12-23, and the remaining steps were done on the branches `stage-12b-nd-interpolation` and
  `stage-12c-triton`, which are merged.
- Stage 13 (results for neutron-deuteron scattering). The quartet channel was completed on 2026-12-23 on the branch
  `stage-13-nd-results` and merged (section "Results of Stage 13" and `writeup/nd_results_note.tex`). The doublet channel is paused.
- Stage 11 (triton with the propagation). Completed on 2026-12-23 on the branch `stage-11-triton-propagation` (section "Results of Stage 11"). This branch also corrects the tuning of `D(r_n)` in
  Stages 10 and 12 (section "Correction of the three-body tuning").
- Stage 14 (fast engine for Majorana monomials and scan of the truncation rules). Code, tests, and measurements completed on 2026-12-24 on the branch `claude/clever-keller-5ypnbt` (section "Results of Stage 14").
  The criterion of the scan is not met. The cap `u <= A` at the end of a step was admitted on 2026-12-25 (D1).
- Stage 15 (truncation record for the vacuum sector and extension of the correlators in time). Code, tests, and measurements completed on 2026-12-25 on the branch `claude/clever-keller-5ypnbt`. The criterion of item 4 is met, and that of item 5 is not met (section "Results of Stage 15").

The following work was not done as a numbered stage. Each item has its own section below.

- Four nucleons and products of separately evolved pairs (2026-12-23 to 2026-12-25). Exploratory calculations, and the exact reference for two deuterons with `S = 2`. Ended with the decisions D3 and D4.
- Replacement of removed Majorana monomials by a mean field (2026-12-25). Completed. Whether these rules are admitted as Majorana propagation is open.
- Separately evolved operators with a cutoff of the weight and a mean field (2026-12-25 and 2026-12-26). Ended by Anthony on 2026-12-26 (`writeup/separate_note.tex`).
- Propagation on a cubic lattice and separate operators with weight 3 and 5 (2026-12-26). Completed. The times with a small error are at most 0.4 MeV^-1 (sections from "Mean field propagation on a cubic lattice" to "Separate operators at weight 5 on the cubic lattice").
- Accuracy of the RESOS estimator for correlators at short times (2026-12-26). Completed. The quartet scattering length requires about 3 MeV^-1.
- Pair operators with a mean field on the cubic lattice (2026-12-26). Completed, also for small `epsilon` and definite momenta.
- RESOS estimator for two deuterons on the cubic lattice with exact correlators (2026-12-26). Completed. The scattering length is not determined for `epsilon >= 1 MeV` in boxes of up to 24 fm.
- Density response of a model of helium-4 from the evolution of the probe (2026-12-26 and 2026-12-27). Completed, with an approximate state, a rule for the last time, and sampled densities.
- Response of 4 to 16 nucleons in small boxes, without and with the correlations of two nucleons (2026-12-27). Completed. The next step is open.
- Speed and memory of the engines on the cubic lattice (2026-12-27). All items of `SPEED_PLAN.md` are completed, and the branch `cubic-engines-speed-and-memory` was merged into `main` and deleted. Anthony settled the defaults
  (section "Speed and memory of the engines on the cubic lattice").
- Tests of the proposed truncation methods for the evolution of the probe (`TRUNCATION_PLAN.md`, 2026-12-27 and 2026-12-28). Completed and merged into `main` on 2026-12-29, with the note `writeup/truncation_note.tex`. No technique meets the criteria for a large nucleus, and the selection of a technique is a decision for Anthony (section "Tests of the proposed truncation methods").
- Merge of the two branches above (2026-12-29). The techniques of the truncation tests use the kernels, and the rank 3 has its own kernels (section "Truncation techniques with the fast engines").
- Inelastic scattering of two deuterons on the cubic lattice with all truncations of the weight (`DD_SCATTERING_PLAN.md`, branch `dd-inelastic-scattering`, 2026-12-29). Completed on 2026-12-31, with the note `writeup/dd_inelastic_note.tex`. At `a = 4 fm` the pair operators with rank 3 give the breakup probability of the box within 20 percent, no truncation gives `dd -> t p` at `a` = 3 and 2 fm, and no estimator gives a physical probability in boxes with `L <= 6` (section "Inelastic scattering of two deuterons").
- Larger boxes for two deuterons with `S = 2` (Anthony, 2026-12-31, same branch). Exact correlators for up to `L = 12`. Below the breakup both estimators give `|S|` within about 10 percent of 1 in most boxes of 30 fm and more, and above it the error of `1 - |S|^2` is as large as its value (section "Larger boxes for two deuterons"). For `S = 0` the unitarity is violated by 10 to 30 percent or more in all boxes, and the mass of the triton in its kinetic energy is too large by a factor of 3.5 to 8. The pair operators with the rank 2 were tested for up to `L = 8`. The work is completed.
- Closures with the metric of the nucleus (`CLOSURE_PLAN.md`, 2026-12-29). Completed on 2026-12-29 on the branch `metric-projection-closure`, with the note `writeup/closure_note.tex`. The projection reduces the error in all cases, and for an approximate state the state limits the error. Whether the projection becomes the method for the response is a decision for Anthony (section "Closures with the metric of the nucleus").
- Sampler for 4 to 16 nucleons (2026-12-30). Completed on the branch `metric-projection-closure`. The error of the approximate state limits the response.
- Growth of the evolved probe in the space of operators, sparse strings, and dressed strings (exploratory, 2026-12-30, same branch). Completed in boxes with up to 8 sites. With up to 10,000 dressed strings the error for nucleons remains at 19 to 57 percent at `epsilon = 10 MeV` (section "Growth of the evolved probe in the space of operators").
- Merge of the branches `dd-inelastic-scattering` and `metric-projection-closure` into `main` (2027-01-02). All tests pass on Anthony's computer except `test_periodic_box` in `tests/test_probe_projection.py`, which has a deviation of `1.05e-7` for a limit of `1e-7`, also before the merge. `scripts/measure_ope.py` does not start on Windows, since it imports the module `resource`. Anthony accepted both (2027-01-02).

## The factors of the Trotter step (settled in Stage 1)

The grouped form described under "Counts obtained in Stage 1" was chosen by Anthony on 2026-12-22.
The next two paragraphs are the original statement of the question.

The note applies each factor of the Trotter step as a product of rotations of the merged monomials
`h_Q Gamma_Q`. A single quartic monomial does not conserve the particle number, so a product of
such rotations in an arbitrary order does not leave the vacuum invariant and does not act within
the two-nucleon sector. The exact reference "with the same Trotter circuit" would then require the
full Fock space.

The recommended form is to take the Hermitian fermion terms as the Trotter factors. A factor is
`v c^dag_a c^dag_b c_d c_c + h.c.` with the antisymmetrized coefficient (or `v n_a n_b`, or a
one-body term). Each factor is an exact product of at most 8 commuting rotations
(`PROPAGATION_OPTIMIZATIONS.md`, Section 1), conserves the particle number, and gives zero on the
vacuum. The exact reference applies the same factor as a small rotation in the two-nucleon basis.
The cost is a larger number of rotations than the merged count of Table I of the note. Stage 1
reports both counts for `l_max <= 2`, and Anthony confirms the choice before Stage 2 is started.

### Counts obtained in Stage 1

The table gives the number of quartic rotations in one application of `H_2` (contact and penalty).
The numbers were obtained with `scripts/count_rotations.py` and are stored in
`data/rotation_counts.csv`. The total for `N_r` radii is `N_r` times the first number plus
`N_r (N_r - 1)/2` times the second.

| `l_max` | block | fermion terms | rotations, one factor per term | rotations, grouped terms | merged monomials |
|---|---|---|---|---|---|
| 0 | one radius | 7 | 14 | 14 | 14 |
| 0 | pair of radii | 0 | 0 | 0 | 0 |
| 1 | one radius | 212 | 940 | 868 | 868 |
| 1 | pair of radii | 96 | 768 | 576 | 576 |
| 2 | one radius | 2,527 | 15,830 | 14,494 | 14,494 |
| 2 | pair of radii | 1,536 | 12,288 | 9,216 | 9,216 |

The grouped form was not part of the plan. The fermion terms on the same four modes are sums of the
same 8 monomials, and these monomials commute. The same holds for the terms
`n_b (c^dag_a c_c + h.c.)` with equal `a, c` and different `b`, and for all terms `n_a n_b`.
Therefore, the terms of each group can be applied as one factor in which equal monomials are merged.
Each factor conserves the particle number and gives zero on the vacuum, and the number of rotations
is equal to the merged count. It is the same unitary operator as the form with one factor per term
in the order of the groups. A product of the rotations of the merged monomials is therefore
excluded only if the rotations of different groups are interleaved.

`trotter.py` contains both forms. The grouped form is the default, and the form with one factor per
term is kept as a check.

## File layout

```
rlm3d/
  angular.py      Clebsch-Gordan, 3j, Gaunt, Pi^lambda, D (from writeup/check_matrix_elements.py)
  basis.py        mode index j <-> (n, l, m, s_z, t_z), parameters dataclass, units (MeV, fm)
  hamiltonian.py  one-body terms, V^{nn'} of contact and penalty, list of Hermitian fermion terms
  majorana.py     expansion into Gamma monomials, product, sign and vacuum identities
  trotter.py      ordered list of factors and rotations of one symmetric second-order step
  sources.py      O_ST in the basis, 0s and 1s center-of-mass sources, readout weights
  exact2b.py      two-nucleon basis, sparse H, continuous-time and Trotter evolution of <0| O
  estimator.py    G(E), T(E), p cot(delta), unitarity check, free bubble
  tuning.py       tuning of the couplings on the exact correlator
  ope.py          matrix elements of one pion exchange (Stage 7)
  continuum.py    relative motion in the continuum with one pion exchange (Stage 7)
  exact_ope.py    exact reference with one pion exchange for 1S0 and 3S1-3D1 (Stage 7)
  ope_estimator.py  estimators and tuning with one pion exchange (Stage 7)
  spectral.py     correlators from the complete spectrum, one-nucleon correlator (Stage 6)
  records.py      truncation record, row budget exception
  prop_dict.py    dictionary engine in the Majorana basis
  prop_opbasis.py dictionary engine in the basis {1, c, c^dag, n}
  prop_numba.py   fast engine in the basis {1, c, c^dag, n} (Stage 4)
  prop_rows.py    fast engine in the Majorana basis with further truncation rules (Stage 14)
  extension.py    extension of correlators in time (Stage 15)
  io.py           data file names, results files that are written after every finished item
  cm_mixing.py    amplitudes between the lowest states of the center of mass (Stage 9)
  three_body_continuum.py  STM equation for three nucleons in the continuum (Stage 10)
  exact3b.py      exact reference for three nucleons (Stage 10)
  triton_propagation.py  triton with the operator propagation (Stage 11)
  nd_estimator.py  LSZ reduction for the neutron and the deuteron (Stage 12)
  pair_coupling.py  couplings C(L, r_n), cutoff l <= Lambda r, D(r_n) without the penalty (Stage 12)
  nd_propagation.py  quartet channel with the fast engine (Stage 13)
  prop_mean_field.py  Majorana propagation with removed monomials replaced by a mean field
  exact4b.py      exact reference for two deuterons with S = 2
  dd_estimator.py  LSZ reduction for two deuterons from the correlators of exact4b.py
  dd_lsz.py       LSZ reduction for two deuterons on the lattice
  dd_integral.py  integral equation in time for two deuterons
  four_body_continuum.py  two deuterons in the continuum
  dd_propagation.py  propagation of the product of four operators c
  factorized.py   two deuterons from separately evolved operators c(t)
  pair_blocks.py  separately evolved products c c
  pair_powers.py  products of up to four pairs with a cutoff of the rank
  pair_exponent.py  evolution of pairs with a truncated exponent
  separate_field.py  separately evolved operators with a cutoff of the rank and a mean field
  contractions.py  products of normal-ordered operators for separate_field.py
  pair_scattering.py  projection and common exponent for the scattering of pairs
  operator_product.py  vacuum matrix elements without the state of A nucleons, residual
  nd_separate.py  quartet channel from separately evolved operators
  dd_separate.py  two deuterons from separately evolved operators
  pair_field.py   two deuterons from two pair operators with a mean field
  cubic.py        periodic cubic lattice: terms, Trotter step, sources, exact pair, couplings (2026-12-26)
  prop_cubic.py   Majorana propagation on the lattice at total momentum zero (2026-12-26)
  separate_cubic.py  separate operators c(t) on the lattice up to weight 3 without the state (2026-12-26)
  separate_sparse.py  separate operators c(t) on the lattice at weight 5 with a cutoff (2026-12-26)
  alpha_cubic.py  model of helium-4 on the lattice and its exact density response (2026-12-26)
  probe_cubic.py  evolution of a one-body operator with a mean field from the nucleus (2026-12-26)
  probe_kernels.py  Numba kernels for the rank 2 of probe_cubic.py that use the range of V (2026-12-27), and for the rank 3 of probe_rank3.py (2026-12-29)
  sampled_cubic.py  sampled densities of one and two nucleons for a product of pair functions (2026-12-27)
  nucleus_sampler.py  sampled occupation states of 4 to 16 nucleons for the projection with the metric of the nucleus (2026-12-30)
  exact_box.py    exact state and response of 4 to 16 nucleons in small open boxes (2026-12-27)
  operator_growth.py  exact expansion of the evolved probe in strings and its operator entanglement (2026-12-30)
  operator_split.py   division of the time between the two operators, one-body frames, and moving operators (2026-12-30)
  operator_layers.py  strings of operators that are transformed by several layers (2026-12-30)
  sparse_strings.py   sparse evolution of the probe in strings, and correlators with a circuit (2026-12-30)
  probe_contraction.py  contractions of operators of any rank with the densities of one and two nucleons, for small boxes (2026-12-27)
  probe_rank3.py       evolution of the probe with all operators of rank 3 and the replacement of the terms of rank 4 (2026-12-28)
  probe_truncation.py  proposed changes of the truncation of the probe: divided evolution, terms added to the derivative, operators of rank 3 with two nucleons at fixed sites, stationary densities (2026-12-27)
  pair_cubic.py   pair operators for two deuterons on the lattice with a mean field (2026-12-26)
  dd_cubic.py     RESOS estimator for two deuterons on the lattice with the exact evolution (2026-12-26)
  dd_channels.py  channels of two deuterons with S = 2 and 0: couplings, triton, states, local pairs, dispersion (2026-12-29)
  dd_exact.py     exact evolution of four nucleons for these channels, with the overlaps with all states of the breakup (2026-12-29)
  dd_amplitudes.py  inelastic amplitudes with RESOS and with packets (2026-12-29)
  dd_window.py    both estimators for stored correlators, for the tables of scripts/measure_dd_inelastic.py (2026-12-29)
  dd_wedge.py     exact evolution for `S = 2` with the symmetry of the cube, up to `L = 12` (2026-12-31)
  dd_wedge_singlet.py  the same for `S = 0` and isospin 0, with one component (2027-01-01)
  pair_large.py   pair operators with the rank 2 in large boxes, with N^2 operations for each step (2027-01-01)
  dd_truncated.py  names of all truncations and their correlators for two deuterons (2026-12-29)
  dd_product.py   bra of four separate operators for all final states at the same time (2026-12-29)
  pair_sparse.py  pair operators with all components of the spin in the sparse form of separate_sparse.py (2026-12-29)
tests/            pytest, one file per module or study (test_probe_kernels.py for probe_kernels.py, and the forms of the links and the threads in test_cubic.py)
scripts/          one script per scan or figure, with the commands in scripts/README.md
writeup/          notes in LaTeX
data/  figures/   outputs (never deleted, looked at before overwriting)
reports/          reports of analyses by agents, with their scripts and logs (not part of the package)
requirements.txt  numpy, scipy, numba, matplotlib, pytest
PLAN.md           this plan, with a status line per stage, and the results
SPEED_PLAN.md     plan for the speed and memory of the engines on the cubic lattice (2026-12-27)
TRUNCATION_PLAN.md  plan for the tests of the proposed truncation methods (2026-12-27)
DD_SCATTERING_PLAN.md  plan for the inelastic scattering of two deuterons (2026-12-29)
```

Data files are named `<quantity>_<channel>_a<a>_l<l_max>_Nr<N_r>_om<omega>_dt<dt>_T<T>_<method>[_del<delta>_k<k_max>].npz`
and store all parameters, the correlator, and the truncation record. The tables of a stage are in `data/stage<N>_<name>.csv`, and the files of the exploratory studies are
`data/explore_<name>.csv` and `data/explore_<name>_<parameters>.npz`.

## Rules for every cloud session

1. Read `CLAUDE.md`, the status and the relevant sections of `PLAN.md`, and
   `writeup/hamiltonian_basis_note.tex` with its notation file before writing code. Read
   `PROPAGATION_OPTIMIZATIONS.md` before changing a propagation engine.
2. Load the `mimic` skill before writing any comment, docstring, or note, and `plotstyle` before
   any figure.
3. Work on one topic only, on one branch created from the current `main`. The name of the branch describes the work. The
   form `stage-N-<name>` is used only if the work is a numbered stage.
4. Install only `requirements.txt`. Ask before adding a package.
5. Every propagation routine is tested against an exact result before it is used at a larger size,
   and every result is stored with its truncation record (hard rule 2).
6. Run `pytest` before the push. Report failures with their output.
7. Update the status and the results in `PLAN.md` and the commands in `scripts/README.md` on the branch.
   Push the branch. Do not open a pull request, do not merge, and do not push to `main`.
8. Set `NUMBA_NUM_THREADS` to at most the number of cores of the session
   (`PROPAGATION_OPTIMIZATIONS.md`, Section 2.7).

## Stage 0. Preparation of the repository (local session, on Anthony's request)

- Copy `C:\Users\Work\.claude\skills\mimic` and `plotstyle` (without `__pycache__`) to
  `.claude/skills/`.
- Add `requirements.txt` and `PLAN.md` (this file).
- Edit `CLAUDE.md`. Record the four decisions above, move the settled items out of "Open
  decisions", add the file layout, add a Linux and `pip` paragraph to "Environment" for cloud
  sessions, and amend hard rule 3 so that a cloud session may commit and push its stage branch.
- The RESOS papers in `..\DeuteronScattering\References\` are outside the repository. The estimator
  formulas needed here are in Section V of the note. Anthony decides whether the PDF files are
  added.
- Commit and push to `main` when Anthony asks.

## Stage 1. Basis, Hamiltonian, and Majorana form (branch `stage-1-hamiltonian`)

- `angular.py`, `basis.py`, `hamiltonian.py`, `majorana.py`, `trotter.py`. The functions `cg`,
  `w3j`, `gaunt`, `gpair`, `spatial_ops`, `assemble`, and `expand` of
  `writeup/check_matrix_elements.py` are moved into the package and reused. The script is kept.
- Contact and penalty only. One pion exchange is not built in this milestone.
- The Hamiltonian is produced in two forms from one source, the list of Hermitian fermion terms
  and the merged Majorana coefficients `h_0`, `h_Q`.
- Tests.
  - Sections A to G of the check script as unit tests, including the Majorana identities on 4
    modes.
  - The counts of Table I of the note for `l_max = 0, 1, 2` (14; 856, 228, 868, 576; 13,862,
    4,088, 14,494, 9,216).
  - With dense matrices for `l_max = 0` and `N_r <= 3` (12 modes), the sum of the Majorana
    monomials is equal to the fermion form, the vacuum energy is zero, every Trotter factor
    conserves the particle number, and the product of its rotations is equal to its exponential.
  - The two-body matrices are Hermitian and commute with `J_z` and `J_x`.
- Report. The number of fermion-term factors and of rotations per Trotter step against the merged
  count, for `l_max <= 2`, for the point of the previous section.

## Stage 2. Exact two-body reference, sources, and estimator (branch `stage-2-reference`)

- `sources.py`. `O_ST` of Eq. (sourceBasis) of the note for the two channels, and the `1s`
  center-of-mass source.
- `exact2b.py`. The basis of `N(N-1)/2` two-nucleon states with a wall at `N_r` points, the sparse
  Hamiltonian, the evolution in continuous time (`scipy.sparse.linalg.expm_multiply`), and the
  evolution with the Trotter step of `trotter.py`.
- `estimator.py`. `G(E)` with the regulator `epsilon`, `T(E) = C_ch + C_ch^2 G(E)`,
  `p cot(delta)`, the form `1/C_ch - I(E)` from the correlator at `C = 0`, and the relation
  `Im T^{-1} = m p/(4 pi)`.
- Tuning of `C_S` and `C_T` with the estimator on the exact correlator.
- Tests.
  - Agreement with dense evolution in the full Fock space at 8 to 12 modes (`1e-11`).
  - The Trotter result converges to the continuous-time result as `dt^2`.
  - The spin and isospin components of each channel give the same correlator.
  - At `omega = 0` and `C = 0`, the center-of-mass factor `(1 + i t/(2 M b^2))^(-3/2)` is
    reproduced within the lattice and `l_max` errors, which are reported. (The factor was corrected
    in Stage 2, see "Results of Stage 2".)
- Scan for the numerical parameters. `a`, `l_max`, `omega`, `epsilon`, `T`, `dt`, and the wall
  position are varied with the reference only, with the conditions `a << b << R`,
  `omega >> epsilon`, and `l_max >~ R sqrt(M omega)`. The session ends with a table of proposed
  values and the dependence of `p cot(delta)` on each. Anthony settles the values, and they are
  recorded in `CLAUDE.md`.

### Results of Stage 2

The scans are in the files `data/stage2_scan_*.csv` and are produced by
`scripts/scan_reference.py`. No operator truncation occurs in them. The tuning uses
`a_s = 5.42 fm` (3S1) and `a_s = -23.7 fm` (1S0) at `E = -5 MeV`, which Anthony confirmed. For a constant `p cot(delta)`, the exact values are
`-1/a_s = -0.185` and `0.042 fm^-1`. The values below are
`-(4 pi/m) T^-1 + i p` at the energy `E + i eps`, for which the exact result is real and does not
depend on `eps`. The estimator `-(4 pi/m) Re T^-1` (replaced in Stage 6) differs from the real part by
`Im sqrt(m (E + i eps))`, which is 0.07 fm^-1 at `E = 5 MeV` and `eps = 2 MeV`.

**A constant coupling does not reproduce the target.** With one `l_max` at all radii, the transverse
resolution of the contact interaction is `r/l_max`. Therefore, the ultraviolet cutoff depends on the
position of the pair, and the coupling that corresponds to a given scattering length depends on the
radius. The table shows 3S1 at `a = 1 fm`, `omega = 4 MeV`, `eps = 2 MeV`, and a wall at 24 fm, in
fm^-1. In the profile form, `C(r_n)` is determined at every radius by the condition that the `0s`
state has the target amplitude at the tuning energy without a transition to other center-of-mass
states (`tuning.py`).

| `l_max` | constant, `E = 5` | constant, `E = 10` | profile, `E = 5` | profile, `E = 10` |
|---|---|---|---|---|
| 2 | -0.249 - 0.071i | -0.229 - 0.233i | -0.110 - 0.033i | -0.058 - 0.038i |
| 4 | -0.358 - 0.101i | -0.422 - 0.346i | -0.147 - 0.030i | -0.117 - 0.031i |
| 8 | -0.429 - 0.121i | -0.556 - 0.382i | -0.170 - 0.026i | -0.158 - 0.022i |
| 16 | -0.459 - 0.128i | -0.620 - 0.395i | -0.183 - 0.023i | -0.183 - 0.023i |
| 24 | -0.466 - 0.129i | -0.635 - 0.397i | -0.187 - 0.023i | -0.188 - 0.024i |

The deviation of the constant form increases with `l_max`, and several constant couplings give the
same amplitude at the tuning energy. The profile does not change the number of rotations.
Anthony chose the profile form on 2026-12-22, and `hamiltonian.py` accepts one value of `C_S` and
`C_T` per radius.

**Center-of-mass factor.** For `phi_0s` proportional to `exp(-R^2/(2 b^2))`, the factor of a free
center of mass is `(1 + i t/(2 M b^2))^(-3/2)`. The form with `M b^2` in place of `2 M b^2` that was
recorded before is excluded by the lattice correlator, which agrees with the new form within 1.2 to
3.3 percent at `a = 0.7` and `1 fm`.

**Parameters (accepted by Anthony on 2026-12-22).** The first column is a reference with small errors, and the second is a size
for the first comparison with the Majorana propagation.

| parameter | reference | propagation | dependence of `p cot(delta)` (profile form) |
|---|---|---|---|
| `a` | 1 fm | 2 fm | reference: real part -0.172 to -0.192 for `a = 0.75` to 2 fm, magnitude of the imaginary part 0.01 to 0.13 |
| `l_max` | 16 | 1, then 2 | see the table above |
| `omega` | 4 MeV (`b = 2.3 fm`) | 4 MeV | reference: -0.163 to -0.204 at `E = 5` for `omega = 1` to 8 MeV |
| `eps` | 2 MeV | 4 MeV | reference: -0.158 to -0.183 at `E = 5` for `eps = 1` to 4 MeV |
| wall | 24 fm | 10 fm (`N_r = 5`) | reference: 0.001 to 0.002 between 24 and 30 fm, 0.06 at 12 fm and `E = 10` |
| `T` | not required (resolvent) | 1 MeV^-1 | relative error of `G(E)` 1 to 2 percent at `eps = 4`, 7 to 16 percent at `eps = 2` |
| `dt` | not required | 0.005 MeV^-1 | relative error of `G(E)` 1 percent at `a = 2 fm`, 2 to 7 percent at `a = 1 fm` |

The rows for `T` and `dt` were obtained with the constant coupling. They were repeated with `C(r)` at
the settled size (`data/stage2_scan_settled.csv`). At `eps = 4`, `T = 1`, and `dt = 0.005`, the
relative error of the amplitude is between 0.4 and 1.6 percent for both channels, both energies, and
`l_max = 1` and `2`. Most of it is the error of the finite `T`. At `T = 2` it is at most 0.7 percent.
The rotation counts are the same as with constant couplings. The propagation column does not satisfy
`a << b` or `omega >> eps`, and its `p cot(delta)` is not a physical result. It provides a test of
the propagation against the exact correlator in the same basis. With `N_r = 5` one application of
`H_2` has 10,100 quartic rotations at `l_max = 1` and 164,630 at `l_max = 2`. A symmetric step
requires about twice this number, and `T = 1` requires 200 steps. The values of `delta` and `k_max`
require the engine of Stage 3.

## Stage 3. Dictionary engine and measurement (branch `stage-3-dict-engine`)

- `prop_dict.py`. The operator is a Python dictionary from a sorted tuple of Majorana indices to a
  complex coefficient. A rotation follows Eq. (rotation) of the note. The truncation by `delta`
  and `k_max` is applied to the coefficient after the update, once per Trotter factor
  (`PROPAGATION_OPTIMIZATIONS.md`, Sections 2.1 and 2.2). No vacuum-aware pruning is applied.
- `records.py`. The peak and final number of rows, the wall time, the number of rows and the sums
  of `|o|` and `|o|^2` removed by each rule, and a row budget that raises an exception.
- Readout of Eq. (readout) of the note over the monomials with exactly two singly occupied modes.
- Tests.
  - Without truncation, the correlator is equal to the Trotter reference of Stage 2 to `1e-11` at
    `l_max = 0` and at the smallest `l_max = 1` case.
  - The rotation, the sign, and the readout against dense matrices on 4 to 6 modes.
- Measurement at small sizes, with and without truncation. The number of rows against time, the
  histogram of lengths, the number of rows that share an index with each rotation, the fraction of
  rotations that change no row, and the error of the correlator against `delta`, `k_max`, and `dt`.
- The session ends with these numbers and a recommendation for Section 4 of
  `PROPAGATION_OPTIMIZATIONS.md` (selection of rows, bit mask or index list). Anthony settles the
  structure, and it is recorded in `CLAUDE.md`.

## Results of Stage 3

The measurements are in `data/stage3_error.csv`, `data/stage3_rows.csv`, and `data/stage3_bound.csv`
and are produced by `scripts/measure_dict.py`. All runs use `a = 2 fm`, `omega = 4 MeV`, the couplings
`C(r)`, and a source with `C(0) = 1`. The errors are absolute errors of the correlator, compared with
the exact evolution with the same Trotter circuit. Unless stated otherwise, the channel is 3S1,
`dt = 0.005 MeV^-1`, and the truncation is applied after every rotation.

**Differences from the plan.** A monomial is stored as an integer bit mask and not as a sorted tuple.
The complete circuit at the smallest `l_max = 1` case can reach `2^27` monomials. Therefore, the
comparison without truncation at `l_max = 1` uses circuits with a random part of the factors, for
`N_r = 1` and `2`. The complete circuit is tested without truncation at `l_max = 0` for `N_r = 1` and
`2`.

**Number of monomials without truncation.** The products of the generators form a group with `2^k`
elements, which bounds the number of rows. The bound is saturated in the two cases that were run
(`l_max = 0`, `N_r = 1, 2`). For `N_r = 2`, 97 percent of it is reached in the first step.

| `l_max` | `N_r` | `k` | pair states of the exact reference |
|---|---|---|---|
| 0 | 2 | 13 | 28 |
| 0 | 3 | 21 | 66 |
| 0 | 5 | 37 | 190 |
| 1 | 1 | 27 | 120 |
| 1 | 5 (settled size) | 155 | 3160 |

**Error with the cutoff `delta`.** The largest error up to the time `t` and the number of rows at `t`
are listed.

| `l_max`, `N_r` | `delta` | `t = 0.005` | `t = 0.02` | `t = 0.1` | `t = 1` |
|---|---|---|---|---|---|
| 0, 2 | `1e-4` | 0.001 (64) | 0.003 (116) | 0.12 (736) | 0.78 (4150) |
| 0, 2 | `1e-5` | 8e-5 (116) | 4e-4 (376) | 0.023 (3449) | 0.033 (7267) |
| 0, 2 | `1e-6` | 3e-6 (280) | 2e-4 (1156) | 0.002 (6460) | 0.002 (7233) |
| 0, 5 | `1e-5` | 6e-5 (216) | 4e-4 (588) | 0.021 (9994) | not reached |
| 1, 5 | `1e-3` | 0.16 (88) | 0.60 (88) | 1.0 (88) | not reached |
| 1, 5 | `1e-4` | 0.012 (2096) | 0.17 (3112) | not reached | not reached |
| 1, 5 | `1e-5` | 6e-4 (15832) | not reached | not reached | not reached |

At `l_max = 0` and `N_r = 2`, an error of a few percent at `T = 1` is obtained only if about 90 percent
of all `8192` monomials are stored. At the settled size, the evolution to `T = 1` requires 200 steps,
and the error exceeds 10 percent after 4 steps with `delta = 1e-4`. An accurate correlator at
`T = 1` is therefore not expected at the settled size with any number of rows that can be stored.
This is an extrapolation from the small sizes and the first steps, and it was not measured directly.

**Other parameters.**

- At `l_max = 0`, `N_r = 2`, and `T = 1`, the caps `k_max = 4` and `k_max = 6` without a cutoff have
  errors larger than 2. With `delta = 1e-4` at `N_r = 3`, the cap `k_max = 6` increases the error at
  `t = 0.2` from 0.25 to 0.59.
- The error depends mainly on `delta/dt`. For `delta/dt = 0.02` the largest error is 0.82, 0.78, and
  0.75 for `dt = 0.01`, `0.005`, and `0.0025`. At fixed `delta = 1e-4` it is 0.34, 0.78, and 2.3.
  Therefore, a smaller `dt` requires a proportionally smaller `delta`.
- The truncation once per factor has a smaller error than the truncation after every rotation (0.44
  against 0.78 for `delta = 1e-4`). However, the factor with all density terms contains many
  rotations, and the number of rows grows within it. At `l_max = 1` and `N_r = 1` this exceeds
  `4e5` rows in the first step for `delta = 1e-4`.
- The removed weight `sum |o|^2` does not indicate the error. It is 0.003 for an error of 0.78.

**Rows that are touched by a rotation.** The fractions are averages over the rotations of one step at
the last time measured for each size.

| | `l_max = 0`, `N_r = 3`, `t = 0.4` | `l_max = 1`, `N_r = 1`, `t = 0.05` | `l_max = 1`, `N_r = 5`, `t = 0.01` |
|---|---|---|---|
| rows that anticommute | 0.43 | 0.42 | 0.09 |
| rows that share an index | 0.65 | 0.66 | 0.16 |
| rows on the same radii | 0.93 | 1.0 | 0.47 |
| rotations that change no row | 0 | 0 | 0.008 |
| rotations skipped by the occupancy mask | 0 | 0 | 0.005 |

**Recommendation for the fast engine.** The occupancy mask skips almost no rotation after the first
step. A list of rows per radius reduces the scan by a factor of about 2 and a list per mode by a factor
of about 6 at `N_r = 5`, and both factors are expected to decrease as the monomials become longer. The
in-place update with a full scan is the simplest structure, and lists per mode can be added
later. A bit mask with 3 words is sufficient at the settled size with `l_max = 1` (6 words for
`l_max = 2`). None of these choices changes the number of rows, which is the limitation.

**Recommendation for the order of the stages.** Stage 5 should be done before Stage 4. The correlator
is a vacuum matrix element, and in the Majorana basis it is a sum over many monomials with
cancellations, since `n = (1 + i gamma gamma')/2` has terms of equal size. In the basis
`{1, c, c^dag, c^dag c}` only the products of two annihilation operators contribute to the
correlator. The factors conserve the particle number and give zero on the vacuum, so the
coefficients of these products evolve among themselves. Therefore, for `A = 2` the cutoff at two
modes should be exact and should reproduce the pair evolution with 3160 terms at the settled size.
Anthony chose this order on 2026-12-22. The argument was confirmed in Stage 5.

## Stage 4. Fast engine (branch `stage-4-numba-engine`, after Stage 5)

The list below is the original plan for Majorana monomials. The changes are given in "Results of
Stage 4".

- `prop_numba/` with the parts of `PROPAGATION_OPTIMIZATIONS.md`, Section 2, that apply to the
  settled structure (in-place update of pairs, partitioned hash index with tags, row storage and
  compaction, truncation at the append, records, kernel rules of Section 2.7, a serial path for
  small sets of rows).
- Tests.
  - Agreement with the dictionary engine to rounding at equal `delta` and `k_max`.
  - Agreement with the exact reference without truncation.
  - Independence of the number of threads (`1e-12`).
  - The row budget exception, and scripts that resume from their results file.
- Report. Rows per second and thread, and memory per row.

## Stage 5. Second operator basis (branch `stage-5-opbasis`, before Stage 4)

- The action of one particle-number-conserving Trotter factor on a product of
  `{1, c, c^dag, c^dag c}` is derived and added to the note as an appendix before it is coded.
- `prop_opbasis.py` as a dictionary engine with the cutoff `delta` and a maximum number of modes
  that carry an operator other than the identity, with the same records.
- Tests. Agreement with the exact reference without truncation, and agreement with the Majorana
  engine after the change of basis of Eq. (secondbasis) at a small size.
- Comparison of the two bases at an equal number of stored terms.

## Results of Stage 5

The derivation is in Appendix A of the note, the engine is `rlm3d/prop_opbasis.py`, and the
measurements are in `data/stage5_error.csv` (`scripts/measure_opbasis.py`). The parameters and the
normalization are those of Stage 3. The cutoff `w_max` is the maximum number of modes with an operator
other than the identity.

**The cutoff `w_max` is exact.** Every factor conserves the particle number and leaves the vacuum
invariant. Therefore, the coefficients of the products of `A` annihilation operators evolve among
themselves, and only these products contribute to the vacuum correlator of `A` nucleons. For
`w_max = A` the correlator is exact, for `w_max > A` it is the same with more stored products, and for
`w_max < A` the interpolating operator itself is removed. This corrects the expectation of Stage 3
that a value `w_max < A` provides a test of the truncation for `A > 2`. The cutoff `delta` is the only
truncation that changes the correlator, and its error does not depend on `w_max`.

**Comparison with the Majorana basis.** The channel is 3S1 with `dt = 0.005 MeV^-1`, and the truncation
follows every rotation or fermion term. The largest error up to `t` and the number of stored terms at
`t` are listed.

| size | basis | cutoffs | `t` | error | terms |
|---|---|---|---|---|---|
| `l_max = 1`, `N_r = 5` | Majorana | `delta = 1e-3` | 0.5 | 1.0 | 112 |
| `l_max = 1`, `N_r = 5` | Majorana | `delta = 1e-4` | 0.02 | 0.17 | 3112 |
| `l_max = 1`, `N_r = 5` | products | `w_max = 2` | 1 | 2e-16 | 100 |
| `l_max = 1`, `N_r = 5` | products | `w_max = 2`, `delta = 1e-4` | 1 | 0.003 | 100 |
| `l_max = 1`, `N_r = 5` | products | `w_max = 2`, `delta = 1e-3` | 1 | 0.056 | 100 |
| `l_max = 0`, `N_r = 2` | Majorana | none | 1 | 4e-14 | 8192 |
| `l_max = 0`, `N_r = 2` | products | none | 0.1 | 2e-16 | 768 |
| `l_max = 0`, `N_r = 2` | products | `w_max = 2` | 1 | 2e-16 | 4 |

The run without cutoff at the settled size takes 43 seconds with the dictionary engine for 3S1 and
100 seconds for 1S0, which has 200 terms. The number of terms is smaller than the 3160 pair states
because of the conserved quantum numbers.

**Consequence.** With `w_max = A` the propagation is the Schrodinger evolution of `<0| O` in the space
of `A` nucleons, which is the exact reference of Stage 2 for `A = 2`. For `A > 2` it is the sparse
Fock-space evolution with amplitude truncation that `CLAUDE.md` names as the method for the
comparison. The number of states without the use of symmetries is as follows.

| | `l_max = 1`, `N_r = 5` | `l_max = 2`, `N_r = 5` |
|---|---|---|
| modes | 80 | 180 |
| `A = 2` | 3160 | 16110 |
| `A = 3` | 82160 | 955860 |
| `A = 4` | 1581580 | 42296805 |

**Recommendation.** The fast engine of Stage 4 should be written for the basis
`{1, c, c^dag, c^dag c}` with `w_max = A` and not for Majorana monomials. The Majorana dictionary
engine is sufficient to document the failure of the truncation at small sizes. This changes the
method of goal 5 in `CLAUDE.md`. Anthony accepted it on 2026-12-22. A correlator in a state other than
the vacuum was not studied, and the argument above does not apply to it.

## Results of Stage 4

The engine is `rlm3d/prop_numba.py`, and the measurements are in `data/stage4_error.csv` and
`data/stage4_speed.csv` (`scripts/measure_fast.py`).

**Structure.** The amplitudes of all states of `A` nucleons in one sector `(M_L, 2 S_z, 2 T_z)` are
stored in an array. The pairs of states coupled by each fermion term are determined once, and a step
applies the rotations in order. The hash index, the row storage, and the compaction of
`PROPAGATION_OPTIMIZATIONS.md` are not needed, since the set of states is fixed. The adjacent diagonal
terms are combined into one vector of phases. The engine applies to any `A` for which a state fits
into 63 bits. The kernels use one thread, because the pairs of one term are few at the sizes below.
Therefore, the test of the number of threads does not apply, and different channels and parameters
are run as separate processes.

**Tests.** The Hamiltonian, the Trotter step, and the correlators agree with the full Fock space for
`A = 1` to `5` on 8 modes. The engine agrees with the pair evolution of Stage 2 to `1e-11` up to
`l_max = 2`, and with the dictionary engine of Stage 5 to `1e-12` at equal `delta`. The removed weight
agrees with a direct evolution of the pair amplitudes with the same cutoff. It is smaller than the
weight reported by the dictionary engine, which also counts products on more than two modes. For
`A = 3` at `l_max = 1` the Trotter error decreases with the square of `dt`.

**Error for two nucleons.** The largest error of the correlator up to `T = 1` with `dt = 0.005` and
`N_r = 5` is listed, with `C(0) = 1`.

| `delta` | `l_max = 1`, 3S1 | `l_max = 1`, 1S0 | `l_max = 2`, 3S1 | `l_max = 2`, 1S0 |
|---|---|---|---|---|
| 0 | 3e-15 | 2e-15 | 3e-15 | 2e-15 |
| `1e-5` | 4e-5 | 1e-4 | 1e-4 | 4e-4 |
| `1e-4` | 0.003 | 0.005 | 0.004 | 0.010 |
| `1e-3` | 0.056 | 0.12 | 0.077 | 0.16 |
| `1e-2` | 1.0 | 1.1 | 0.90 | 0.80 |

At errors below one percent, the cutoff removes at most about 10 percent of the reached states, and
it does not reduce the time. Therefore, `delta = 0` is recommended.

**Cost.** One thread is used. The run of 200 steps at the settled size takes 0.002 seconds for 3S1,
compared with 43 seconds with the dictionary engine.

| `A` | `l_max` | `N_r` | states | rotations per step | memory (MB) | preparation (s) | time per step (s) |
|---|---|---|---|---|---|---|---|
| 2 | 2 | 5 | 475 | 3610 | 0.3 | 0.8 | 5e-5 |
| 3 | 1 | 5 | 3700 | 32560 | 0.5 | 0.2 | 2e-4 |
| 3 | 2 | 5 | 26275 | 461980 | 5.5 | 0.9 | 0.003 |
| 3 | 2 | 10 | 210850 | 3403110 | 36 | 3.0 | 0.025 |
| 3 | 3 | 5 | 108400 | 3203080 | 30 | 11 | 0.027 |
| 4 | 1 | 5 | 63950 | 875230 | 10 | 0.4 | 0.007 |
| 4 | 2 | 5 | 1025675 | 31122550 | 234 | 9 | 0.46 |

The rate is `7e7` to `2e8` rotations per second for `A >= 3`. The preparation includes the
construction of the terms of the Hamiltonian in Python, which takes most of the time at
`l_max = 3` and limits larger values of `l_max`. The runs with `A > 2` measure the cost only. They use
the couplings tuned for two nucleons without a three-body interaction, and leading order pionless EFT
requires one for `A >= 3`.

**Consequence for Stage 6.** The scans of `delta` and `k_max` are not needed for the results with the
fast engine, and the remaining errors are those of `dt`, `T`, `a`, `l_max`, `omega`, and the wall. The
scans of the Majorana propagation are those of Stage 3.

## Stage 6. First milestone (branch `stage-6-milestone`)

- Scans of `delta`, `k_max`, and `dt` together, with the row budget, for both channels.
- `omega = 0` with the analytic center-of-mass factor against the penalty, and the dependence of
  `p cot(delta)` on `omega`.
- Removal of the center-of-mass energy by `3 omega/2` and by a separate correlator.
- Off-diagonal correlators between the `0s` and `1s` sources.
- Dependence on `l_max`.
- Every figure shows the exact reference, and every data file carries the truncation record. A
  results note is written in `writeup/`.

## Results of Stage 6

The results are in `writeup/milestone_note.tex`, the figures in `figures/`, and the data in
`data/stage6_*.csv` and `data/correlator_*_fast.npz` (`scripts/milestone.py`). The phase shifts are
obtained with the exact reference, and the fast engine is compared with the reference at
`l_max <= 3`. The scans of `delta` and `k_max` were not repeated, since the fast engine is used with
`delta = 0`.

- Phase shifts. With `a = 1 fm`, `l_max = 16`, `omega = 4 MeV`, `epsilon = 2 MeV`, and a wall at 24 fm,
  `p cot(delta)` differs from `-1/a_s` by at most 0.006 fm^-1 for `E <= 10 MeV` in both channels, and by
  about 0.025 fm^-1 between 15 and 20 MeV. The coupling is tuned to `a_s`, so this tests the independence
  of the energy.
- Systematic changes. The deviation is 0.13 fm^-1 at `l_max = 2` and below 0.01 fm^-1 for
  `l_max >= 12`. With `a = 0.75 fm` it is 0.013, and with `omega = 2` and `8 MeV` it is 0.018 and 0.023.
  Therefore, part of the agreement at the reference point is a cancellation, and the uncertainty is
  about 0.02 fm^-1.
- Estimator. The earlier form with `Re T^-1` deviates by up to 0.13 fm^-1 at `epsilon = 2 MeV`,
  because the momentum at `E + i epsilon` is complex. The form
  `-(4 pi/m) T^-1 + i sqrt(m (E + i epsilon))` does not contain this shift and was used. It was
  confirmed by Anthony on 2026-12-22 and is the settled form.
- Center-of-mass energy. The correlator of one nucleon in the penalty gives 5.94 MeV in place of 6 MeV
  at `a = 1 fm` and changes `p cot(delta)` by at most 0.002 fm^-1. The splitting of the `0s` and `1s`
  bound states gives 4.95 MeV and has a large lattice error (3.60 MeV at `a = 2 fm`, 5.28 MeV at
  `a = 0.75 fm`). The subtraction of `3 omega/2` is sufficient. `CLAUDE.md` does not define the
  separate correlator, and these two were chosen by the session.
- `omega = 0`. The correlator divided by the analytic factor agrees with the penalty within
  0.023 fm^-1 for `epsilon = 4 MeV` and `T = 1 MeV^-1`. For `epsilon = 2 MeV` and `T = 2 MeV^-1` the
  difference is 0.11 fm^-1 in 3S1, and the penalty is more accurate.
- Mixing. The ratio of the `1s`-`0s` amplitude to the `0s` amplitude has a maximum of 0.23 in 3S1 and
  0.14 in 1S0, and it decreases with `l_max` and `a`.
- Fast engine. With `dt = 0.0025` and `T = 2 MeV^-1` the amplitudes agree with the reference within 0.3
  percent at `a = 2 fm`, `l_max = 2` and within 3 percent at `a = 1 fm`, `l_max = 2`. The difference
  is mainly the Trotter error.

The settled numbers `dt = 0.005` and `T = 1` give errors of the amplitude up to 3 percent at
`a = 2 fm`, `l_max <= 2` and 12 percent at `a = 1 fm`. A smaller `dt` is required at a smaller `a`.

## One pion exchange (Stages 7 to 9, planned on 2026-12-22)

The potential, the regulator, and the constants are settled in `CLAUDE.md`. One pion exchange is part
of the Hamiltonian and is therefore iterated to all orders, and `C_S(r_n)` and `C_T(r_n)` are tuned
again. The points below were agreed with Anthony before Stage 7.

- The estimator of the first milestone does not apply. The source creates the pair at one point and
  contains only the vertex of the contact interaction. With `V = C + V_pi` the amplitude is
  `T = <phi|V|phi> + <phi|V G V|phi>`, which requires sources with a finite relative separation. The
  RESOS papers do not give an explicit estimator for a general process (it is sketched in the letter),
  so the form is derived in Stage 7.
- `p cot(delta)` is not constant. The target is the solution of the Schrodinger equation in the
  continuum for the relative motion with the same regulated potential and a short-range term fitted
  to the same `a_s`. The agreement is expected up to the effects of the regulator.
- Tuning. The tuning energy remains `E = -5 MeV`, and the target amplitude at this energy is taken
  from the continuum solution in both channels. The energy of the deuteron is then a prediction.
- Order. 1S0 is done first, since the tensor force vanishes for `S = 0` and the reference basis with
  total orbital angular momentum zero remains sufficient. 3S1 follows with the coupling to 3D1.
- The lattice spacing `a = 1 fm` is not small compared with `R_0` (1.0 to 1.2 fm) and with the range
  `1/m_pi = 1.4 fm`. Values between 0.5 and 0.75 fm are expected to be required, and this is
  determined with the exact reference in Stage 7.

### Stage 7. One pion exchange in the exact reference, and the estimator (branch `stage-7-ope-reference`)

- `ope.py`. The Legendre coefficients `w^Y` and `w^T` of Eq. (wlambda) of the note, with the
  substitution `z = 1 - 2 x^2` at equal radii, and the matrix `V^{nn'}` of Eq. (Vope), taken from
  `writeup/check_matrix_elements.py`. Tests against quadrature, of Hermiticity, and of the conservation
  of the total angular momentum.
- `exact_ope.py`. The reference basis with one pion exchange. For 1S0 the central part is added in the
  basis of total orbital angular momentum zero. For 3S1 the basis has `J = 1` with total orbital
  angular momentum 0, 1, and 2 (the value 1 was added in Stage 7). Both are compared with the basis of all two-nucleon states built from the
  fermion terms at a small size (`1e-11`).
- `continuum.py`. The radial equation of the relative motion in the continuum (1S0, and 3S1 coupled to
  3D1) with the regulated potential and a short-range term, which gives the target phase shifts, the
  mixing angle, and the energy of the deuteron.
- Estimator. Two candidates are derived and evaluated on the exact reference. The first uses sources
  weighted with the full potential at several relative separations, which is the generalization of
  the present formula. The second uses the source at one point, which gives the short-range part of
  the amplitude, and requires the phase shift of one pion exchange alone from another calculation.
- Tuning of `C_ch(r_n)` with one pion exchange.
- Scans of `a`, `l_max`, `R_0`, `omega`, `epsilon`, and the wall with the reference only.
- The session ends with the proposed estimator, tuning, and numerical parameters. Anthony settles
  them, and they are recorded in `CLAUDE.md`.

### Results of Stage 7

The derivations are in `writeup/ope_estimator_note.tex`, the scans in `data/stage7_ope_*.csv`
(`scripts/scan_ope.py`), and the figure in `figures/ope_phase_shift_and_deuteron_l12_om4_R1.2.pdf`. No
operator is truncated, and the evolution time is infinite.

**Exact reference.** The reference agrees with the Hamiltonian built from the fermion terms within `1e-11`
for the correlator (`l_max = 1, 2`). In 3S1 the total orbital angular momentum 1 is required in addition to 0
and 2, since the tensor force in the truncated basis couples to it.

**Continuum.** The contact interaction has zero range, and its divergence is removed with `a_s`. The solution
was compared with a Gaussian contact interaction of range 0.2 and 0.1 fm, whose phase shifts approach it
linearly in the range. The energy of the deuteron is -1.94, -2.00, and -2.06 MeV for `R_0 = 1.2`, 1.1, and
1.0 fm. For `R_0` below a value between 1.1 and 1.15 fm, one pion exchange alone has a bound state in 3S1 (at
-0.60 MeV for `R_0 = 1.0 fm`), and the contact interaction is then repulsive in the limit of zero range.

**Tuning.** The left-hand cut of one pion exchange starts at `-m_pi^2/(4 m) = -5.07 MeV`. The amplitude at
the momentum of the energy is therefore not usable at the tuning energy of -5 MeV. Two conditions at the same
energy were tested, `tau` (amplitude of the point source) and `forward` (amplitude between states with zero
momentum). Both use the continuum solution as the target.

**Results in 3S1** at `l_max = 12`, `omega = 4 MeV`, `epsilon = 2 MeV`, `R_0 = 1.2 fm`, and a wall at 24 fm.
The deviation is the largest one of the S wave element of `p K^-1` from the continuum for `E <= 10 MeV`, in
fm^-1. The energy of the deuteron in the continuum is -1.940 MeV.

| `a` (fm) | tuning | deuteron (MeV) | deviation, full | deviation, point |
|---|---|---|---|---|
| 1.0 | forward | -2.179 | 0.072 | 0.134 |
| 0.75 | forward | -2.056 | 0.038 | 0.070 |
| 0.6 | forward | -2.002 | 0.029 | 0.042 |
| 0.5 | forward | -1.976 | 0.025 | 0.029 |
| 1.0 | tau | -3.044 | 0.047 | 0.110 |
| 0.75 | tau | -2.423 | 0.022 | 0.056 |
| 0.6 | tau | -2.189 | 0.019 | 0.033 |
| 0.5 | tau | -2.083 | 0.019 | 0.023 |

- With `forward` the largest deviation occurs at 10 MeV. For `E <= 5 MeV` the full estimator deviates by at
  most 0.003 fm^-1 at `a = 0.6 fm`, and the phase shift at 5 MeV is 107.2 degrees (107.3 in the continuum). With
  `tau` it deviates by up to 0.010 fm^-1 in this range. At 10 MeV `tau` is closer.
- The phase shift of 3D1 agrees within 0.1 degrees and the mixing angle within 0.4 degrees up to 20 MeV
  at `a = 0.6 fm` with the full estimator and `forward`.
- `l_max`. At `a = 0.6 fm` the deviation is 0.037, 0.040, 0.029, 0.023, and 0.021 for `l_max = 4`, 8, 12, 16,
  and 20.
- `omega`. The deviation is 0.046, 0.029, and 0.010 for 2, 4, and 8 MeV. A possible reason for the
  deviation at 10 MeV is the coupling to excited states of the center of mass, which start at
  `2 omega = 8 MeV` for `omega = 4 MeV`. This was not tested separately.
- `epsilon`. At 1 MeV the deviation is 0.107, since the levels in the finite volume are resolved. At
  4 MeV it is 0.021, but the extrapolation to `epsilon = 0` changes 1S0 by 0.014 at 1 MeV.

**Results in 1S0.** Both estimators and both conditions are nearly equal. At `a = 0.6 fm` the deviation is
0.022 for `l_max = 12` and 0.013 for `l_max = 20`. At fixed `l_max = 12` it increases from 0.007 to 0.025
between `a = 1` and 0.5 fm. Therefore, the value at `a = 1 fm` is a cancellation, and `l_max` has to be
increased when `a` is decreased.

**Proposal (accepted on 2026-12-22).** The full estimator with four momenta, the condition `forward`, `R_0 = 1.2 fm`, `a = 0.6 fm`,
`l_max = 16`, `omega = 4 MeV`, `epsilon = 2 MeV`, and a wall at 24 fm for the reference. The full
estimator requires one source for each momentum and partial wave in addition to the point source, which are
9 correlators for 3S1 and 5 for 1S0. The size of the test of the propagation in Stage 8 is smaller and is
to be chosen from the counts of rotations.

### Stage 8. Propagation with one pion exchange (branch `stage-8-ope-propagation`)

- `hamiltonian.py` and `trotter.py`. The fermion terms of one pion exchange in the factors of `H_2`,
  and the counts of factors and rotations (`scripts/count_rotations.py`).
- `sources.py`. The sources of the estimator settled in Stage 7.
- `prop_numba.py`. Sectors of the total `J_z` in place of `L_z` and `S_z`.
- Tests. Agreement with the exact reference of Stage 7 at a small size without truncation (`1e-11`
  for the same Trotter circuit), and the convergence of the Trotter error as `dt^2`.
- Measurement of the Trotter error and of the cost as functions of `a`, `l_max`, and `dt`.

### Results of Stage 8

The measurements are in `data/stage8_ope_error.csv` and `data/stage8_ope_cost.csv`
(`scripts/measure_ope.py`), the counts in `data/rotation_counts_ope.csv`, and the correlators of one size in
`data/correlator_*_fast_R1.2.npz`. No operator is truncated (`delta = 0`).

**Counts.** The number of quartic rotations in one application of `H_2` with contact, penalty, and one pion
exchange (grouped form) is listed. The grouped form of Stage 1 applies without a change, and the number of
rotations is equal to the number of merged monomials.

| `l_max` | block | fermion terms | grouped factors | rotations | rotations without one pion exchange |
|---|---|---|---|---|---|
| 0 | one radius | 7 | 2 | 14 | 14 |
| 0 | pair of radii | 26 | 11 | 96 | 0 |
| 1 | one radius | 388 | 199 | 1,768 | 868 |
| 1 | pair of radii | 1,580 | 1,125 | 9,248 | 576 |
| 2 | one radius | 6,135 | 4,308 | 36,110 | 14,494 |
| 2 | pair of radii | 25,374 | 21,255 | 170,240 | 9,216 |

**Engine.** The tensor force conserves only `J_z`, so the sectors are `(2 J_z, 2 T_z)`. The 3S1 source with
`S_z = 1` is in the sector `J_z = 1`. The sources of the full estimator are taken from the vectors of the
exact reference (`CoupledBasis.mode_source`).

**Tests.** The engine agrees with the evolution of all two-nucleon states with the same Trotter circuit
within `1e-11` for `l_max = 1` and 2. The sources and the Hamiltonian agree with the exact reference of Stage 7
within `1e-11`. The Trotter error decreases with the square of `dt`.

**Error.** All correlators between the 5 (1S0) and 9 (3S1) sources were propagated up to `T = 2 MeV^-1` with
`epsilon = 4 MeV`. The table gives the largest error of a correlator relative to the norms of its sources, the
largest relative error of the amplitude, and the largest error of the S wave element of `p K^-1` in fm^-1 from
the Trotter step, for 3S1 and energies up to 20 MeV. The reference is exact in the same basis. In the
last column the element is extrapolated to `dt = 0` from `dt = 0.0025` and `0.00125 MeV^-1`.

| `a` (fm) | `N_r` | `l_max` | `dt` | correlator | amplitude | `p K^-1` | extrapolated |
|---|---|---|---|---|---|---|---|
| 2 | 5 | 1 | 0.0025 | 0.003 | 0.0013 | 0.0006 | |
| 2 | 5 | 1 | 0.00125 | 0.0007 | 0.0006 | 0.0001 | 0.00001 |
| 2 | 5 | 2 | 0.0025 | 0.014 | 0.0039 | 0.0045 | |
| 1 | 10 | 1 | 0.0025 | 0.041 | 0.0075 | 0.0038 | |
| 1 | 10 | 1 | 0.00125 | 0.010 | 0.0020 | 0.0009 | 0.00002 |
| 1 | 10 | 2 | 0.0025 | 0.084 | 0.024 | 0.0096 | |
| 1 | 10 | 2 | 0.00125 | 0.021 | 0.0061 | 0.0024 | 0.00009 |
| 0.6 | 16 | 1 | 0.0025 | 0.117 | 0.023 | 0.015 | |
| 0.6 | 16 | 1 | 0.00125 | 0.030 | 0.0058 | 0.0038 | 0.00016 |

The error increases with `1/a` and `l_max`, and it is smaller in 1S0. The finite time contributes at most 0.0005 to
the relative error of the amplitude at `T = 2`, and about 0.01 to 0.03 at `T = 1`. Therefore, `T = 2` is required.
The settled `dt = 0.005` gives an error of the amplitude of 0.03 at `a = 1 fm` and `l_max = 1`.

**Cost.** One thread is used. The runs for `A > 2` do not contain a three-body interaction and measure the
cost only. The step times were measured while other processes were running.

| `A` | `l_max` | `N_r` | states | rotations per step | peak memory (MB) | preparation (s) | time per step (s) |
|---|---|---|---|---|---|---|---|
| 2 | 1 | 5 | 375 | 6,089 | 190 | 0.4 | 7e-5 |
| 2 | 2 | 5 | 1,525 | 87,520 | 364 | 6.5 | 8e-4 |
| 2 | 2 | 10 | 6,100 | 371,490 | 908 | 27 | 0.004 |
| 3 | 1 | 5 | 7,725 | 314,395 | 195 | 0.8 | 0.003 |
| 3 | 2 | 5 | 63,025 | 8,593,195 | 449 | 6.6 | 0.04 |
| 4 | 1 | 3 | 17,514 | 1,160,085 | 195 | 0.3 | 0.005 |

For two nucleons the preparation takes most of the time and limits the size. At `l_max = 3` with 3 radii it
takes 30 s. The size of the accurate reference (`a = 0.6 fm`, `l_max = 16`) is not reached by the engine.
Therefore, the phase shifts in Stage 9 are obtained with the exact reference.

**Proposal for Stage 9 (accepted on 2026-12-22).** `T = 2 MeV^-1`, `epsilon = 4 MeV`, `dt = 0.0025` and `0.00125 MeV^-1` with the
extrapolation in `dt^2`, and `a = 1 fm`, `N_r = 10`, `l_max = 2` as the largest size for the comparison of the
engine with the reference.

### Stage 9. Results with one pion exchange (branch `stage-9-ope-results`)

- The phase shifts of 1S0 and 3S1, the mixing angle, the phase shift of 3D1, and the energy of the
  deuteron, compared with the continuum solution, with the dependence on `a`, `l_max`, `R_0`, and
  `omega`.
- The comparison of the fast engine with the exact reference at the sizes it reaches.
- Every figure shows the exact reference, and a results note is written in `writeup/`.

### Results of Stage 9

The results are in `writeup/ope_results_note.tex`, the data in `data/stage9_ope_*.csv`
(`scripts/ope_results.py`), and the figures are drawn with `scripts/plot_ope_results.py`. The deviations are
those of the S wave element of `p K^-1` from the continuum at `E + i epsilon`, in fm^-1. No operator is truncated.

- At the settled parameters the phase shifts of 1S0 and 3S1 agree with the continuum within 3 degrees for
  `E <= 10 MeV`, 3D1 within 0.04 degrees, and the mixing angle within 0.2 degrees. The energy of the deuteron is
  -1.992 MeV (-1.940 in the continuum).
- Excited states of the center of mass (`rlm3d/cm_mixing.py`). In 3S1 the source is coupled to the `0d`
  state with up to 0.47 times the elastic amplitude below 10 MeV. If the states `1s` and `0d` are included in
  the matrix of amplitudes (estimator `coupled`), the largest deviation decreases from 0.020 to 0.007 for
  `E <= 5 MeV` and from 0.028 to 0.016 for `E <= 10 MeV`. This confirms a large part of the reason proposed in
  Stage 7. The use of `K` in place of `K^-1` does not give this reduction above `2 omega`, so the result depends on
  the form of the estimator. At 5 MeV the extrapolated 3S1 phase shift is closer to the continuum without the
  excited states (107.1 and 106.5 degrees, compared with 107.3).
- In 1S0 this mixing is small, and it is not the reason for the deviation.
- Wall. For `E <= 20 MeV` the deviation in 1S0 is 0.046, 0.027, and 0.026 for a wall at 24, 36, and 48 fm.
  With a wall at 36 fm the largest deviation of the phase shifts between 10 and 20 MeV decreases from 3.2 to
  1.5 degrees in 1S0 and from 3.9 to 2.0 degrees in 3S1 (`coupled`).
- Fast engine at `a = 1 fm`, `N_r = 10`, and `l_max = 2`. The largest error of `p K^-1` for `E <= 20 MeV` is 0.010
  and 0.0024 for `dt = 0.0025` and `0.00125`, and 0.0003 after the extrapolation.

**Decisions (2026-12-22).** The estimator `coupled` is used for 3S1 (32 sources in place of 9), and the estimator
with the `0s` state alone is reported as a check. The wall is at 36 fm for energies above 10 MeV.

## Three nucleons (Stages 10 to 13, planned on 2026-12-23)

Two problems are studied with the contact interaction of leading order pionless EFT. The first is the triton
with a three-body contact interaction, and the second is neutron-deuteron scattering. One pion exchange
follows afterwards and is not part of these stages.

### Exploratory calculations

The numbers in this section were obtained with short scripts that are not in the repository. They determine the
order of the stages, and they are computed again with tested code in Stage 10.

**Continuum.** The Skorniakov-Ter-Martirosian (STM) equation was solved for `a_s = -23.7 fm` in 1S0 and two
choices of the interaction in 3S1. The three-body interaction was fitted to the energy of the triton,
-8.482 MeV. The scattering lengths of the neutron and the deuteron are listed in fm.

| input in 3S1 | deuteron (MeV) | quartet (spin 3/2) | doublet (spin 1/2) |
|---|---|---|---|
| `a_t = 5.42 fm` (settled) | -1.41 | 6.39 | -2.59 |
| pole at -2.22 MeV (`a_t = 4.32 fm`) | -2.22 | 5.09 | 0.40 |

The ratio of the quartet scattering length to `a_t` is 1.179, which is the known value for zero range. The
doublet value changes by 0.01 fm between a cutoff of 4 and 20 fm^-1. Its sign depends on the input in 3S1. The measured
values are about 6.35 fm and 0.65 fm (a reference is needed). Therefore, the input in 3S1 has to be settled again
before the doublet channel is computed.

**Lattice.** The lowest level of three nucleons was computed with the Hamiltonian of the fast engine, the tuned
`C_S(r_n)` and `C_T(r_n)`, and a three-body contact interaction with a constant `D` that was tuned to
-8.482 MeV. The ratio in the last column is the expectation value of the center-of-mass penalty divided by
`3 omega/4`, which is 1 if the center of mass is in its ground state.

| `a` (fm) | `N_r` | `l_max` | `omega` (MeV) | states | energy for `D = 0` (MeV) | `D` (MeV fm^6) | ratio |
|---|---|---|---|---|---|---|---|
| 2 | 4 | 1 | 4 | 1,888 | -9.70 | 1891 | 0.56 |
| 2 | 4 | 2 | 4 | 13,432 | -14.16 | 2252 | 0.64 |
| 2 | 4 | 3 | 4 | 55,456 | -18.75 | 1628 | 0.68 |
| 2 | 4 | 3 | 8 | 55,456 | -16.55 | 1319 | 1.23 |
| 1.5 | 5 | 1 | 4 | 3,700 | -15.67 | 2213 | 0.38 |
| 1.5 | 5 | 2 | 4 | 26,275 | -23.64 | 1211 | 0.47 |
| 1.5 | 5 | 3 | 4 | 108,400 | -31.92 | 776 | 0.66 |
| 1.5 | 5 | 3 | 8 | 108,400 | -29.49 | 718 | 0.81 |
| 1 | 7 | 1 | 4 | 10,192 | -31.65 | 777 | 0.37 |
| 1 | 7 | 2 | 4 | 72,226 | -49.60 | 460 | 0.65 |

- Without the three-body interaction the energy depends strongly on `a` and `l_max`, as expected at leading order.
- The triton is small. For `D = 0` the energy changes by at most 0.02 MeV if the wall is moved from about 8 to 10 fm.
- For `l_max <= 3` the center of mass is not in its ground state. The ratio differs from 1 by 19 to 63 percent,
  and the first excited level is between 0.7 and 2.2 `omega` in place of `omega`. Agreement of the energy with -8.482 MeV after the tuning of
  `D` is therefore not a test of the calculation. Values of `l_max` above 3 are required.

**Size of an exact reference.** With total orbital angular momentum zero, even parity, and fixed spin and
isospin, the number of states is estimated as `N_r^3/6` times the number of allowed `(l_1, l_2, l_3)` times 2
(quartet) or 4 (doublet).

| `l_max` | `(l_1, l_2, l_3)` | doublet, `N_r = 10` | quartet, `N_r = 20` | quartet, `N_r = 40` |
|---|---|---|---|---|
| 4 | 42 | 3e4 | 1e5 | 9e5 |
| 8 | 215 | 1e5 | 6e5 | 5e6 |
| 12 | 616 | 4e5 | 2e6 | 1e7 |
| 16 | 1,341 | 9e5 | 4e6 | 3e7 |

The triton is feasible at `l_max = 8` to 16. For scattering, sizes up to about `N_r = 20` and `l_max = 12` should be
feasible if the Hamiltonian is applied without storing its matrix. This has not been tested.

### Decisions for three nucleons (2026-12-23, with Anthony)

1. Input in 3S1. The coupling is fitted to the pole of the deuteron at -2.22 MeV in Stages 10 to 13. The results
   for two nucleons keep `a_t = 5.42 fm`.
2. Form of the three-body coupling. A constant `D` and a profile `D(r_n)` are both tested in Stage 10.
3. Order in Stage 12. The quartet channel is done before the doublet channel.
4. Estimator with a bound state. RESOS obtains the amplitude with LSZ reduction. Therefore, an interpolating
   operator with the quantum numbers of the neutron and the deuteron is used, and the exact state of the
   deuteron is not required in the source. This replaces the source `(H - E_k)|psi_k>` that was proposed first, which is
   kept as a check.

### Stage 10. Triton in an exact reference (branch `stage-10-triton-reference`)

- `three_body_continuum.py`. The STM equation for the bound states and for the scattering of the neutron and
  the deuteron in both channels at complex energy, with the three-body interaction. Tests with the ratio 1.179,
  the scale factor 22.7 of the binding momenta in the unitary limit, and the independence from the cutoff.
- `exact3b.py`. The basis `|(n_1 l_1, n_2 l_2, n_3 l_3) Lambda = 0; S, T>` with the antisymmetry of three
  nucleons, and the Hamiltonian as an operator without a stored matrix. The three-body contact interaction is
  `D(r)` times the projector on three nucleons at one point with `S = T = 1/2`.
- Tests against the Hamiltonian of the fast engine in the full `M_L = 0` sector for `l_max <= 2` (`1e-10`).
- Tuning of `D` to -8.482 MeV, with a constant and with a profile.
- Scans of `a`, `l_max`, `omega`, and the wall. The quantities that are not fitted are the ratio of the penalty to
  `3 omega/4`, the splitting to the state with the center of mass in `1s` (`2 omega`), and the radius of the
  triton, which is compared with the solution in the continuum.
- The session ends with the proposed form of `D`, the parameters, and the smallest `l_max` for which the center
  of mass is in its ground state within 5 percent. If this is not reached for `l_max <= 16`, the later stages
  are planned again.

### Results of Stage 10

**Correction (Stage 11).** The values of `D(r_n)` with a profile in this section were computed with a wrong weight of the point states and are replaced by the section "Correction of the three-body tuning". The results for a constant `D` and the tests are not changed.

The data are in `data/stage10_triton.csv` (`scripts/scan_triton.py`) and `data/stage10_cutoff.csv`
(`scripts/scan_three_body_cutoff.py`). The form `raw` in the first file uses the condition for `D(r_n)` at all
radii, and `profile` uses it where `D` is positive and then multiplies the profile by one number to obtain -8.482 MeV. No
operator is truncated.

- Tests. The levels of the reference are levels of the Hamiltonian of the fast engine in both channels
  (`l_max = 1` and 2, relative tolerance `1e-9`). In the continuum the ratio 1.179, the factor 22.7, and
  the radius of a trimer in the unitary limit are reproduced (the radius within 0.6 percent).
- Constant `D`. The energy is reproduced, but for `l_max = 8` and 12 the ratio of the penalty to `3 omega/4` is between
  2.9 and 3.9. Therefore, this form is not usable.
- Profile `D(r_n)`. The ratio is listed for `omega = 4 MeV` and a wall at 9 fm. The entry marked with a star is close to the pole
  discussed below.

  | `a` (fm) | `l_max = 4` | 6 | 8 | 12 | 16 |
  |---|---|---|---|---|---|
  | 2 | 0.77 | 1.51 | 1.16 | 0.98 | 0.93 |
  | 1.5 | 1.24 | 1.68 | 1.19 | 0.96 | 0.90* |
  | 1 | 1.18 | 1.65 | 1.15 | 1.06* | `D(r_1) < 0` |

  The sign in the last entry was computed with a wall at 4 fm.

  The ratio is within 5 percent of 1 at `l_max = 12` for `a = 1.5` and 2 fm. It is not converged, since it decreases
  below 0.95 for `l_max = 16`. For `omega = 8 MeV` it is 1.00 at `l_max = 8` and 0.93 at `l_max = 12` (`a = 1.5 fm`), and for
  `omega = 2 MeV` it is 1.21 at `l_max = 12` and 1.00 at `l_max = 16`, which is above the restriction given below. The wall changes it by less than 0.001 between 9 and 12 fm.
- Splitting. No level is expected below the smaller of `2 omega = 8 MeV` and the breakup into a neutron and a deuteron at
  6.26 MeV above the triton. At `l_max = 12` levels are found at 1.5 and 2.5 MeV (`a = 2 fm`) and at 2.6, 4.1, and 5.9 MeV
  (`a = 1.5 fm`). Therefore, the center of mass is not separated, although the ratio is close to 1.
- Radius. The values between 1.13 and 1.22 fm for `l_max >= 12` are 0 to 8 percent below the 1.22 fm of the continuum
  with a cutoff of 60 fm^-1.
- Limit cycle. The cutoff at the first radius is about `l_max/r_1`, and `D(r_1)/a^2` is approximately a function of
  this quantity. It is 90 to 100 MeV fm^4 at 8 fm^-1 and increases to 182 at 10.7 and 352 at 12 fm^-1. With a small wall it
  changes sign between 10.7 and 12 fm^-1 (`a = 1.5 fm`) and between 12 and 14 fm^-1 (`a = 1 fm`). The
  coupling `H` of the continuum has the same pole at a sharp cutoff between 9 and 10 fm^-1, and above it a second bound state
  exists. Therefore, `l_max` is restricted to about `8 a` (`a` in fm). For a single `l_max` the cutoff `l_max/r` at the larger radii
  is then small, and it cannot be increased without passing the pole at the first radius.

**Consequence.** The criterion of 5 percent is satisfied by the ratio at isolated sizes and is not satisfied by the
splittings. The doublet channel is not under control with a single `l_max`. The quartet channel does not contain the
three-body interaction and does not have this pole.

**Proposal (accepted by Anthony on 2026-12-23).**

1. The profile `D(r_n)` is used, and the constant `D` is not used. For the triton `a = 1.5 fm`, `l_max = 12`,
   `omega = 4 MeV`, and a wall at 9 fm are used, with the restriction that the center of mass is not separated.
2. The estimator of Stage 12 is developed next, for the quartet channel. The propagation of the triton (Stage 11) follows
   afterwards as a test of the engine and not of the physical result.
3. Before the doublet channel, an angular cutoff that depends on the radius, `l <= min(l_max, Lambda r)` with `Lambda` below
   the pole, is tested in the exact reference. It gives the same cutoff at all radii. It has not been tested, and it changes the settled choice of a
   single `l_max`.

### Stage 11. Triton with the operator propagation (branch `stage-11-triton-propagation`)

- `hamiltonian.py`, `trotter.py`, and `prop_numba.py`. The terms of the three-body interaction act on up to six
  modes. With the conservation of `M_L` and parity there are at most 1,072, 75,388, and 1,712,408 terms per radius
  for `l_max = 1`, 2, and 3. The alternative is to apply the exponential of this interaction exactly, since it is
  a sum of projectors with small rank at each radius. Both are compared.
- `sources.py`. The source of three nucleons at one point with the center of mass in the `0s` state.
- Tests against the full Fock space for 8 modes, and against the exact evolution for `A = 3` (`1e-11` for the
  same Trotter circuit).
- The energy of the triton from the real time correlator, compared with the exact level in the same basis, with
  the errors of `dt` and `T`. The sizes are those of the fast engine (`l_max <= 3`). They test the
  propagation and not the physical result.
- The Majorana propagation with the dictionary engine for three nucleons at `l_max = 0`, with its truncation
  error, since its cost for `A > 2` is one of the goals of the project.

### Results of Stage 11

- Code. `rlm3d/triton_propagation.py` contains the source of three nucleons at one point, the three-body terms, the Trotter step, and the energy from the correlator (`levels`). `NucleonBasis` accepts a mask of
  modes and terms with six operators, and the dictionary engine of the Majorana propagation accepts any number of nucleons and generators with six indices.
- Tests (`tests/test_triton_propagation.py`). The step agrees with the full Fock space for 8 modes (`1e-12`) in both forms and with the Majorana propagation without truncation. The Hamiltonian of the sector gives the correlator of the exact reference
  (`1e-9`), with and without the cutoff `Lambda r`.
- Three-body interaction. In the form `exact` the exponential is applied with the projectors at each radius between the two halves of the step. In the form `terms` every fermion term is one rotation. The first form requires 12 to 28 percent
  fewer rotations. Its error of the correlator is 1.6 times larger for `a = 2 fm`, `N_r = 4`, `l_max = 2` and 4 times smaller for `a = 1 fm`, `N_r = 4`, `l_max = 3`, and the energies after the extrapolation agree. The form `exact` is the default.
- Energy of the triton (`scripts/measure_triton.py engine`, `data/stage11_engine.csv`). `omega = 4 MeV`, `l <= min(l_max, 2 r)`, and `T = 0.8 MeV^-1`. The profile is multiplied by 2.0 to 4.1 to obtain -8.482 MeV at these sizes. Therefore, they test the propagation and
  not the physical result. The columns are the energy from the exact correlator with the same `T`, from the smallest `dt`, and from the extrapolation in `dt^2`, in MeV. No coefficient is removed.

  | `a` (fm) | `N_r` | `l_max` | states | rotations | exact | smallest `dt` (MeV^-1) | energy | extrapolated |
  |---|---|---|---|---|---|---|---|---|
  | 2 | 4 | 2 | 13,432 | 245,772 | -8.4822 | 0.001 | -8.4801 | -8.4822 |
  | 1 | 4 | 2 | 13,432 | 245,772 | -8.4821 | 0.001 | -8.4553 | -8.4820 |
  | 1 | 6 | 2 | 45,450 | 777,354 | -8.4820 | 0.0005 | -8.4773 | -8.4820 |
  | 1 | 4 | 3 | 40,819 | 1,268,864 | -8.4820 | 0.0005 | -8.4739 | -8.4820 |
  | 2 | 4 | 3 | 55,456 | 1,805,968 | -8.4808 | 0.0005 | -8.4803 | -8.4808 |
  | 1 | 6 | 3 | 153,285 | 4,195,324 | -8.4820 | 0.0005 | -8.4762 | -8.4819 |

  The error of `dt` after the extrapolation is at most `1e-4` MeV. The effect of the finite `T` is at most `1.2e-3` MeV for `T = 0.8 MeV^-1` and up to 0.04 MeV for `T = 0.4 MeV^-1`.
- Cutoff of the coefficients. For `a = 2 fm`, `N_r = 4`, `l_max = 2`, and `dt = 0.002 MeV^-1`, `delta = 1e-5` keeps 50 percent of the coefficients and changes the energy for `T = 0.8 MeV^-1` by 0.02 MeV. `delta = 1e-4` keeps 28 percent and changes it by 0.19 MeV, and `1e-3` does not give an energy.
- Majorana propagation with the dictionary engine for `l_max = 0` (`scripts/measure_triton.py majorana`, `data/stage11_majorana.csv`). `T = 0.2 MeV^-1`, `dt = 0.02 MeV^-1`, and the couplings are not tuned. The error is the largest one of the correlator, which is 1 at `t = 0`.

  | modes | states of three nucleons | `delta` | largest number of monomials | error |
  |---|---|---|---|---|
  | 8 | 10 | 0 | 8,192 | 4e-15 |
  | 8 | 10 | 1e-4 | 4,100 | 0.05 |
  | 8 | 10 | 1e-3 | 936 | 0.19 |
  | 12 | 36 | 1e-5 | 103,972 | 0.007 |
  | 12 | 36 | 1e-4 | 16,528 | 0.06 |
  | 12 | 36 | 1e-3 | 1,208 | 0.15 |

  The number of monomials for an error of 1 percent is more than 1000 times the number of states of three nucleons. For 8 modes the error for a fixed `delta` is larger for `dt = 0.01 MeV^-1`. The conclusion of Stage 3 therefore also holds for three nucleons.

### Stage 12. Estimator for neutron-deuteron scattering in the exact reference (branch `stage-12-nd-estimator`)

- Estimator. The amplitude is obtained with LSZ reduction. The interpolating operator `O^dag_k` creates a pair at
  one point with the quantum numbers of 3S1 (the operator of the contact interaction) and a neutron with the
  relative momentum `k`, coupled to `S = 3/2` or `1/2` and `T = 1/2`, with the center of mass in the `0s` state. The overlap
  of the pair operator with the deuteron is obtained from the residue `Z` of the two-nucleon correlator at the
  energy of the deuteron. The disconnected part, in which the neutron does not interact with the pair, is
  subtracted from the three-nucleon correlator. The external propagators of the pair and the neutron are
  divided out at `E + i epsilon`, and the result is multiplied by `Z`. The expected form is
  `T_k'k(E) = Z D_k'(E)^-1 [G_k'k(E) - G^disc_k'k(E)] D_k(E)^-1`, where `D_k` is the propagator of the pair with the kinetic
  energy of the relative motion. The derivation and the normalization are written in
  `writeup/nd_estimator_note.tex`, and both are tested in the continuum with the STM equation before the lattice is
  used. The momentum of the energy is reached by interpolation from fixed momenta, as in Stage 7.
- Check of the estimator. The source `(H - E_k)|psi_k>`, where `|psi_k>` is the antisymmetrized product of the deuteron
  on the lattice, the neutron, and the center of mass in the `0s` state, has to give the same amplitude on shell. A
  second interpolating operator with a pair of finite size has to give the same amplitude as well.
- Limits of the energy. The deuteron breaks up at an energy of its binding energy above threshold. The exchange of
  a nucleon has a cut that starts at one third of the binding energy below threshold, which is -0.47 MeV for
  the deuteron at -1.41 MeV and -0.74 MeV at -2.22 MeV. Therefore, `epsilon` is restricted to values of order 1 MeV if the
  momentum of the energy is used, and a larger wall is required than for two nucleons. The amplitude at the fixed
  momenta does not require this step. It is compared with the STM solution at the same complex energy as the
  first test.
- `Z` and the energy of the deuteron are taken from the two-nucleon correlator with the same `a`, `l_max`, and wall. The
  center of mass is not separated exactly, and this error is measured.
- Mixing with excited states of the center of mass, with the method of `cm_mixing.py`.
- The quartet channel first, and the doublet channel afterwards with the `D` of Stage 10. Scans of `a`, `l_max`,
  `omega`, `epsilon`, and the wall.
- The session ends with the proposed estimator and parameters for Stage 13.

### Results of Stage 12 (quartet channel)

The derivation is in `writeup/nd_estimator_note.tex`, the data are in `data/stage12_nd.csv` (`scripts/scan_nd.py`) and
`data/stage12_triton.csv` (`scripts/scan_triton.py --pair`). No operator is truncated. The error of the amplitude is the largest
`|T/T_exact - 1|` for the two smallest momenta, where `T_exact` is the solution of the STM equation at the same complex energy.

- LSZ reduction. The amplitude is `T = tau^-1 (D - D_disc) tau^-1`, where `D` is the correlator of the pair and the neutron, `D_disc`
  is its part without interaction between them, and `tau` is the propagator of the pair with the residue `Z`. In the
  continuum this gives `k cot(delta)` of the scattering equation with its normalization.
- Momentum of the energy. The interpolation of Stage 7 fails because of the cut from the exchange of a nucleon. The exchange is known,
  and only the remainder is interpolated.
- Amputation. `D_disc` is not diagonal in the momenta on the lattice, and its inverse has to be used as a matrix. For
  `C(L, r)`, `a = 1.5 fm`, `l_max = 8`, and `omega = 4 MeV` at `E = 1 + 1i MeV`, the error is 0.20 with the matrix and 0.44 with the diagonal
  elements.
- Coupling. The cutoffs act on each nucleon, so for a coupling `C(r)` the energy of the deuteron depends on its angular
  momentum `L` about the origin. For two nucleons with `a = 1 fm` at `r = 4 fm` the difference between `L = 1` and 0 is 1.7, 1.2, and 0.8 MeV for
  `l_max = 10`, 20, and 40. The variant `C(L, r_n)` (`rlm3d/pair_coupling.py`) removes this difference with two nucleons
  alone.
- Error of the amplitude at `E = 1 + 1i MeV` and at `-1 + 1i MeV` for `l_max = 8` and a wall at 18 fm.

  | coupling | `a` (fm) | `omega = 8 MeV` | 4 | 2 | 1 |
  |---|---|---|---|---|---|
  | `C(L, r)` | 2 | | 0.24, 0.20 (`l_max = 10`) | 0.11, 0.11 | 0.06, 0.10 |
  | `C(L, r)` | 1.5 | 0.33, 0.27 | 0.20, 0.15 | 0.10, 0.10 | 0.07, 0.09 |
  | `C(L, r)` | 1 | | 0.15, 0.12 | 0.09, 0.08 | 0.07, 0.08 |
  | `C(r)` | 2 | | | 0.20, 0.10 | 0.12, 0.01 |
  | `C(r)` | 1.5 | | 0.56, 0.23 | 0.22, 0.06 | 0.14, 0.02 |

  The largest effect is that of `omega`. With `C(L, r)` the error is similar at all energies. With `C(r)` it is smaller below the
  threshold and larger above it. The error of `C(L, r)` does not vanish for
  `omega = 1 MeV` and `a = 1 fm`, and its origin is discussed below. These errors are computed with `Z` of the continuum.
- `k cot(delta)` in fm^-1 for `omega = 1 MeV` and `epsilon = 1 MeV` (real part). The last column is the same interpolation applied to the exact
  amplitude at the momenta of `a = 1 fm`.

  | `E` (MeV) | `C(L, r)`, `a = 1.5 fm` | `C(L, r)`, `a = 1 fm` | `C(r)`, `a = 1.5 fm` | exact | exact, interpolated |
  |---|---|---|---|---|---|
  | 0.5 | -0.195 | -0.195 | -0.163 | -0.199 | -0.193 |
  | 1 | -0.185 | -0.187 | -0.155 | -0.195 | -0.184 |

- For `omega = 4 MeV` the amplitude changes little between `l_max = 8` and 12 (less than 0.01). This is not the case for `omega = 1 MeV` (see below). For a wall at 24 fm the error is similar, but `k cot(delta)` is less accurate at
  some energies (-0.224 at 0.5 MeV for `omega = 2 MeV`), since the interpolation increases the error of the amplitude. At `E = 2 + 2i MeV` the
  result is not usable.
- Threshold. The energy of the deuteron from `D_disc` is -2.27 MeV for `omega = 1 MeV` and -2.53 to -2.83 MeV for `omega = 4 MeV` with `C(L, r)`. The
  kinetic energy is 0.75 to 0.87 of its value in the continuum.
- Triton with `C(L, r)`. For `a = 1.5 fm`, `l_max = 12`, and `omega = 4 MeV` the lowest false level moves from 2.6 to 3.7 MeV, and the ratio
  of the penalty changes from 0.96 to 0.70. The center of mass is still not separated.
- Checks with other operators (`scripts/check_nd_sources.py`, `data/stage12_sources.csv`). The amplitude was computed with the product of the
  deuteron on the lattice, the neutron, and the `0s` state, and with pairs of finite size at the energies -10 and -40 MeV. The source
  `(H - E_k)|psi_k>` differs from the first operator by terms that are zero on shell, so it is not computed separately. The energy `E_k` is the zero of the
  inverse of `D_disc` on the lattice. For `omega = 1 MeV` and `l_max = 5` to 12 the difference to the contact operator on shell, extrapolated linearly in `epsilon`, is
  0.3 to 3 percent for the first momentum and 2 to 7 percent for the second. At `epsilon = 0.5 MeV` it is 8 to 49 percent, as expected away from the shell. For
  `a = 2 fm` and `l_max = 3` the difference is 15, 5, and 0.7 percent for `omega = 4`, 2, and 1 MeV, and it is 3 percent for `omega = 4 MeV` and `l_max = 5`. Therefore, a
  large `omega` requires a larger `l_max`.
- Origin of the error for `omega = 1 MeV`. The overlap `Z` of the operator with the deuteron is larger on the lattice than in the continuum, since `l_max` does not
  resolve the pair at a distance from the origin. The table shows `Z` relative to the continuum for the first momentum and `Z T` relative to the STM equation with
  `Z` of the continuum and of the lattice (real parts).

  | `a` (fm) | `l_max` | wall (fm) | `Z` | `Z` of the continuum, `E = -1`, 0.5, 1 MeV | `Z` of the lattice |
  |---|---|---|---|---|---|
  | 2 | 5 | 18 | 1.25 | 0.86, 0.87, 0.87 | 1.07, 1.08, 1.09 |
  | 2 | 8 | 18 | 1.11 | 0.92, 0.95, 0.96 | 1.02, 1.05, 1.06 |
  | 2 | 12 | 18 | 1.05 | 0.94, 0.99, 1.00 | 0.99, 1.04, 1.05 |
  | 2 | 16 | 18 | 1.03 | 0.95, 1.01, 1.02 | 0.98, 1.04, 1.05 |
  | 1.5 | 12 | 18 | 1.05 | 0.95, 0.99, 1.00 | 1.00, 1.04, 1.05 |
  | 1 | 8 | 18 | 1.13 | 0.93, 0.94, 0.95 | 1.05, 1.06, 1.07 |
  | 2 | 8 | 24 | 1.15 | 0.90, 0.90, 0.91 | 1.03, 1.03, 1.04 |
  | 2 | 12 | 24 | 1.07 | 0.93, 0.94, 0.95 | 0.99, 1.01, 1.02 |

  LSZ reduction requires `Z` of the lattice. With it, the error decreases with `l_max` and with the wall, and it depends little on `a` for the wall at 18 fm. The first momentum is smaller for the wall at
  24 fm. With `Z` of the continuum, part of the error is canceled by the error of the wall. The exchange of a nucleon without the contact
  interaction is 1 to 2 percent larger than in the continuum for `omega = 1 MeV` and 5 to 7 percent for 4 MeV.
- `k cot(delta)` with `Z` of the lattice. For `a = 1.5 fm`, `l_max = 12`, and a wall at 18 fm it is -0.188+0.021i and -0.176+0.031i fm^-1 at 0.5 and 1 MeV, and the
  exact values are -0.199+0.004i and -0.195+0.006i. The interpolation of the exact amplitude gives -0.193+0.010i and -0.185+0.009i. Therefore, the error of
  `k cot(delta)` is 6 to 10 percent in the real part, about half of it from the interpolation, and it is not reduced by the improvement of the amplitude. For `a = 2 fm`, `l_max = 12`, and
  a wall at 24 fm it is -0.190+0.017i and -0.172+0.020i. The better agreement in the table above with `Z` of the
  continuum is in part a cancellation of errors.
- Convergence. The number of Lanczos steps has to be increased with `l_max` and the wall. The rows of `data/stage12_sources.csv` for `a = 1.5 fm`, `l_max = 12`, and a wall at
  24 fm are not converged with 260 steps, and with 420 steps some elements still change by 10 to 50 percent if 20 percent of the steps are removed. They are not used, so
  the dependence on `a` is not tested for the wall at 24 fm. The amplitudes of the table were checked with 300 to 420 steps, except for `a = 1 fm`.
- Not done. The mixing with excited states of the center of mass, the doublet channel, and the test of the cutoff `l <= Lambda r`.

**Decisions (accepted by Anthony on 2026-12-23).**

1. The coupling `C(L, r_n)` is used for three nucleons. The settled `C(r_n)` is kept for the results with two nucleons.
2. The estimator uses `Z` measured on the lattice (`overlap` in `rlm3d/nd_estimator.py`).
3. The quartet channel uses `omega = 1 MeV`, `a = 2 fm`, `l_max = 12`, and a wall at 24 fm, with `a = 1.5 fm` at a wall of 18 fm as a check of `a`, `epsilon = 1 MeV`, and `E <= 1 MeV`, with the number of Lanczos steps checked in
   each run. This does not satisfy `omega >> epsilon`, and it is chosen since the errors decrease with `omega`. The amplitude at the fixed momenta is the main result.
4. The interpolation to the momentum of the energy is improved before `k cot(delta)` is quoted. The test of the cutoff `l <= Lambda r` and the doublet channel follow.

### Results of Stage 12, second part (branch `stage-12b-nd-interpolation`)

- Interpolation to the momentum of the energy (`on_shell_exchange` in `rlm3d/nd_estimator.py`). A polynomial in `k^2` converges only for `k` below about the binding
  momentum of the deuteron (0.23 fm^-1), and the momenta of the lattice are larger. In `T - B` every external momentum enters through the exchange `B(k, q)`. The remainder is
  therefore expanded in these functions with `q` equal to the momentum of the energy, 0, and 0.3 fm^-1, and the coefficients are not taken from the STM equation. The nodes were chosen with the exact amplitude
  before the lattice was used. For the exact amplitude at 0.5 and 1 MeV the error is below 0.0025 fm^-1, and that of the polynomial is 0.003 to 0.011 fm^-1.
- `k cot(delta)` in fm^-1 with `Z` of the lattice, `omega = 1 MeV`, and `epsilon = 1 MeV` (`scripts/nd_phase.py`, `data/stage12_matrix_*.npz`). The amplitudes are converged in the Lanczos steps.

  | `a` (fm) | `l_max` | wall (fm) | 0.5 MeV | 1 MeV |
  |---|---|---|---|---|
  | 2 | 8 | 18 | -0.183+0.029i | -0.172+0.033i |
  | 2 | 12 | 18 | -0.183+0.027i | -0.171+0.031i |
  | 1.5 | 12 | 18 | -0.183+0.026i | -0.172+0.028i |
  | 2 | 12 | 24 | -0.190+0.011i | -0.183+0.019i |
  | exact | | | -0.199+0.004i | -0.195+0.006i |

  The results of the other nodes and of the polynomial differ by up to 0.015 fm^-1 for the wall at 18 fm and 0.008 fm^-1 at 24 fm. The real part at the settled size is 4 to 7 percent from the exact value. The
  imaginary part should be small, and it measures the remaining error. An error of 5 percent of the amplitude changes `k cot(delta)` by
  about 0.014 fm^-1. Therefore, the error of the amplitude and not the interpolation is the main error, and the wall has the largest effect at these parameters.
- Six momenta were computed for the wall at 24 fm. The energy of the sixth one was not found (`Z` is 0.05 of the continuum), and only the first four are used in the interpolation. The linear fit of the
  threshold contains all six, which changes it by 0.014 MeV.
- **Correction (Stage 11).** The values of `D(r_n)` in this item were computed with a wrong weight of the point states and are replaced by the section "Correction of the three-body tuning". 
- Cutoff `l <= min(l_max, Lambda r)` (`allowed` in `rlm3d/pair_coupling.py`, `scripts/scan_triton.py --cutoff`, `data/stage12_triton_cutoff.csv`). The couplings `C(L, r_n)` are computed with the same cutoff. The table
  contains the triton for `omega = 4 MeV`. The ratio of the penalty should be 1, and no level is expected below 6.26 MeV above the triton.

  | `Lambda` (fm^-1) | `a` (fm) | wall (fm) | ratio | first false level (MeV) |
  |---|---|---|---|---|
  | 2 | 2 | 8 | 1.42 | 1.2 |
  | 2 | 1.5 | 7.5 | 1.47 | 2.6 |
  | 2 | 1.5 | 9 | 1.47 | 2.6 |
  | 2 | 1 | 6 | 1.44 | 4.3 |
  | 2.25 | 0.75 | 6 | 1.46 | 4.2 |
  | 3 | 2 | 8 | 1.29 | 1.2 |
  | 3 | 1.5 | 7.5 | 1.45 | 2.7 |
  | 3 | 1 | 6 | 1.37 | 4.5 |
  | 4 | 1 | 6 | 1.33 | 4.5 |

  The couplings `C` for small `L` and `D` depend less on the radius than with a single `l_max`, and `D(r_1)` stays positive. However, the center of mass is not separated. The ratio is farther from 1 than with a single `l_max`, and the false
  level depends on `a` and not on `Lambda`. It increases as `a` is reduced to 1 fm, and it does not increase further at 0.75 fm. The criterion of 5 percent is not satisfied. The single `l_max` stays the settled choice.
- Not done. The doublet channel is not started, since the center of mass of three nucleons at short distance is not under control with either cutoff. The mixing with excited states of the center of mass
  has not been studied for three nucleons.

### Center of mass of the triton (branch `stage-12c-triton`)

**Correction (Stage 11).** The values of `D(r_n)` in this section were computed with a wrong weight of the point states and are replaced by the section "Correction of the three-body tuning". This includes the kinetic energies, the table, and the assessment.

The false levels of Stage 10 were studied with the couplings `C(L, r_n)`. The energies in this section are for the doublet channel in the exact reference, and no operator is truncated. The numbers of the
first two items and of the fourth were computed with scripts that are not in the repository.

- Nature of the levels. The false levels have a root mean square radius of 0.9 to 1.1 fm and a larger `R^2` of the center of mass. They are tritons with an excited center of mass and not states of a neutron and a
  deuteron.
- Kinetic energy. The kinetic energy of a triton with the momentum `K = 0.3 fm^-1` was obtained from the profile `D(r_n)` at which three nucleons with this momentum are bound. Relative to `K^2/(6 m)` it is 0.2 to 0.6
  with a single `l_max = 12` (`a = 1`, 1.5, and 2 fm). With `l <= Lambda r` and `Lambda = 2 fm^-1` it is about 0.5 to 0.6 for `a = 2 fm`, 0.6 to 0.8 for 1.5 fm, and 0.9 to 1.0 for 1 fm, without the radii next to the wall. Therefore,
  both a cutoff that depends on the radius and `a <= 1 fm` are required. The triton has a radius of 1.2 fm.
- Tuning. With the condition for the `0s` state in the penalty, `D(r_n)` is too small at large radii, since the error of the kinetic energy in the tail of this state is absorbed in it. The triton is then bound more strongly away from the
  origin. In `free_profile` (`rlm3d/pair_coupling.py`) the condition is used for a triton at rest without the penalty. Without the penalty and with the same wall this gives -8.482 MeV.
- Energy. With the penalty, the lowest level for this profile is 0.6 to 2.6 MeV above -8.482 MeV for `a <= 1 fm`. The error of the penalty is a few percent of `r^2` with the cutoff `Lambda r` at intermediate radii and does not explain this difference, and its
  origin is not known. The profile is multiplied by one number for each `omega` to obtain the energy.
- Results after this factor (`scripts/triton_free.py`, `data/stage12_triton_free.csv`). The ratio of the penalty should be 1. No level is expected below the smaller of `2 omega` and 6.26 MeV.

  | `a` (fm) | `Lambda` (fm^-1) | wall (fm) | `omega` (MeV) | factor | ratio | first level (MeV) | radius (fm) |
  |---|---|---|---|---|---|---|---|
  | 2 | 2 | 8 | 4 | 1.09 | 0.73 | 6.2 | 1.19 |
  | 1.5 | 2 | 7.5 | 4 | 1.01 | 0.76 | 4.1 | 1.20 |
  | 1.5 | 3 | 7.5 | 4 | 1.00 | 0.81 | 3.8 | 1.19 |
  | 1 | 2 | 8 | 2 | 0.95 | 1.17 | 3.4 | 1.23 |
  | 1 | 2 | 8 | 4 | 0.93 | 1.09 | 6.0 | 1.24 |
  | 1 | 2 | 6 | 4 | 0.93 | 1.06 | 6.2 | 1.19 |
  | 1 | 3 | 6 | 4 | 0.94 | 1.06 | 6.0 | 1.16 |
  | 1 | 2 | 6 | 6 | 0.92 | 1.00 | 8.6 | 1.22 |
  | 1 | 3 | 6 | 6 | 0.94 | 1.00 | 8.4 | 1.19 |
  | 1 | 3 | 6 | 8 | 0.95 | 0.93 | 10.2 | 1.22 |
  | 0.75 | 2 | 6 | 4 | 0.88 | 1.17 | 6.8 | 1.20 |
  | 0.75 | 4 | 4.5 | 6 | 0.93 | 1.07 | 9.7 | 1.05 |

  The radius of the continuum is 1.22 fm. A small wall raises the levels of a neutron and a deuteron, so that a first level above 6.26 MeV does not show agreement.
- Assessment. For `a <= 1 fm` the first level is close to or above the expected limit for `omega >= 4 MeV`, and for `omega = 2 MeV` it is 15 percent below `2 omega`. The ratio decreases with `omega` and increases as `a` is reduced, and it passes through 1. The values
  close to 1 at `omega = 6 MeV` are therefore not evidence of convergence. The criterion of 5 percent is not satisfied in general.
- `Lambda a` should be an integer. If it is not, the largest `l` does not increase uniformly with the radius, and `D(r_n)` alternates (`a = 0.75 fm`, `Lambda = 2` and 3 fm^-1).
- Consequence for the doublet channel. The scattering requires a wall at 18 to 24 fm. With `a = 1 fm` and `Lambda = 2 fm^-1` this gives `l_max = 36` to 48, and one state has more than `10^8` amplitudes in the present code. The quartet
  channel uses `a = 2 fm`, which is not sufficient for the triton.

### Correction of the three-body tuning (branch `stage-11-triton-propagation`)

- Error. The integral over the shell at `r_n` gives the factor `a r_n^2`, and the three modes give `(r_n sqrt(a))^-3`. Therefore, three nucleons at one point with the wavefunction `phi(R)` of the center of
  mass have the amplitude `phi(r_n)/r_n` in the point states of the lattice. The conditions for `D(r_n)` in `tune_profile` and `free_profile` contained `phi(r_n)`. The factor for a pair is 1, so that the couplings
  of two nucleons are correct. The quartet channel does not contain `D` and is not affected.
- Test. `test_weight_of_the_point_state` applies the three-body interaction to a product of Gaussians and obtains the wavefunction divided by `r` (`1e-12`).
- Data. The files `data/stage10_triton.csv`, `data/stage10_cutoff.csv`, `data/stage12_triton*.csv` are kept. The corrected results are in `data/stage11_triton.csv`, `data/stage11_cutoff.csv`, `data/stage11_triton_free.csv`, and
  `data/stage11_kinetic.csv`. The part of the scans that is needed for the conclusions was repeated, and the scan of Stage 12 with the cutoff and the condition of the `0s` state was not.
- Single `l_max` (condition for the `0s` state, `omega = 4 MeV`, wall at 9 fm). The ratio of the penalty is 0.81 and 0.76 for `a = 2 fm` with `l_max = 8` and 12, and 0.65 and 0.60 for `a = 1.5 fm`. The previous values were 1.16, 0.98, 1.19, and
  0.96. The first level is at 2.4 to 4.1 MeV.
- Cutoff `Lambda r` and tuning without the penalty (`scripts/triton_free.py`).

  | `a` (fm) | `Lambda` (fm^-1) | wall (fm) | `omega` (MeV) | level without the factor (MeV) | ratio | first level (MeV) |
  |---|---|---|---|---|---|---|
  | 2 | 2 | 8 | 4 | -11.33 | 0.73 | 6.6 |
  | 1.5 | 2 | 7.5 | 4 | -10.98 | 0.62 | 5.0 |
  | 1.5 | 3 | 7.5 | 4 | -10.81 | 0.63 | 4.9 |
  | 1 | 2 | 8 | 2 | -9.15 | 0.76 | 3.4 |
  | 1 | 2 | 8 | 4 | -10.02 | 0.76 | 6.3 |
  | 1 | 2 | 6 | 6 | -11.02 | 0.76 | 9.2 |
  | 1 | 2 | 6 | 8 | -12.04 | 0.76 | 10.0 |
  | 1 | 3 | 6 | 4 | -10.03 | 0.73 | 6.4 |
  | 1 | 4 | 5 | 4 | -9.98 | 0.67 | 6.9 |
  | 0.75 | 2 | 6 | 4 | -9.50 | 0.81 | 7.5 |
  | 0.75 | 4 | 4.5 | 6 | -10.55 | 0.76 | 11.1 |

- Kinetic energy (`scripts/triton_kinetic.py`, momentum 0.3 fm^-1, `Lambda = 2 fm^-1`). Relative to `K^2/(6 m)` it is 0.3 for `a = 2 fm`, 0.42 to 0.47 for
  1.5 fm, 0.56 to 0.66 for 1 fm, and 0.64 to 0.75 for 0.75 fm, without the radii within about 2 fm of the wall. It is the same for 0.2 fm^-1, and for `a = 1 fm` and `Lambda = 3 fm^-1` it is 0.53 to 0.57.
- Explanation of the energy. If the kinetic energy of the center of mass is multiplied by `kappa`, the ratio of the penalty and the energy of the center of mass are both multiplied by `sqrt(kappa)`. For `a = 1 fm` and `Lambda = 2 fm^-1` the ratio
  is 0.74 to 0.76, and `sqrt(kappa)` is 0.75 to 0.81 at the radii that are not close to the wall. The shift of the level is then `-(3/2) omega (1 - sqrt(kappa))`, which gives -1.5 MeV at `omega = 4 MeV`. The lattice gives -1.55 MeV, and the shift is approximately proportional to `omega`. The
  difference that was listed as unexplained in the previous section is therefore the error of this kinetic energy.
- Consequence. The triton moves with a mass that is too large, and this error decreases slowly with `a` and does not depend strongly on `Lambda`. The values of the ratio close to 1 in Stages 10 and 12 were caused by the error of the tuning. The center of
  mass is not separated at any size that was computed. The decision to pause the doublet channel is not changed.
- Possible method (not tested). A second three-body term that moves three nucleons at one point to the neighboring radius can be tuned such that `kappa = 1`. It restores the invariance under
  a change of the frame for the triton, in the same way as `C(L, r_n)` does for the deuteron.

### Stage 13. Neutron-deuteron scattering, results (branch `stage-13-nd-results`)

- The phase shift of the quartet channel below breakup and its scattering length, and the same quantities in the
  doublet channel if Stage 12 shows that they are controlled. The STM solution is shown in every figure.
- The fast engine with the sources of Stage 12, compared with the exact reference at the sizes it reaches.
- A results note in `writeup/`.

### Decisions before Stage 13 (2026-12-23, with Anthony)

1. The doublet channel is paused, and Stage 13 contains only the quartet channel.
2. For further work on the triton, the cutoff `l <= Lambda r` and the profile `D(r_n)` tuned without the penalty (`free_profile`) are used. All other calculations
   keep the single `l_max`.
3. Walls beyond 24 fm are computed for the quartet channel at `a = 2 fm`.

### Results of Stage 13

- Walls (`scripts/nd_phase.py`, `scripts/nd_results.py`, `data/stage13_nd_results.csv`). The parameters are `a = 2 fm`, `l_max = 12`, and `omega = epsilon = 1 MeV`, and no operator is truncated. `m` is the number of momenta in the
  interpolation and `k_max` the largest one. The momenta are proportional to `1/(wall + a)`. The table contains the real part of `k cot(delta)` in fm^-1 at 0.5 and 1 MeV and the fitted scattering length in fm.

  | wall (fm) | `m = 4` | `a_nd` | `k_max` about 0.32 fm^-1 | `a_nd` |
  |---|---|---|---|---|
  | 18 | -0.183, -0.171 | 5.06 | -0.183, -0.175 | 5.13 |
  | 24 | -0.190, -0.183 | 5.09 | -0.190, -0.183 | 5.09 |
  | 30 | -0.197, -0.191 | 4.95 | -0.195, -0.188 | 5.00 |
  | 36 | -0.206, -0.199 | 4.75 | -0.193, -0.186 | 4.98 |
  | 42 | -0.217, -0.207 | 4.48 | -0.193, -0.187 | 4.93 |
  | 48 | -0.229, -0.222 | 4.19 | | |
  | STM | -0.199, -0.195 | 4.98 | | |

  The scattering length of the STM equation is 5.09 fm without the fit.
- With `m = 4` the results pass through the exact values at 30 fm and do not converge. At equal `k_max` they are stable between 30 and 42 fm and are 2 to 5 percent from the exact values. This comparison was
  chosen after the results for `m = 4` were known. The effective range is 0.7 to 1.1 fm in place of 0.31 fm.
- Angular cutoff. The error of the amplitudes at the first four momenta increases from 6 percent at 30 fm to 11 percent at 48 fm (0.5 MeV). `l_max = 16` reduces it from 7.0 to 4.3 percent at 36 fm. The amplitudes for
  `l_max = 16` and 340 Lanczos steps are converged only to 2 percent at 0.5 MeV and 7 percent at 1 MeV for this wall.
- Number of sources. The matrix of the LSZ reduction contains all computed momenta. At 42 fm a seventh source changes the amplitudes of the first six by up to 2.6 percent and `k cot(delta)` at 0.5 MeV with `m = 6` from -0.192 to -0.202 fm^-1. For
  `m = 4` and 5 the change is at most 0.001 fm^-1. An error of about 0.01 fm^-1 is assigned to the results at the largest walls, which is larger than their variation at equal `k_max`. The number of
  computed momenta is in the column `computed` of `data/stage13_nd_results.csv`.
- Lattice spacing. For `a = 1.5 fm` the results differ from those for 2 fm by about 0.001 fm^-1 at walls of 18 and 24 fm. At 24 fm this required 640 Lanczos steps. The first run with 420 steps is not converged, and its rows are kept in the file and
  excluded from the figures.
- Fast engine (`rlm3d/nd_propagation.py`, `scripts/measure_nd.py`, `data/stage13_nd_engine.csv`). For `T = 6 MeV^-1` the error of the amplitude relative to the exact correlators with the same `T` is at most 0.3 percent after the extrapolation in
  `dt^2`, for sizes up to 12 radii with `l_max = 2` and 6 radii with `l_max = 3`. The finite `T` changes the amplitude by up to 2.3 percent. A cutoff `delta = 1e-4` of the coefficients gives errors of 10 percent and more, and `1e-5` removes few coefficients.
- Figures. `figures/nd_quartet_wall_om1_eps1.pdf`, `figures/nd_quartet_phase_shift_a2_l12_om1.pdf`, and `figures/nd_engine_error_a2_om1_T6.pdf` (`scripts/plot_nd.py`).
- Not done. The mixing with excited states of the center of mass for three nucleons, `omega >> epsilon`, and `l_max = 16` at the largest walls.

**Proposal (accepted by Anthony on 2026-12-23).** In the quartet channel the number of momenta is chosen such that `k_max` is about 0.32 fm^-1, and the wall is at 30 fm. This replaces `m = 4` and the wall at 24 fm.

### Risks

- The center of mass for small `l_max`. Stage 10 is the test, and it is done before any code for the propagation.
- The wall and `epsilon` in Stage 12. The deuteron is large and weakly bound, and the
  quartet channel needs a larger volume than the triton. If the size is not feasible, the amplitude is only compared at the
  fixed momenta and at complex energies, and no phase shift is given.

## Four nucleons, exploratory calculations (2026-12-23)

Anthony proposed deuteron-deuteron scattering with separate evolutions of the operators `c`, which are multiplied to obtain the correlators for
the LSZ reduction, and a study of inelastic channels. This section contains a test of the factorization (`rlm3d/factorized.py`,
`tests/test_factorized.py`, `scripts/measure_factorized.py`, `data/explore_dd_*.csv`). It is not a stage, and no amplitude was computed.

**Channels.** Contact interactions conserve the spin and the orbital angular momentum separately. In an S wave two deuterons have `S = 0` or `S = 2`.

| channel | interactions | open channels |
|---|---|---|
| `S = 2`, even `L` | only `C_3S1`, no three-body interaction | breakup above 2.22 MeV |
| `S = 1`, odd `L` | both contacts and `D(r_n)` | triton-proton and 3He-neutron at threshold, breakup |
| `S = 0`, even `L` | both contacts and `D(r_n)` | the same |

For `S = 2` the nucleons are two protons and two neutrons with spin up. This is the problem of two dimers of fermions with two components, for which the
scattering length is `0.6 a_t` at zero range, which is 2.6 fm for the pole of the deuteron. Three nucleons have `S = 1/2` in the triton, so that the channels
with a triton do not couple to `S = 2`. The rearrangement channels contain the triton and therefore the open problem of its center of mass (Stage 11).
Without the Coulomb interaction the channels with a triton and with 3He are degenerate and form one state with `T = 0`.

**Factorization.** `<0| c_1(t) c_2(t) c_3(t) c_4(t)` is equal to the evolution of the product if every `c_a(t)` is exact. The operator `c_a(t)` is a sum of normal ordered terms
of rank `r`, with `r` operators `c` and `r - 1` operators `c^dag`. The equations for the ranks up to `r_max` are closed. Therefore, a cutoff
`r_max < 4` is a truncation of the correlator, in contrast to the cutoff `w_max` for the evolution of the product (Stage 5). For `r_max = 4` the correlator is exact. The operators with a
cutoff do not anticommute, and the product depends on their order.

**Tests.** The product with `r_max = 4` agrees with the exact evolution and with the full Fock space (`1e-10`). For `r_max = 1`, 2, and 3 it agrees with a calculation in which each
`c_a(t)` is evolved with the dictionary engine, truncated, and multiplied (`1e-6` after the extrapolation in `dt`).

**Error.** `a = 2 fm`, source with `k = 0.2 fm^-1` and `b = 4 fm`, and `C(0) = 1`. `conn` is the correlator without the propagation of two deuterons that do not interact, which
is the part that contains the amplitude. The last column is the error of the Fourier transform at the threshold with `epsilon = 4 MeV`, divided by that of `conn`.
The rows `pair` are the product of the separately evolved operators `(c c)(t)`, for which rank 2 does not contain an interaction of the two pairs and rank 4 is exact.

| `N_r` | `l_max` | `omega` (MeV) | form | rank | error, `t = 0.1` | `t = 0.5` | ratio of the Fourier transforms |
|---|---|---|---|---|---|---|---|
| 6 | 1 | 0 | `conn` | | 0.026 | 0.063 | 1 |
| | | | nucleon | 1 | 0.29 | 0.18 | 9.7 |
| | | | nucleon | 2 | 0.016 | 0.063 | 0.18 |
| | | | nucleon | 3 | 0.0033 | 0.055 | 0.33 |
| | | | pair | 2 | 0.034 | 0.059 | 0.73 |
| | | | pair | 3 | 0.013 | 0.06 | 0.57 |
| 4 | 1 | 0 | `conn` | | 0.05 | 0.13 | 1 |
| | | | nucleon | 1 | 0.38 | 0.33 | 5.1 |
| | | | nucleon | 2 | 0.026 | 0.071 | 0.21 |
| | | | nucleon | 3 | 0.0059 | 0.057 | 0.42 |
| | | | pair | 2 | 0.052 | 0.16 | 0.59 |
| | | | pair | 3 | 0.026 | 0.11 | 0.61 |
| 3 | 2 | 0 | `conn` | | 0.017 | 0.14 | 1 |
| | | | nucleon | 1 | 0.47 | 0.19 | 8.1 |
| | | | nucleon | 2 | 0.032 | 0.1 | 0.39 |
| | | | nucleon | 3 | 0.01 | 0.15 | 0.97 |
| | | | pair | 2 | 0.028 | 0.15 | 0.98 |
| | | | pair | 3 | 0.022 | 0.17 | 0.9 |
| 4 | 1 | 4 | `conn` | | 0.032 | 0.1 | 1 |
| | | | nucleon | 1 | 0.28 | 0.21 | 9.7 |
| | | | nucleon | 2 | 0.031 | 0.13 | 0.5 |
| | | | nucleon | 3 | 0.0055 | 0.091 | 0.092 |
| | | | pair | 2 | 0.0077 | 0.097 | 0.57 |
| | | | pair | 3 | 0.018 | 0.05 | 0.089 |

The errors are those at the given `t` in MeV^-1. The first rank contains no interaction. At `t = 0.5 MeV^-1` the error for `r_max = 2` and 3 is
0.4 to 1.3 times `conn`. The ratio of the Fourier transforms is 0.09 to 0.97 for `r_max = 3`. It is larger than for `r_max = 2` in the three cases with `omega = 0` and smaller for `omega = 4 MeV`.
A nucleon that is exchanged between two deuterons interacts with several nucleons in sequence, which requires the terms with all four nucleons. For `N_r = 4` and `omega = 0` the ratios of the Fourier transforms are the same within
0.004 for `dt = 0.01` and 0.02 MeV^-1, except for rank 1. The grids of the cases with `T = 0.5 MeV^-1` are coarser (`dt = 0.05` and 0.1 MeV^-1), and their Fourier transforms are less accurate.

**Number of coefficients** for the nucleons with spin up, with the conservation of `M_L` only (`data/explore_dd_counts.csv`). The columns for the ranks are the coefficients of `c_a(t)` for all `a` of one species.

| `N_r` | `l_max` | states of four nucleons | rank 2 | rank 3 | rank 4 |
|---|---|---|---|---|---|
| 5 | 1 | 1.0e4 | 4.4e4 | 1.0e7 | 5.5e8 |
| 5 | 2 | 1.7e5 | 6.9e5 | 8.4e8 | 2.4e11 |
| 10 | 2 | 2.7e6 | 1.1e7 | 5.5e10 | 6.3e13 |
| 15 | 12 | 3.8e11 | 1.5e12 | 6.0e18 | 5.6e24 |

The evolution of the product is exact and has fewer coefficients than the separate evolution at rank 2. A separate evolution gives the correlators for all sources and for
different times of the operators, but the LSZ reduction with two times is sufficient (`writeup/nd_estimator_note.tex`).

**What can be evolved separately.** The correlator of two deuterons that do not interact is the product of two correlators of two nucleons for `omega = 0`. It is exact, and it is required for the external propagators
in the LSZ reduction. The connected part requires one evolution of `<0| O_dd` in the space of four nucleons. The overlaps of this state with several final states (two deuterons, triton and proton, deuteron and two nucleons)
give one row of the matrix of correlators for the inelastic channels.

**Proposal (not tested, for a decision by Anthony).**

1. `S = 2` first, with the scattering length `0.6 a_t` as the check and the inelasticity `1 - |S_0|^2` from the elastic amplitude above 2.22 MeV.
2. Exact reference with total `L = 0`. For `N_r = 12` (a wall at 24 fm for `a = 2 fm`) the number of states is 3.0e7 for `l_max = 6` and 1.0e8 for `l_max = 8`, and
   for the size of Stage 13 (`N_r = 15`, `l_max = 12`) it is 1.6e9. A vector with 1.0e8 complex coefficients requires 1.6 GB.
3. An alternative that uses separate evolutions of the free operators. For `omega = 0` the evolution without the contact interaction is exactly the product of four evolutions of one nucleon. The contact
   interaction can then be included with an integral equation in time for the amplitude with one pair at one point, which depends on three positions in place of four.
4. The channels with a triton only after its center of mass is under control.

### Integral equation in time (2026-12-23)

Anthony chose to test item 3 of the proposal. The code is `rlm3d/dd_integral.py`, with `tests/test_dd_integral.py`, `scripts/measure_dd_integral.py`, and `scripts/dd_trap.py`. It applies to `S = 2`,
total `L = 0`, and `omega = 0`.

**Equation.** The Hamiltonian is divided into `H = H_0 + V`, where `V` is the contact interaction. `U(t) = U_0(t) - i int_0^t ds U_0(t - s) V U(s)` is projected onto the states with one proton and one neutron at a point `y`.
With the antisymmetry of the nucleons, one amplitude `f(t; y, x_2, x_4)` is sufficient for the four pairs, and

    f(t) = K(t) phi/2 - i int_0^t ds K(t - s) v f(s),    v = C(r)/(a r^2).

`K(t)` contains only products of four separately evolved nucleons without interaction. Its terms are the loop of the pair, the exchange of a nucleon (two terms with a minus sign), and the interaction of the other pair. Without the exchange terms the equation gives
the correlator of two deuterons that do not interact. The states are those of the Schrodinger picture. Therefore, the kernel depends only on `t - s`, and the Fourier transform gives one linear equation at each energy,
`f(z) = K(z) phi/2 + K(z) v f(z)`, where `K(z)` contains the resolvent of `H_0`. In the interaction picture the kernel depends on both times.

**Energies below zero.** The energies of `H_0` are positive. For a total energy below zero, `K(z)` is an integral over `t = -i s` that converges with 30 to 50 nodes. This includes the threshold of two deuterons (-4.45 MeV) and the energies up to 2.2 MeV above the
threshold of the breakup into a deuteron, a proton, and a neutron. The poles and the cuts of the bound states are obtained from the linear equation and not from the integral, so that `epsilon` is only required there.

**Tests.** The kernel agrees with the evolution of all amplitudes to `1e-9`. The correlators with and without the exchange terms, the matrix of the resolvent at `z = -4 + i MeV`, and the lowest energy in a trap agree with exact
calculations with all amplitudes of four nucleons. No operator is truncated.

**Correlator in real time.** The trapezoidal rule and the extrapolation in `dt^2` are used. The error is relative to `C(0)`, and `conn` is the largest connected correlator.

| `N_r` | `l_max` | `T` (MeV^-1) | coefficients of `f` | all amplitudes | `conn` | error |
|---|---|---|---|---|---|---|
| 4 | 1 | 0.5 | 320 | 65,536 | 0.14 | 3e-6 |
| 3 | 2 | 0.4 | 378 | 531,441 | 0.087 | 3e-5 |
| 6 | 3 | 0.2 | 6,480 | 8.5e7 | 0.011 | 2e-4 (from `dt`) |

The function `f` has 2.4e5 coefficients for `N_r = 12` and `l_max = 6`, compared with 3.0e7 states with `L = 0`, and 2.8e6 for `N_r = 15` and `l_max = 12`, compared with 1.6e9. In real time `f` is stored at all times, and the number of applications of the
kernel increases with the square of the number of steps. At one energy a single vector is required.

**Two deuterons in a harmonic trap.** A trap that acts on each nucleon does not change the product form, and the center of mass is separated in the continuum. The shift of the energy from the exchange terms gives `k cot(delta)`. `a_eff = -1/(k cot(delta))` is taken at the energy of the level and is
not extrapolated to zero energy. The expected scattering length is `0.6 a_t = 2.6 fm` at zero range. The coupling is `C(L, r_n)`.

| `a` (fm) | `N_r` | `l_max` | trap (MeV) | energy of two free deuterons (MeV) | continuum | `a_eff` (fm) |
|---|---|---|---|---|---|---|
| 2 | 10 | 4 | 0.5 | -3.04 | -2.92 | 0.26 |
| 2 | 10 | 6 | 0.5 | -2.98 | -2.92 | 2.33 |
| 2 | 8 | 4 | 1 | -1.78 | -1.34 | 2.15 |
| 2 | 10 | 4 | 1 | -1.78 | -1.34 | 2.15 |
| 2 | 8 | 6 | 1 | -1.77 | -1.34 | 2.87 |
| 2 | 10 | 6 | 1 | -1.77 | -1.34 | 2.87 |
| 2 | 8 | 8 | 1 | -1.76 | -1.34 | 2.99 |
| 2 | 8 | 4 | 2 | 0.53 | 1.92 | 2.64 |
| 2 | 10 | 4 | 2 | 0.53 | 1.92 | 2.64 |
| 2 | 8 | 6 | 2 | 0.52 | 1.92 | 3.03 |
| 2 | 10 | 6 | 2 | 0.52 | 1.92 | 3.03 |
| 2 | 8 | 8 | 2 | 0.51 | 1.92 | 3.05 |
| 1.5 | 10 | 6 | 1 | -1.65 | -1.34 | 2.90 |
| 1.5 | 8 | 4 | 2 | 0.93 | 1.92 | 2.73 |
| 1.5 | 10 | 6 | 2 | 0.94 | 1.92 | 3.00 |

- For a trap of 1 MeV, `a_eff` is 2.15, 2.87, and 2.99 fm for `l_max = 4`, 6, and 8 at `a = 2 fm`, and 2.90 fm for `l_max = 6` at `a = 1.5 fm`. The wall changes it by 0.003 fm between `N_r = 8` and 10. The results for `l_max >= 6` with traps of 1 and 2 MeV are 10 to 18 percent above 2.6 fm.
- The energy of two free deuterons on the lattice is 0.06 to 1.4 MeV below that of the continuum, and for traps of 1 and 2 MeV this is of the same size as the shift. Only the difference of the two levels is used, and the cancellation of this error is not controlled. For a trap of 0.5 MeV the shift is too small for a result.
- With the coupling `C(r_n)` in place of `C(L, r_n)`, `a_eff` is 6.7 fm for `l_max = 4`. Therefore, `C(L, r_n)` is required, as for the neutron and the deuteron.
- This is a test of the equation and not a RESOS result. The LSZ reduction for two deuterons is not done.

**One pion exchange.** The reduction to `f` requires an interaction at one point. For one pion exchange the following was considered.

- Number of separable terms (`scripts/ope_separable.py`, `data/explore_ope_separable.csv`). If `V_pi` is a sum of separable terms in the relative motion, each term gives one function of the type `f`. At the energy of the deuteron and `R_0 = 1.2 fm`, the number of eigenvalues of
  `G_0 V_pi` above 0.1, 0.03, and 0.01 is 1, 1, and 2 for 1S0, and 5, 11, and 21 for 3S1-3D1. The largest ones for 3S1-3D1 are -0.78 and 0.69, so that the Born series converges slowly. The other partial waves were not computed.
- Each separable term has a finite size, so that the kernel contains additional integrals over the relative position of the pair. This cost was not estimated.
- The tensor force couples `S = 2`, `L = 0` to `S = 0`, 1, and 2 with `L = 2` and `J = 2`. Therefore, the triton-proton and 3He-neutron channels are open in this channel at the threshold of two deuterons. One pion exchange also acts between two protons, and a three-body interaction can contribute.

**Next steps (not decided).** The LSZ reduction with the resolvent at energies below zero, the elastic amplitude, and `1 - |S_0|^2` above 2.22 MeV with contact interactions. For one pion exchange, the separable form should be tested for two nucleons, and then for the neutron and the deuteron, before four nucleons.

### LSZ reduction with the integral equation, stopped

The LSZ reduction for `S = 2` was started with the integral equation (`rlm3d/dd_lsz.py`, `rlm3d/four_body_continuum.py`) and was stopped, since this
equation is not a propagation of operators and does not measure the accuracy or the cost of the propagation. Neither module has tests.

- In the continuum at zero range the scattering length is `0.60 a_t`, and `|S|` is about 0.95 at 6 MeV with an uncertainty of a few percent.
- On the lattice no amplitude was obtained. The values change strongly with `N_r` and with the interpolation in the momentum. The energy of a deuteron depends on the angular momentum `L` of its
  center of mass. For `a = 2 fm`, `N_r = 10`, and `l_max = 4` the lowest energy is -2.63 MeV for `L = 0`, in place of -2.22 MeV.

Anthony chose to continue with the propagation of the product of four operators `c` (next section).

### Propagation of the product of four annihilation operators (2026-12-23)

The code is `rlm3d/dd_propagation.py`, with `tests/test_dd_propagation.py`, `scripts/measure_dd.py`, and `data/explore_dd_propagation.csv`. `<0| O(t)` is propagated with the fast engine for `S = 2`, `omega = 0`, and `C(L, r_n)`.

**Relation to a state vector.** The stored products are `c c c c`, and their coefficients are the amplitudes of the bra `<0| O(t)` in the space of four nucleons. Without a cutoff this is the evolution of a state vector in one sector of fixed
particle number, as stated in "Results of Stage 5". With the cutoff it is a sparse state vector with amplitude truncation. It is not a test of the propagation of Majorana monomials or of an operator that contains `c^dag`.

**Tests.** The correlators agree with all amplitudes of `FourNucleons` with and without the exchange and with `omega = 4 MeV` (`1e-9`), and with the integral equation (`1e-4`). The disconnected correlator from two separate evolutions of `c c` agrees with the
propagation in the space of four nucleons at equal `dt` (`1e-11`), and the error of `dt` is quadratic. The Fourier transform of the connected correlator at the threshold has an error of at most 1.2 percent for `dt = 0.01 MeV^-1`, for the sizes `N_r = 4` and 6 with `l_max = 1` and `N_r = 4` with `l_max = 2`.

**Number of coefficients.** `a = 2 fm`, `dt = 0.01`, `T = 1 MeV^-1`, and `epsilon = 4 MeV`. The cutoff is applied after every Trotter step. The table gives the largest number of stored coefficients divided by the number of coefficients that are allowed by the symmetries,
for an error of 10 and 1 percent of the Fourier transform of the connected correlator at the threshold (interpolated in `delta`).

| `l_max` | `N_r` | allowed coefficients | 10 percent | 1 percent |
|---|---|---|---|---|
| 1 | 4 | 2.1e3 | 0.77 | 0.95 |
| 1 | 6 | 1.1e4 | 0.56 | 0.96 |
| 1 | 8 | 3.6e4 | 0.57 | 0.94 |
| 1 | 10 | 9.0e4 | 0.38 | 0.93 |
| 1 | 12 | 1.9e5 | 0.32 | 0.91 |
| 2 | 4 | 3.4e4 | 0.72 | 0.91 |
| 2 | 6 | 1.8e5 | 0.74 | 0.93 |
| 2 | 8 | 5.6e5 | 0.58 | 0.91 |
| 3 | 4 | about 2.5e5 | about 0.6 | about 0.9 |

- For an error of 1 percent about 90 percent of the coefficients or more are required at every size. For 10 percent the fraction decreases with `N_r`, but the number of coefficients increases. Therefore, the cutoff does not reduce the cost by an order of magnitude at these sizes.
- For `l_max = 3` the column `nonzero` of the file contains 5.1e5 coefficients, and about half of them are rounding errors that are forbidden by a symmetry. The fractions in the table are corrected by a factor of two.
- The cutoff after every rotation requires more coefficients than the cutoff after every step at equal error, and its error increases if `dt` is reduced at fixed `delta`.
- If the disconnected correlator is propagated with the same cutoff in place of the exact one, the errors do not cancel. For small `delta` the error is larger by a factor of about 2 to 8.
- The error at a fixed energy does not include the error from `T`, `N_r`, and `l_max`. These sizes do not give a phase shift.

### Products of separately evolved pairs (2026-12-24)

Anthony proposed to evolve products of `c` and `c^dag` separately and to multiply them for the correlators of larger nuclei. The code is `rlm3d/pair_blocks.py`, with `tests/test_pair_blocks.py`, `scripts/measure_pair_blocks.py`,
`scripts/measure_three_pairs.py`, `data/explore_pair_blocks.csv`, and `data/explore_three_pairs.csv`. The channel has all spins up and `omega = 0`.

**Method.** The block `B(t)` is the evolved product `c c` of a proton and a neutron at one radius. It contains terms with `r` operators `c` and `r - 2` operators `c^dag`, where `r` is the rank. For two pairs the ranks 2, 3, and 4 are complete. The blocks are evolved exactly,
and the truncation is applied before the multiplication. Therefore, the results are lower estimates of the cost for a propagation with a cutoff. With `form = half` the correlator is `<0| O(t/2)` times its transpose, which is the product of the evolved operators `c c` and
`c^dag c^dag`.

**Tests.** The product of all ranks agrees with the exact evolution of four nucleons (`1e-11`) for both forms, and the products with the ranks 2 and 3 agree with `rlm3d/factorized.py`. For three pairs the product with the rank 6 is exact.

**Cutoff of the coefficients for two pairs.** The table gives the number of coefficients of all blocks and the number of amplitudes of the exact state of four nucleons for an error of 10 and 1 percent of the largest connected correlator up to `T = 1 MeV^-1` (`form = full`, interpolated in `delta`, `a = 2 fm`).

| `l_max` | `N_r` | all coefficients | blocks, 10 percent | blocks, 1 percent | state, 10 percent | state, 1 percent |
|---|---|---|---|---|---|---|
| 0 | 8 | 4.3e5 | 5.9e3 | 6.6e4 | 13 | 61 |
| 0 | 12 | 7.8e6 | 3.8e3 | 7.3e4 | 6 | 34 |
| 1 | 2 | 9.4e4 | 8.0e3 | 1.3e4 | 42 | 1.0e2 |
| 1 | 3 | 1.7e6 | 1.1e5 | 3.0e5 | 1.6e2 | 4.9e2 |
| 1 | 4 | 1.3e7 | 8.6e5 | 4.6e6 | 4.5e2 | 1.6e3 |

- The blocks require 100 to 3000 times more coefficients than the state of four nucleons. For `l_max = 1` the number increases by a factor of 15 for 1 percent if `N_r` is increased from 3 to 4. Most of the coefficients have rank 4.
- The form `half` does not reduce the number of coefficients at equal error in time.

**Blocks of two pairs in a system of three pairs.** The operators with the ranks up to 4 are complete for two pairs, and they do not depend on the number of nucleons. The table shows the error of the correlator of three pairs, divided by `C(0)`, for `l_max = 0`, and the error of the Fourier transform at the threshold with
`epsilon = 4 MeV`, divided by the exact value. The error of rank 2 is a measure of the effect of the interaction and exchange between the pairs beyond the overlap with the source.

| `a` (fm) | `N_r` | form | rank | `t <= 0.1` | `t <= 0.2` | `t <= 0.5` | `t <= 1` | Fourier |
|---|---|---|---|---|---|---|---|---|
| 2 | 5 | half | 2 | 0.14 | 0.20 | 0.26 | 0.46 | 0.14 |
| 2 | 5 | half | 4 | < 1e-4 | 0.003 | 0.23 | 1.7 | 0.056 |
| 2 | 8 | half | 2 | 0.13 | 0.18 | 0.18 | 0.18 | 0.15 |
| 2 | 8 | half | 3 | 0.029 | 0.17 | 0.35 | 0.35 | 0.040 |
| 2 | 8 | full | 4 | 0.0016 | 0.044 | 0.28 | 0.39 | 0.16 |
| 2 | 8 | half | 4 | < 1e-4 | 0.0026 | 0.20 | 0.36 | 0.012 |
| 2 | 10 | half | 4 | < 1e-4 | 0.0026 | 0.20 | 0.34 | 0.018 |
| 3 | 6 | half | 4 | < 1e-4 | 0.0002 | 0.040 | 0.82 | 0.010 |

- The cutoff of the rank is an expansion for short times. With rank 4 the correlator is accurate up to `t = 0.2 MeV^-1`, and the error is of the order of the correlator at `t = 0.5 MeV^-1` or later. The form `half` increases the time that is reached by a factor of about 2.
- For `N_r >= 8` the Fourier transform with rank 4 and the form `half` has an error of 1 to 2 percent, which is about a tenth of the effect of the interaction between the pairs. The factor `exp(-epsilon t)` with `epsilon = 4 MeV` suppresses the times with a large error, so that a smaller `epsilon` is expected to increase the error.
- For `l_max = 1` only `N_r = 2` was computed for three pairs, and the error of rank 4 in the form `half` is 0.07, which is equal to that of rank 2. This box has a radius of 6 fm and contains six nucleons.
- For `N_r = 5` and 6 the Fourier transforms with `dt = 0.05` and 0.025 differ by up to 0.02. For `N_r = 10` the step is `dt = 0.1`.
- No LSZ reduction was done, and the cost of a multiplication without the storage of the state of all nucleons is not known.

### Dependence on epsilon and on the number of pairs (2026-12-24)

The code is `rlm3d/pair_powers.py`, with `tests/test_pair_powers.py`, `scripts/measure_pair_powers.py`, `data/explore_pair_powers.csv`, and the correlators in `data/explore_pair_powers_*.npz`. The operator is `B^N` with one smeared pair operator `B`. The coefficients of `B(t)` up to a cutoff of the
rank are evolved exactly, and the correlator is `<0| O(t/2)` times its transpose. The states are stored for increasing modes, which allows four pairs (`A = 8`) for 12 modes of each species.

**Tests.** For two and three pairs the products agree with `NucleonPairs` for the ranks 2 to 5 (`1e-10`), and for four pairs the product of all ranks agrees with the exact evolution.

**Error of the Fourier transform** at the threshold of `N` deuterons with the evolution time `4/epsilon`, divided by the exact value, for the rank 4. This rank is exact for `N = 2`.

| `a` (fm) | `l_max` | `N_r` | `N` | `epsilon = 8` | 4 | 2 | 1 MeV |
|---|---|---|---|---|---|---|---|
| 2 | 0 | 8 | 3 | 0.003 | 0.012 | 0.064 | 0.35 |
| 2 | 0 | 8 | 4 | 0.003 | 0.020 | 0.61 | 76 |
| 2 | 0 | 12 | 3 | 0.003 | 0.010 | 0.045 | 0.17 |
| 2 | 0 | 12 | 4 | 0.003 | 0.016 | 0.19 | 2.0 |
| 3 | 0 | 8 | 3 | 0.001 | 0.010 | 0.081 | 0.31 |
| 3 | 0 | 8 | 4 | 0.002 | 0.029 | 4.3 | 14 |
| 2 | 1 | 3 | 3 | 0.003 | 0.006 | 0.034 | 0.091 |
| 2 | 1 | 3 | 4 | 0.006 | 0.024 | 0.40 | 4.7 |
| 2 | 1 | 4 | 3 | 0.001 | 0.010 | | |

For rank 2 the values are 0.06 to 0.09, 0.09 to 0.16, 0.10 to 0.27, and 0.12 to 0.52 for the same systems and values of `epsilon`.

**Four pairs with higher ranks**, `a = 3 fm`, `l_max = 0`, and `N_r = 6`. `t_10` is the first time with an error above `0.1 C(0)`.

| rank | `t_10` (MeV^-1) | `epsilon = 8` | 4 | 2 | 1 MeV | largest error up to 4 MeV^-1 |
|---|---|---|---|---|---|---|
| 2 | 0.15 | 0.066 | 0.11 | 0.14 | 0.31 | 3.8 |
| 3 | 0.2 | 0.022 | 0.067 | 0.83 | 31 | 4.8e2 |
| 4 | 0.55 | 0.002 | 0.029 | 2.9 | 41 | 1.4e3 |
| 5 | 0.6 | 0.001 | 0.012 | 1.8 | 24 | 1.1e3 |
| 6 | 1.1 | < 1e-4 | 0.002 | 0.24 | 0.20 | 89 |
| 7 | 1.2 | < 1e-4 | 0.001 | 0.054 | 0.21 | 13 |

- For `epsilon >= 4 MeV` the operators with rank 4 give the correlators of three and four pairs with an error of 1 to 3 percent. The error increases by a factor of 1.6 to 4 from three to four pairs.
- For `epsilon <= 2 MeV` the error is 3 to 8 percent for three pairs at 2 MeV and is larger than 19 percent for four pairs. At 1 MeV the result for four pairs is not usable.
- The operators with a cutoff of the rank are not related to the original ones by a unitary transformation. The product is therefore not bounded, and its error exceeds `C(0)` by up to three orders of magnitude at late times.
- The time with an accurate correlator increases slowly with the rank. All ranks up to 8 are required for four pairs at `epsilon = 1 MeV`.
- For `l_max = 1` with `N_r = 3` and 4, the error of rank 4 is a factor of 4 to 15 smaller than that of rank 2 at `epsilon = 4 MeV`. The result for `N_r = 2` in the previous section is not representative.
- The steps are `dt = 0.05 MeV^-1`, and 0.1 for `l_max = 1` with `N_r = 4`. With `dt = 0.025` for `a = 2 fm` and `N_r = 8`, the errors of rank 4 at `epsilon = 4 MeV` are 0.011 and 0.014 in place of 0.012 and 0.020 for three and four pairs,
  and at 2 MeV they are 0.053 and 0.52 in place of 0.064 and 0.61. The rank 2 values for four pairs change by up to 40 percent. Therefore, the tables give the size of the error and not its precise value.
- The settled value for two nucleons is `epsilon = 2 MeV`, and for the neutron and the deuteron it is 1 MeV. Therefore, the products with rank 4 cannot be used at these values for four pairs.

**Options for the next step (not decided).** (1) An extrapolation in `epsilon` from 4 to 8 MeV, tested first with two pairs. (2) A form of the product that remains bounded, for example an exponential of the connected parts. (3) Evolution in imaginary time or at energies
below the thresholds, for which late times are suppressed. Anthony decided on 2026-12-24 that only evolution in real time is studied, and imaginary time is not used.

### Truncation of the exponent (2026-12-24)

The code is `rlm3d/pair_exponent.py`, with `tests/test_pair_exponent.py`, `scripts/measure_pair_exponent.py`, and `data/explore_pair_exponent.csv`. A segment of length `tau` is evolved with
`U_0(tau/2) exp(-i [K_2 + K_3 + K_4]) U_0(tau/2)`, where `U_0` is the exact evolution without interaction and `K_k` acts on `k` nucleons. `K_2` is obtained from the exact evolution of two nucleons, and `K_3` and `K_4`
from three and four nucleons after the subtraction of the terms with fewer nucleons. Every truncation is unitary. The comparison is the symmetric Trotter step with exact `U_0`, which has the contact interaction in place of `K_2`
and the same cost per segment. The state of all nucleons is stored, so that this is a test of the accuracy and not a reduction of the cost.

**Tests.** The evolution is exact for two nucleons with `K_2` and for four nucleons with `K_2`, `K_3`, and `K_4`. The norm is conserved, and the error decreases as `tau^2` with `K_2` and as `tau^4` with `K_3`.

**Fixed number of segments for every `t`.** Error of the Fourier transform at the threshold for four pairs, divided by the exact value, with `l_max = 0` and `N_r = 6`.

| `a` (fm) | segments | form | `epsilon = 8` | 4 | 2 | 1 MeV |
|---|---|---|---|---|---|---|
| 3 | 2 | Trotter | 0.002 | 0.010 | 0.006 | 0.001 |
| 3 | 2 | `K_2` | 0.002 | 0.008 | 0.031 | 0.17 |
| 3 | 8 | Trotter | 1e-4 | 3e-4 | 0.004 | 0.008 |
| 3 | 8 | `K_2` | 7e-5 | 2e-4 | 0.002 | 0.003 |
| 2 | 2 | Trotter | 0.002 | 0.004 | 0.011 | 0.008 |
| 2 | 2 | `K_2` | 0.005 | 0.054 | 0.21 | 0.34 |
| 2 | 8 | Trotter | 5e-4 | 0.011 | 0.012 | 0.005 |
| 2 | 8 | `K_2` | 4e-4 | 0.007 | 0.008 | 0.036 |

**Fixed length of the segments.** The same error for four pairs.

| `a` (fm) | `l_max`, `N_r` | `tau` (MeV^-1) | form | `epsilon = 8` | 4 | 2 | 1 MeV |
|---|---|---|---|---|---|---|---|
| 2 | 0, 6 | 0.1 | Trotter | 0.097 | 0.15 | 0.18 | 0.20 |
| 2 | 0, 6 | 0.1 | `K_2` | 0.007 | 0.013 | 0.014 | 0.028 |
| 2 | 0, 6 | 0.1 | `K_2 + K_3` | 6e-4 | 0.001 | 6e-4 | 0.001 |
| 2 | 0, 6 | 0.05 | Trotter | 0.019 | 0.020 | 0.019 | 0.016 |
| 2 | 0, 6 | 0.05 | `K_2` | 5e-4 | 0.002 | 0.003 | 0.005 |
| 2 | 0, 6 | 0.05 | `K_2 + K_3` | 6e-5 | 8e-5 | 1e-4 | 2e-4 |
| 1.5 | 0, 6 | 0.025 | Trotter | 0.018 | 0.021 | 0.021 | 0.013 |
| 1.5 | 0, 6 | 0.025 | `K_2` | 0.003 | 0.001 | 0.025 | 0.079 |
| 2 | 1, 2 | 0.025 | Trotter | 0.009 | 0.008 | 0.005 | 0.008 |
| 2 | 1, 2 | 0.025 | `K_2` | 0.006 | 0.007 | 0.011 | 0.018 |

- A small number of long segments does not require the exponent. With two segments the Trotter step gives equal or smaller errors than `K_2` for `epsilon <= 2 MeV`. The errors of the correlator reach 0.5 to 0.9 of `C(0)` for both, and the Fourier transform is dominated by early times,
  so that these small values are not a test of the late times.
- The error of the correlator is below `0.1 C(0)` up to `4 MeV^-1` only for short segments. For `K_2` and four pairs, this requires `tau` of 0.1 MeV^-1 for `a = 3 fm`, 0.025 for `a = 2 fm`, and 0.0125 for `a = 1.5 fm`, which is approximately 40, 160, and 320 segments. For `l_max = 1` and `N_r = 2` it requires 0.00625, or 640 segments.
- `K_2` is of the same order in `tau` as the Trotter step. For `a = 2 fm` and `l_max = 0` its Fourier error is smaller by a factor of 2 to 65 for `tau <= 0.1 MeV^-1`. For four pairs at `epsilon <= 2 MeV`, it is larger than that of the Trotter step
  for `a = 1.5 fm` with `tau <= 0.025 MeV^-1` and for `l_max = 1` with `tau <= 0.025 MeV^-1`. The largest error of the correlator of four pairs is larger than that of the Trotter step by a factor of 1.2 to 1.7 for `l_max = 0` and `tau <= 0.025 MeV^-1`. It is smaller by a factor of 3 for two pairs.
- With `K_3` the error is reduced by a further factor of 8 to 30 at `a = 2 fm` for four pairs, and segments of 0.1 MeV^-1 have an error of 0.1 percent. `K_3` contains matrix elements between all states of three nucleons, and it was tested only for `l_max = 0`.
- The logarithm is not continuous when a phase reaches `pi`, which occurs for `tau` of about 0.2 to 0.4 MeV^-1. For segments of 0.1 MeV^-1 or less at `a >= 2 fm` this does not occur.
- The run with `l_max = 1` and `N_r = 3` was stopped at the time limit. It contains the Trotter step for two and three pairs and `K_2` for two pairs with `tau = 0.05 MeV^-1`.

**Consequence.** The truncated exponent removes the growth of the error at late times, but it is an improved Trotter step and not an evolution with a few long segments. An auxiliary field representation would contain 40 to 640 segments, and the oscillating
phases of the fields are expected to be severe in real time. This has not been measured. `K_3` cannot be represented with fields that couple to one-body operators in the same way as `K_2`.

### Scattering length from a fit at complex energies (2026-12-24)

The products of pairs with rank 4 are accurate only for `epsilon >= 4 MeV`. This test determines whether the scattering length of two nucleons can be obtained at these values. The code is `fit_effective_range` in `rlm3d/estimator.py`,
with a test in `tests/test_estimator.py`, `scripts/fit_complex_energy.py`, and `data/explore_complex_energy.csv`. The function `p cot(delta) = -1/a_s + r_e p^2/2 + ...` is fitted with real coefficients to the values at the complex
energies `E + i epsilon` (`p_cot_delta_complex`). The energies are 0 to 10 MeV in steps of 2 MeV. The exact correlator is used with `a = 1 fm`, `l_max = 16`, `omega = 4 MeV`, and a wall at 24 fm, and errors are added to it.

**Without errors.** The order is the largest power of `p^2`. The targets are 5.42 fm and -23.7 fm.

| channel | order | `epsilon = 1` | 2 | 4 | 8 | 4, 6, and 8 MeV |
|---|---|---|---|---|---|---|
| 3S1, `a_s` (fm) | 0 | 5.10 | 5.31 | 5.47 | 5.73 | 5.58 |
| 3S1, `a_s` (fm) | 1 | 5.20 | 5.42 | 5.67 | 5.92 | 5.77 |
| 1S0, `-1/a_s` (fm^-1), target 0.042 | 0 | 0.029 | 0.038 | 0.044 | 0.052 | 0.047 |
| 1S0, `-1/a_s` (fm^-1), target 0.042 | 1 | 0.035 | 0.044 | 0.053 | 0.059 | 0.055 |

**With errors**, for `epsilon = 4, 6, and 8 MeV`, `T = 4/epsilon`, and order 1.

| error | 3S1, `a_s` (fm) | 1S0, `-1/a_s` (fm^-1) |
|---|---|---|
| none | 5.78 | 0.056 |
| 3 percent, common to all energies | 5.77 (5.43 to 6.16) | 0.056 +- 0.014 |
| 3 percent, independent | 5.78 (5.69 to 5.88) | 0.056 +- 0.004 |
| error of three pairs, rank 4 (up to 1.9 to 2.0 percent of `G`) | 5.82 | 0.057 |
| error of four pairs, rank 4 (up to 3.4 to 3.6 percent of `G`) | 5.78 | 0.056 |

- An error of 3 percent of the correlator changes `a_s` in 3S1 by about 6 percent if it is common to all energies, and by 2 percent if it is independent. The ratio `|G/T|` is close to one, so that the first term of the amplitude does not increase the error. In 1S0 the change of `-1/a_s`
  is similar, and `a_s` has an interval of -24 to -14 fm, since `1/a_s` is small.
- The measured errors of the products of three and four pairs, multiplied by the correlator of two nucleons at `t = 0`, change `a_s` by less than 1 percent in 3S1. This is not an error estimate for more nucleons, since the correlators are different.
- The largest error is from the lattice and increases with `epsilon`. For 3S1, `epsilon = 4, 6, and 8 MeV`, and order 1, the fit gives 7.25 fm for `a = 2 fm` with `l_max = 12`, 5.77 fm for `a = 1 fm`, and 5.67 fm for `a = 0.75 fm` with a wall at 18 fm.
  At `epsilon = 2 MeV` the values are 5.56, 5.42, and 5.47 fm.
- With energies from -10 to 10 MeV the results are closer to the target (5.51 fm for 3S1). This range contains the energy of the tuning at -5 MeV, so that this is not an independent test.
- Control. The couplings are tuned to `a_s`, and they were therefore multiplied by 0.9 and 1.1, for which `a_s` is not an input. The change of `-1/a_s` between `epsilon = 2 MeV` and `epsilon = 4, 6, and 8 MeV` for order 1 is 0.009 and -0.001 fm^-1 in 3S1, and 0.008 and -0.044 fm^-1 in 1S0.
  The scattering lengths in 3S1 are -4.14 and -3.99 fm for the factor 0.9, and 2.02 and 2.01 fm for 1.1. In 1S0 with 1.1 they are 4.1 and 3.5 fm, and the fits at `epsilon = 1 MeV` depend on the range of the energies (2.6 to 4.8 fm).

**Limit for bound states.** The function `p cot(delta)` of two nucleons with a contact interaction has no singularity near the threshold. This is not the case for deuterons. For the neutron and the deuteron, the exchange of a nucleon gives a singularity at
`E = -B_d/3 = -0.74 MeV` relative to the threshold, and the breakup threshold is at `E = B_d = 2.22 MeV`. For two deuterons the breakup threshold is also at 2.22 MeV. The series in `p^2` converges only for `|E + i epsilon|` below the nearest singularity, and `epsilon >= 4 MeV` is outside of
this range. Therefore, the result for two nucleons does not show that the fit is valid for neutron-deuteron or deuteron-deuteron scattering, and a function that contains these singularities is likely required.

### Neutron-deuteron scattering length from fits at complex energies (2026-12-24)

The fit of the previous section is applied to the quartet channel. The amplitude at `E + i epsilon` is that of the STM equation in the continuum (`rlm3d/three_body_continuum.py`), so that there is no error from a lattice. The code is `scripts/fit_nd_complex_energy.py`,
with `conformal_variable` and `fit_real_coefficients` in `rlm3d/estimator.py`, tests in `tests/test_estimator.py`, and `data/explore_nd_complex_energy.csv`. The exact scattering length of this theory is 5.09 fm. Three forms with real coefficients are compared.

- `power`: powers of the energy. It is the fit of the previous section.
- `conformal`: powers of the variable `w(z)` that maps the plane with the cuts from the exchange (`E <= -B_d/3`) and from the breakup (`E >= B_d`) onto the unit disk.
- `singular`: powers of the energy and two further terms, the logarithm of the exchange of a nucleon and `(B_d - z)^2 log(B_d - z)` for the breakup.

**Scattering length in fm without errors**, for energies of 0 to 10 MeV in steps of 2 MeV.

| form | order | `epsilon = 1` | 2 | 4 | 8 | 4, 6, and 8 MeV | largest residual of the last column (fm^-1) |
|---|---|---|---|---|---|---|---|
| `power` | 1 | 4.97 | 4.87 | 4.83 | 5.11 | 4.93 | 0.027 |
| `power` | 2 | 4.98 | 4.87 | 4.75 | 4.70 | 4.71 | 0.007 |
| `power` | 3 | 5.00 | 4.91 | 4.81 | 4.74 | 4.76 | 0.005 |
| `conformal` | 2 | 4.87 | 4.50 | 3.65 | 2.28 | 3.31 | 0.046 |
| `conformal` | 3 | 5.07 | 4.97 | 4.62 | 3.83 | 4.73 | 0.032 |
| `singular` | 1 | 5.08 | 4.97 | 4.50 | 7.69 | 4.86 | 0.027 |
| `singular` | 2 | 5.12 | 5.15 | 5.17 | 5.01 | 5.15 | 0.002 |
| `singular` | 3 | 5.11 | 5.14 | 5.17 | 5.09 | 5.19 | 0.0005 |

**With errors of the amplitude**, for `epsilon = 4, 6, and 8 MeV`. The intervals contain 68 percent of the draws.

| form | order | 1 percent, independent | 3 percent, independent | 3 percent, common |
|---|---|---|---|---|
| `power` | 2 | | 4.63 to 4.79 | 4.51 to 4.93 |
| `singular` | 2 | 4.98 to 5.35 | 4.65 to 5.78 | 4.72 to 5.65 |
| `singular` | 3 | 5.00 to 5.39 | 4.65 to 5.84 | 4.65 to 5.82 |

- The powers of the energy do not converge to the exact value for `epsilon >= 4 MeV`. The scattering length is too small by 3 to 8 percent, and the results of the orders 2 to 4 agree with each other within 2 percent. Therefore, the agreement of different orders does not show this error.
  The effect of the singularities on `k cot(delta)` is smaller than was expected in the previous section.
- The form `singular` with order 2 or 3 gives the exact value within 2 percent for `epsilon = 4, 6, and 8 MeV`, and the residual is smaller by a factor of 5 to 10 than that of `power` with the same order. It has more parameters, and its orders 0 and 1 are not accurate.
- With `singular` an error of 3 percent of the amplitude gives an uncertainty of 11 percent of the scattering length, and an error of 1 percent gives 4 percent. For `power` it is 2 to 4 percent, which is smaller than its error without noise for independent errors.
- The form `conformal` is not usable. The energies of the fit are mapped to `|w|` up to 0.95, next to the edge of the disk, and the coefficients are not determined.
- The third form was added after the results of the first two were known. Its two terms follow from the known singularities and not from a fit to the scattering length, and it was not changed after its results were obtained.
- The error is that of the connected amplitude. The errors of the correlators are increased by the subtraction of the disconnected part and by the LSZ reduction. This increase, the lattice error at a large `epsilon`, and the interpolation to the momentum of the energy are not included.

**Consequence.** For the neutron and the deuteron, `epsilon` of 4 to 8 MeV contains the information on the scattering length if the singularities are included in the fit. The amplitude has to be accurate to about 1 percent for an uncertainty of 4 percent.

### Errors of the correlators in the LSZ reduction at a large epsilon (2026-12-24)

The previous section used the amplitude at the momentum of the energy, with errors added to this amplitude. Here the errors are added to the full correlators of the neutron and the deuteron on the lattice of Stage 12 (`C(L, r_n)`, `omega = 1 MeV`, `l_max = 12`), and the amplitude is obtained with the
LSZ reduction and the interpolation of Stage 12. The code is `scripts/nd_correlator_errors.py`, with `tests/test_nd_correlator_errors.py`, `data/explore_nd_correlator_errors.csv`, and the Lanczos coefficients in `data/explore_nd_lanczos_*.npz`. The lattices are `a = 2 fm` with walls at 18 and 24 fm, and `a = 1.5 fm` with
a wall at 18 fm.

**Results for `a = 2 fm` and a wall at 24 fm**, for energies of 0 to 2 MeV and the five momenta up to 0.40 fm^-1. The sixth momentum was not used, since its pole was not found (`Z = 0.05`). All relative errors are in percent.

| | `epsilon = 1` | 2 | 4 | 4, 6, and 8 MeV |
|---|---|---|---|---|
| full over connected correlator, equal momenta | 6.3 | 8.8 | 13 | 20 |
| amplitude at fixed momenta, 1 percent error of the full correlator | 5 | 9 | 21 | 41 |
| amplitude at fixed momenta, 1 percent error of the connected correlator | 1.3 | 1.3 | 1.2 | 1.2 |
| amplitude at fixed momenta, error of the lattice | 6 | 5 | 5 | 5 |
| amplitude at the momentum of the energy, exact continuum input (largest error) | 1.5 | 4.5 | 41 | 310 |
| amplitude at the momentum of the energy, 1 percent error of the full correlator | 39 | 150 | 1200 | > 10^4 |
| amplitude at the momentum of the energy, 1 percent error of the connected correlator | 7 | 17 | 73 | 290 |

- First increase. For equal momenta the full correlator contains the disconnected part, which is larger than the connected part by a factor that increases with `epsilon`. An error of 1 percent of the full correlator is an error of 21 percent of the amplitude at `epsilon = 4 MeV`. The time-dependent errors of the products of three and
  four pairs with rank 4, with a median size of 0.3 and 0.2 percent of the full correlator at `epsilon = 4 MeV`, give 6 and 3 percent. This increase does not occur if the connected correlator is computed directly.
- Second increase. The correlators are computed for real momenta, and the momentum of the energy is complex, `(0.27 + 0.24 i) fm^-1` at `E = 0.5 MeV` and `epsilon = 4 MeV`. The interpolation fails for `epsilon >= 4 MeV` at `E <= 2 MeV` also with exact amplitudes of the continuum. A scan of the nodes of the interpolation with up to
  ten momenta did not remove this. The smallest combined error with 1 percent errors of the amplitudes was 54 percent for `E = 0.5 MeV` and `epsilon = 4 MeV`, and 15 percent for `E = 5 MeV`. The error with exact input alone was 40 and 6 percent.
- The scattering length cannot be obtained in this way for `epsilon >= 4 MeV`. At `epsilon = 1 MeV` and with an error of 1 percent of the connected correlator, the fit with one power of the energy gives 5.07 fm (4.88 to 5.25), and with 1 percent of the full correlator 5.12 fm (4.40 to 6.50). The exact value is 5.09 fm.
- At `epsilon = 4 MeV` the fit with one power gives 4.89 fm without errors, although the amplitude at the momentum of the energy is wrong by up to 62 percent. This agreement is accidental. Over the three lattices, the numbers of momenta, and the four fits, the values at
  `epsilon = 4 MeV` are between 2.9 and 5.6 fm.
- The amplitudes at fixed momenta have an error of about 5 percent from the lattice at all `epsilon`, so that the large lattice error of two nucleons at a large `epsilon` is not found here.
- An evolution time `T = 4/epsilon` is not sufficient. The largest error of the amplitude at the momentum of the energy is 60 percent at `epsilon = 1 MeV`, and it is larger at the other values.
- An extrapolation of the amplitude at zero momentum in the energy was tested with the continuum and exact input (not in the repository). With powers of the energy, odd powers of the elastic momentum, and the term of the breakup, the scattering length is too small by 15 to 70 percent for `epsilon >= 4 MeV`.

**Correction to the previous section.** The statement that `epsilon` of 4 to 8 MeV contains the information on the scattering length holds only if the amplitude at the complex momentum is known. The correlators do not give this amplitude at a sufficient accuracy.

**Consequence.** The scattering of deuterons requires `epsilon` of about 1 MeV with the present estimator, and the connected correlator has to be computed directly. The products of pairs with rank 4 are accurate for three and four pairs only for `epsilon >= 4 MeV`, and they cannot be used for this purpose. For two pairs rank 4 is complete and has no error at
all times, but its coefficients are more numerous than those of the state of four nucleons (section "Products of separately evolved pairs").

### Number of amplitudes for two deuterons with a fixed total angular momentum (2026-12-24)

The state `<0| O(t)` of two deuterons with `S = 2` is written in a basis of four nucleons with total orbital angular momentum zero, as in Stage 10 for three nucleons. No code for the Hamiltonian in this basis has been written. The numbers of amplitudes were computed with `scripts/count_four_nucleons.py`
(`data/explore_dd_count.csv`). They are exact and agree with an enumeration of the states at small sizes (`tests/test_count_four_nucleons.py`).

| `l_max` | wall (fm), `a = 2 fm` | Fock basis with `M = 0` | total angular momentum zero, no antisymmetry | all symmetries, `T = 0` | memory of three real vectors without antisymmetry (GB) |
|---|---|---|---|---|---|
| 6 | 12 | 6.4e7 | 3.9e6 | 3.2e5 | 0.1 |
| 8 | 12 | 3.7e8 | 1.3e7 | 1.1e6 | 0.3 |
| 8 | 14 | 6.9e8 | 2.5e7 | 2.0e6 | 0.6 |
| 8 | 18 | 1.9e9 | 6.7e7 | 5.6e6 | 1.6 |
| 12 | 14 | 9.0e9 | 1.5e8 | 1.3e7 | 3.6 |
| 12 | 18 | 2.5e10 | 4.1e8 | 3.4e7 | 9.9 |

- Storage. The code for three nucleons stores all amplitudes without the antisymmetry, which is simple and is sufficient here. The antisymmetry of the protons, of the neutrons, and the exchange of both reduces the number by a factor of 8.
- Time. A loop with the estimated number of operations of this Hamiltonian (66 matrix elements for each amplitude, and the hopping) requires 0.5 to 0.7 s for 2.5e7 and 4.2e7 amplitudes with 4 cores. It is not the Hamiltonian, and the real code may be slower by a factor of a few. The Lanczos recursion
  of the correlators of the neutron and the deuteron at `epsilon = 1 MeV` has an error below `1e-4` for 200 steps, and 340 steps were used. With 340 steps, one source at `l_max = 8` and a wall at 14 fm is estimated to require about 4 minutes. The recursion gives the correlator at all real times.
- Required size. It was estimated from the neutron and the deuteron at `omega = epsilon = 1 MeV` (`scripts/scan_nd_size.py`, `data/explore_nd_size.csv`). For `l_max = 8` the scattering length is 5.15 and 5.04 fm for a wall at 18 fm with three and four momenta, 5.03 and 4.95 fm at 16 fm, 4.75 and 4.80 fm at 14 fm, and
  4.41 and 4.48 fm at 12 fm. The same fit gives 4.98 fm for the exact amplitudes, and the scattering length is 5.09 fm. For `l_max = 12` the results change by up to 0.2 fm at 16 fm, where the fourth momentum has a small overlap, and by about 0.1 fm or less otherwise. The effective range is not reproduced at any of these sizes.
- Two deuterons at a relative distance `d` are at `d/2` from the center of mass, and the neutron is at `2 d/3`. Walls at 12 and 14 fm for two deuterons therefore correspond to walls at 16 and 18.7 fm for the neutron and the deuteron. An error of 0.1 to 0.2 fm is expected at these sizes, which is 4 to 8 percent of the expected
  scattering length of 2.6 fm. This is an estimate, since the second deuteron is extended and is also cut off by the wall.
- With `a = 1.5 fm`, `l_max = 8`, and a wall at 15 fm the number of amplitudes without antisymmetry is 1.0e8, so that the dependence on `a` can also be studied.

**Consequence.** Scattering of two deuterons with `S = 2` at `epsilon = 1 MeV` is feasible on the present machine with a fixed total angular momentum. This calculation is an exact reference in real time and not a test of the propagation in the basis `{1, c, c^dag, c^dag c}`. **Proposal, not decided.** The first size is `a = 2 fm`,
`l_max = 8`, and a wall at 14 fm, with walls at 12 and 18 fm, `l_max = 6`, and `a = 1.5 fm` as checks. The channel `S = 2` has no rearrangement, and its only inelastic process is breakup above 2.22 MeV.

### Exact reference for two deuterons (2026-12-24)

**Use of this code.** The exact state of four nucleons is used only as a reference for the propagation methods and is not a method under study (decision of Anthony).

`rlm3d/exact4b.py` contains the Hamiltonian for two protons and two neutrons with `S = 2` and total orbital angular momentum zero, and `rlm3d/dd_estimator.py` contains the LSZ reduction. `scripts/dd_reference.py` saves the Lanczos coefficients in
`data/explore_dd_reference_*.npz`, which determine the correlators at all real times and all complex energies. The parameters are `omega = 1 MeV`, `epsilon = 1 MeV`, and the coupling `C(L, r_n)` fitted to the energy of the deuteron.

- Validation. The first seven moments of the Hamiltonian agree with `rlm3d/dd_propagation.py` to a relative accuracy of `1e-10` for `l_max` of 1 and 2 with and without the penalty, and the correlator in real time agrees to `1e-9`. The largest change of the full correlators at the energies of the fit is `2e-5` if the last 50 steps of the
  Lanczos recursion are removed.
- Cost. One application of the Hamiltonian requires 0.3 s for `a = 2 fm`, `l_max = 8`, and a wall at 14 fm (2.5e7 amplitudes) with 4 cores.
- Operators. Each operator creates two pairs at two points with a Gaussian function of their distance and with the center of mass in the `0s` state. The amplitude is computed at real momenta and is interpolated to the complex momentum of the energy in a variable that contains the singularity of the breakup.

The solution of the equation in the continuum gives `a_dd = 2.59 fm` and an effective range of 0.5 fm with the same fit. The lattice gives the following scattering lengths in fm. The ranges contain fits with four and five momenta below 0.5 fm^-1 and two determinations of the threshold, and `s` is the kinetic energy of the two deuterons divided by its value in
the continuum. Fits with three momenta are in `data/explore_dd_reference.csv` and have a larger spread.

| `a` (fm) | `l_max` | wall (fm) | `s` | degree 1 | degree 2 | degree 3 |
|---|---|---|---|---|---|---|
| 2 | 6 | 12 | 0.54 to 0.54 | 2.1 to 2.2 | 2.6 to 2.7 | 7.1 to 8.8 |
| 2 | 6 | 14 | 0.55 to 0.55 | 2.1 to 2.2 | 2.5 to 3.0 | 3.2 to 3.7 |
| 2 | 6 | 18 | 0.56 to 0.56 | 2.2 to 2.4 | 3.0 to 5.1 | 3.6 to 3.8 |
| 2 | 8 | 12 | 0.53 to 0.53 | 2.1 to 2.2 | 2.5 to 2.6 | 3.3 to 3.4 |
| 2 | 8 | 14 | 0.54 to 0.55 | 2.1 to 2.3 | 2.5 to 2.8 | 3.2 to 4.5 |
| 1.5 | 6 | 12 | 0.64 to 0.65 | 2.1 to 2.2 | 2.6 to 2.7 | 4.7 to 4.9 |
| 1.5 | 8 | 12 | 0.64 to 0.64 | 2.2 to 2.2 | 2.6 to 2.6 | 3.5 to 3.5 |

- The scattering length is consistent with the continuum but is not determined to better than about 1 fm. The effective range is not determined. The results increase as the wall is moved from 12 to 18 fm for `l_max = 6`.
- Kinetic energy. The factor `s` is 0.53 to 0.57 at `a = 2 fm`, compared with 0.77 for the neutron and the deuteron. The mass of the continuum is used in the momentum of the energy, and this lattice error does not decrease sufficiently with the wall or `l_max`. At `a = 1.5 fm` the factor is 0.64.
- Lattice spacing. For `l_max = 8` and a wall at 12 fm, the scattering length changes by at most 0.13 fm between `a = 2 fm` and `a = 1.5 fm` for each fit, which is smaller than the difference between the fits. The spread is therefore not reduced by a smaller lattice spacing at this size.
- Interpolation. The equation in the continuum was also solved for real momenta at the energies of the fit with operators that contain the wavefunction of the deuteron (not in the repository). With these exact amplitudes, the interpolation of degree 1 gives 2.59 to 2.71 fm and the higher degrees give 2.58 to 2.60 fm for the momenta
  of the three walls. The amplitudes of the operators that create pairs at a point differ from these away from the momentum of the energy, so this test does not determine the origin of the spread on the lattice.

**Consequence.** The correlators are exact for the lattice, and they can be used to test the separately evolved products of operators at the same `a`, `l_max`, and wall. The scattering length is not yet an accurate reference. **Proposal, not decided.** Operators that contain the wavefunction of the deuteron are used in place of pairs at a point,
since their amplitudes can be interpolated with an error of about 1 percent in the continuum.

## Analysis of the propagation results and plan of improvements (2026-12-24)

Anthony requested an analysis of the results of the propagation by a team of agents, with the goal of a plan of improvements of the path propagation. One agent studied the efficiency of the code, one studied other operator bases and changes of frame,
one searched the literature, and a fourth agent reviewed their conclusions. The purpose of the project is the test of path propagation. Therefore, a proposal that replaces it with another method (the state of `A` nucleons, tensor networks, Lanczos, Monte Carlo, an integral equation, or imaginary time) is rejected.
This section was written as a proposal. Its decisions were settled later ("Decisions of 2026-12-25").

**Files.** The four reports are in `reports/path_propagation/` (`review.md`, `efficiency.md`, `bases.md`, and `literature.md`). The review contains a verdict for every proposal, the corrections of the reports, and the complete plan. The scripts and logs of the agents are in `reports/path_propagation/scripts/`. They are
not part of the package, they have no tests in `tests/`, and they contain the paths of the cloud session in which they were run. Therefore, the numbers of this section are preliminary measurements and not results of a stage. Each of them has to be repeated with code in the package before it is used.

**Classification of the proposals.** The review uses the classification of "Results of Stage 5" and of "Propagation of the product of four annihilation operators".

- (a) The stored object is an expansion of an operator that is not the state of `A` nucleons (Majorana monomials, or products that contain `c^dag`).
- (b) The stored object is the state of `A` nucleons, in the lattice basis or in a rotated basis, with or without a cutoff. These proposals are rejected as a method.
- (c) Support of the path propagation (speed of an engine, truncation records, and processing of the correlators).

**Conclusion.** No proposal of the three reports and no test of the review gives fewer stored coefficients than the state of `A` nucleons with a controlled error at `epsilon` of 1 to 2 MeV. The expected outcome of the plan below is a measurement of the failure of the Majorana propagation that replaces the
extrapolation of Stage 3, one truncation rule that requires fewer rows than the cutoff `delta`, a truncation record that may indicate the error, and constant factors in the speed of the engines.

**Cause of the failure for Majorana monomials.** For `N` modes, the part of `O(t)` that determines the vacuum correlator of `A` nucleons contains the fraction `2^-(N-A)` of the Hilbert-Schmidt weight, which is 1/64 at 8 modes and `3e-24` at the settled size. Each amplitude of the pair is obtained from
`2^(N-A)` monomials. A rotation of the modes or an interaction picture does not change this fraction. The normal ordering with respect to the vacuum changes it, and this is the basis of Stage 5, which gives the state of `A` nucleons. The fraction was derived by the agent for the bases and checked by the review at 8 modes.
The statement for a rotated frame is an argument, and the number of monomials above `delta` in a rotated frame was not measured.

**Preliminary measurements.** All runs use `a = 2 fm`, `omega = 4 MeV`, 3S1, `C(0) = 1`, and `dt = 0.005 MeV^-1`, with a prototype of a fast engine for Majorana monomials (`scripts/efficiency/fastmaj.py` in the folder of the reports). The errors are those of the correlator against the exact evolution with the same Trotter circuit.

- Prototype. It agrees with `prop_dict.propagate` in 14 cases (correlator to `1.4e-15`, and equal rows, removed rows, and removed weight) and with the exact evolution of the pair without truncation (`3e-14`). The agent for the efficiency measured a speed that is 44 to 59 times that of the dictionary engine at the settled size.
  The review did not reproduce this factor.
- Limits of Stage 3. Every entry "not reached" of `data/stage3_error.csv` ended at the time limit of 60 s or less with at most 43,392 rows, and not at the limit of the rows. At the settled size, 99 percent of the pairs of a row and a rotation that anticommute create a row below `delta` that is removed immediately.
- Settled size beyond Stage 3 (cutoff after every rotation). With `delta = 1e-4` the number of rows remains at about 1.6e4 and the error is 1.1 from `t = 0.2 MeV^-1`. With `delta = 1e-5` the error exceeds 10 percent at `t = 0.045 MeV^-1` with 3.1e5 rows.
- Cap on the modes with one operator. `u` is the number of modes that carry one of their two Majorana operators, and the rule `u <= A + 2 s` is taken from the literature on Majorana propagation (arXiv:2511.02809). It was tested only by the review. At 12 modes (`l_max = 0`, `N_r = 3`) it requires about 3 times fewer rows than
  `delta` alone at equal error. At the settled size at `t = 0.05 MeV^-1` it requires 3 to 16 times fewer rows and has an error of 0.075 with 1.4e5 rows, compared with 0.165 with 3.6e5 rows for `delta` alone. The error is 0.57 at `t = 0.1 MeV^-1`. At 12 modes, 2.3e4 rows are required for an error of 1.3 percent at
  `t = 0.2 MeV^-1`, where the pair has 9 amplitudes.
- Position of the cutoff. The cutoff at the end of a step has an error of 0.075 in place of 0.78 at 8 modes with `delta = 1e-4`. At the settled size it gives no gain at equal cost.
- Fourth-order product of the Trotter step. Without truncation the Trotter error is smaller by a factor of 17 to 34 at an equal number of rotations. With the cutoff at 12 modes the error is halved and the number of rows is doubled, so that the error at an equal number of rows is not changed.
- Exact application of `H_1`. The Trotter error decreases by 3 percent at `a = 2 fm` and by 17 percent at `a = 1 fm`, since it is dominated by the commutator of `H_1` and `H_2`. This variant is therefore not pursued.
- Extension of the correlator in time. The exact correlator is given up to `t_max`, extended to `4/epsilon` with linear prediction or ESPRIT, and the Fourier transform is compared with the exact one. ESPRIT fails in every case. For two nucleons with `omega = 4 MeV` and `epsilon = 2 MeV`, linear prediction leaves an error of 9 to 24 percent
  with `t_max` up to `1 MeV^-1` and is not stable in one case. For the full correlator of three and four pairs at `epsilon = 1 MeV` the error is 0.1 to 0.7 percent with `t_max = 1 MeV^-1`, but this quantity is dominated by early times, and the amplitude was not computed.
- Operators with `c^dag`. The rank cutoff applied when a product is created in `evolve_annihilator` gives identical results and is 20 to 48 times faster for `r_max = 2` and 1.2 times faster for `r_max = 3`. `compile_step` of `prop_opbasis.py` requires 8.5 s at the settled size.
- Products of pairs in a cumulant form (agent for the bases). For four pairs at `epsilon = 1 MeV` the error is 0.23 to 1.6, compared with 2 to 76 for the rank 4. It is less accurate than the rank 4 for `epsilon >= 4 MeV`, and the next order is less accurate. The norm of the exact connected part of three pairs is 0.3 of that of the state
  at `0.25 MeV^-1` and 0.6 at `1 MeV^-1`, so that an expansion in connected parts is not expected to be accurate at these times.

**Decisions for Anthony (all decided by 2026-12-25).** The items of the plan depend on them as listed.

- D1. Whether a truncation rule that uses the vacuum (the cap on `u`) is admitted in the study of the Majorana propagation as a labelled variant. `CLAUDE.md` defines the method "without any vacuum-aware pruning". The cap was measured in Stage 14 as a labelled variant. Decided by Anthony on 2026-12-25: vacuum-aware pruning is allowed, and the cap `u <= A` at the end of a step is part of the method. `CLAUDE.md` was changed accordingly.
- D2. Whether a fast engine for Majorana monomials is added to the repository as a stage. "Results of Stage 5" states that the dictionary engine is sufficient to document the failure. Anthony started items 1 and 3 on 2026-12-24 (Stage 14).
- D3. Whether the operators with `c^dag` (products of separately evolved operators) are continued. Their result at the settled `epsilon` is negative. Decided on 2026-12-25: they are continued. Ended on the same day after the result of item 6.
- D4. Operators that contain the wavefunction of the deuteron (the proposal of "Exact reference for two deuterons"). No item of the plan depends on it. Decided on 2026-12-25: they are used.

**Plan.** Each item has a criterion that is fixed before the calculation. The items are listed in the order of the work, and the total is about 8 to 10 working days without item 6.

| item | content | criterion of success | requires | expected |
|---|---|---|---|---|
| 1 | Fast engine for Majorana monomials (`rlm3d/prop_rows.py`, with tests and a measurement script), with the interface of `prop_dict.propagate` and the records of `records.py` | agreement with `prop_dict.propagate` to `1e-12` with equal rows and removed weight, agreement with the exact pair evolution without truncation to `1e-11`, and a speed of at least 30 times that of the dictionary engine at the settled size | D2 | success, without a change of the number of rows |
| 2 | Rank cutoff at the creation of a product in `evolve_annihilator`, and stored term tables in `prop_opbasis.py` | identical results, and `compile_step` below 1 s at the settled size | useful only for D3 | success |
| 3 | Scan of the truncation rules (cutoff after a rotation, a factor, or a step, and a second cutoff within the step, the cap `u <= A + 2 s` with `s = 0, 1`, the length cap, and runs with the couplings multiplied by 0.1 and 0.01) at `l_max = 0` with `N_r = 2, 3, 5`, at `l_max = 1` with `N_r = 1`, and at the settled size up to `t = 0.2 MeV^-1` | `R` is the mean number of rows for a largest error of 0.01 up to `T = 1 MeV^-1`, divided by the number of amplitudes of the pair. Success if `R <= 100` at `N_r = 5` and `R` does not increase from `N_r = 3` | item 1, and D1 for the cap | failure. `R` is about 2500 at 12 modes already at `t = 0.2 MeV^-1` |
| 4 | Truncation record for the vacuum sector, which adds the coefficient of every removed monomial with `u = A` times its value in the readout | within a factor of 3 of the error for 80 percent of the entries of item 3 at `l_max = 0` | items 1 and 3 | uncertain |
| 5 | Extension of the exact correlators in time, applied to the two-nucleon reference and to `data/explore_nd_lanczos_*.npz` with the existing estimators, for `t_max = 0.5`, 1, and `2 MeV^-1` and added errors of `1e-4` and `1e-3` | with `t_max <= 1 MeV^-1` and an error of `1e-3`, `p cot(delta)` of two nucleons within 3 percent at 0 to 10 MeV, and the quartet scattering length within 0.2 fm | none | failure for `t_max = 0.5 MeV^-1`, which is the time reached by the products with rank 4 |
| 6 | Number of coefficients of the blocks with the ranks 3 and 4 after the coupling to a total angular momentum, compared with the coupled state of four nucleons | at most 10 times the state (100 to 3000 times without the coupling, `data/explore_pair_blocks.csv`) | D3 and item 2 | failure, since the state has the same reduction |

- Item 3 determines the two open decisions of Stage 3 (the truncation parameters and the position of the truncation) with measurements against the exact Trotter evolution of the pair. If it fails, no further work on the Majorana engine is proposed.
- Item 5 contains no propagation. It determines the time and the accuracy that a propagation with errors that increase in time has to reach.
- Low priority. The fourth-order product is used only for the references and for runs without truncation. The conservation of parity in the sectors of `rlm3d/prop_numba.py` (half of the states and 41 to 56 percent of the stored pairs are not used) and the construction of the terms without dense matrices for each pair of radii
  are improvements of the engine that is equal to the evolution of a state, and not of the path propagation.

**Rejected proposals.**

- Class (b). The cutoff in the eigenmodes of `H_1`, natural orbitals that follow the operator, the connected amplitude with a source term, the strings `c c c c` coupled to a total angular momentum (which is `rlm3d/exact4b.py`), and cluster forms of the state. These are the only proposals that reduced the number of coefficients,
  by factors of 2 to 10 at small sizes and `epsilon = 4 MeV`, and these factors do not include the larger cost of each string in a rotated basis.
- Other methods. Time-dependent coupled cluster, Jacobi coordinates, and an oscillator basis with a cutoff of the quanta.
- Class (a) or (c), rejected for other reasons. The Chebyshev expansion in the space of operators (the width of the spectrum over all particle numbers is 115 MeV at 12 modes, compared with 33 MeV for two nucleons), the closed form of a factor (equal to the cutoff once per factor of Stage 3), stochastic rounding, the angular grid
  (4 to 6 times more amplitudes at `l_max = 1`), the exact application of `H_1`, and repairs of `rlm3d/prop_dict.py`, which item 1 replaces.

**Literature.** The agent could not open the pages of arXiv, and every reference of `literature.md` is from the results of a search. The review confirmed by title and abstract the nine references that its verdicts depend on, including arXiv:2503.18939 and arXiv:2511.02809 (Majorana propagation and the cap on unpaired operators),
arXiv:2611.32902 (the exact cutoff at the particle number, which is the result of Stage 5), and arXiv:2601.05226 (a bound for weak interactions in the Frobenius norm). arXiv:2612.19244 was not confirmed. No reference was found that applies Pauli or Majorana propagation to systems of few nucleons, to vacuum correlators, or to scattering.

## Stage 14. Fast engine for Majorana monomials and scan of the truncation rules (2026-12-24)

Items 1 and 3 of the plan above. The work was done on the branch `claude/clever-keller-5ypnbt` of the session that produced the analysis.

- `rlm3d/prop_rows.py` with the interface of `prop_dict.propagate`, the records of `records.py`, and the rules of item 3.
- `tests/test_prop_rows.py`. Agreement with the dictionary engine at equal truncation, agreement with the exact evolution of the pair without truncation, and a reference for every new rule.
- `scripts/measure_rows.py` with the parts `error`, `scan`, `speed`, and `ratio`, and the files `data/stage14_error.csv` and `data/stage14_speed.csv`.

## Results of Stage 14

**Engine.** A monomial is one row of 64-bit words (3 words at the settled size), and the rows are found with an open-addressing hash index. One scan per factor selects the rows that share an index with the factor, and the rotations of the factor visit only these rows and the rows created in the factor.
A new monomial that a rule removes is counted in the record and is not stored. A removed row remains in the arrays until the next compaction and is used again if its monomial is created again. The kernels use one thread. The memory is about 80 bytes for each row of the capacity, which is 2 to 8 times the number of stored rows.

**Rules.** `delta` and `k_max` are applied after every rotation, after every factor, or at the end of a step (`cut`). `delta_inner` is a second cutoff after every rotation for the last two positions. `u` is the number of modes that carry one of their two Majorana operators. `u_max` is a cap on `u` at the creation of a monomial,
and `u_step` is a cap at the end of a step. Only the monomials with `u = A` contribute to the vacuum correlator, so that the caps use the vacuum. They were measured as a labelled variant, and the cap at the end of a step was admitted on 2026-12-25 (D1).

**Tests.** The engine agrees with `prop_dict.propagate` in 10 cases with the cutoff, the length cap, and both positions, up to the settled size (correlator and operator to `1e-12`, and equal final rows, peak rows, removed rows, and removed weight). Without truncation it agrees with the exact Trotter evolution of the pair
for both channels at 8 modes (`1e-11`). The caps on `u`, the position at the end of a step, and the inner cutoff agree with `rotate` and `truncate` of the dictionary engine with the same rule. The result does not depend on the capacity of the arrays or on the points at which a kernel returns. All 308 tests of the repository pass.

**Speed.** The cutoff is `delta = 1e-4` after every rotation, and both engines give equal rows. The rate is `1e8` row visits per second.

| modes | rotations per step | steps | rows at the end | dictionary engine (s) | this engine (s) | ratio |
|---|---|---|---|---|---|---|
| 8 | 96 | 200 | 4150 | 28.9 | 0.78 | 37 |
| 12 | 156 | 60 | 9456 | 18.3 | 0.38 | 48 |
| 80 (settled size) | 20768 | 10 | 6948 | 238 | 2.95 | 81 |

The criterion of item 1 (agreement to `1e-12` and a factor of at least 30 at the settled size) is met. The measurement with the cutoff after every factor at the settled size was stopped for lack of memory, since the rows within the factor of the density terms are not limited in either engine.

**Scan.** All runs use `a = 2 fm`, `omega = 4 MeV`, 3S1, `C(0) = 1`, and `dt = 0.005 MeV^-1`, and the error is the largest error of the correlator up to the given time against the exact Trotter evolution of the pair. The file contains 297 runs. The number of rows is the mean over the ends of the steps, and `R` is this number divided by the
number of amplitudes of the pair that the source reaches (4, 9, 25, and 100 for 8, 12, 20, and 80 modes). Each run has a limit of 2e6 rows (2.2e6 at 12 modes, where all monomials are 2.1e6) and of 150 to 900 s. The number of rows for an error of 0.01 is interpolated between the runs with different `delta`.

Rows for an error of 0.01 up to `T = 1 MeV^-1` at `l_max = 0`, with `R` in parentheses. If no run reaches this error, the error of the run with the most rows is given.

| rule | `N_r = 2` (8 modes) | `N_r = 3` (12 modes) | `N_r = 5` (20 modes) |
|---|---|---|---|
| `delta` after every rotation | 6.7e3 (1700) | 1.2 with 3.4e5 | 0.82 with 1.4e4 |
| `delta` after every factor | 6.5e3 (1600) | 1.7 with 9.6e4 | 0.86 with 190 |
| `delta` at the end of a step, `delta/10` after every rotation | 6.4e3 (1600) | 2.2 with 7.5e4 | 0.83 with 1.1e3 |
| `u <= 2`, `delta` after every rotation | 0.059 with 1.0e3 | 0.15 with 3.3e4 | 0.35 with 1.6e5 |
| `u <= 4`, `delta` after every rotation | 4.9e3 (1200) | 3.9e5 (44000) | 0.86 with 1.1e4 |
| `u <= 4` within a step and `u <= 2` at its end, `delta` after every rotation | 990 (250) | 2.9e4 (3300) | 0.44 with 7.2e4 |
| `u <= 2`, `delta` at the end of a step, `delta/10` after every rotation | 0.059 with 1.0e3 | 0.14 with 2.9e4 | 0.33 with 1.6e5 |
| `k_max = 4`, 6, 8 with `delta` after every rotation | 2.3, 2.4, 2.2 | 1.4, 1.5, 3.3 | 1.5, 0.95, 0.80 |

- Without a cap, an error of 0.01 up to `T = 1 MeV^-1` is reached only at 8 modes, with 6.4e3 to 6.7e3 of the 8192 monomials. At 12 modes the errors are of order one with up to 3.4e5 rows, and the runs with a smaller `delta` reached the limit of the time before `T` (for `delta = 1e-6` after every rotation, the error is 0.034 at `t = 0.45 MeV^-1` with 1.5e6 rows).
- The position of the cutoff does not change the number of rows at equal error. At 12 modes and `t = 0.2 MeV^-1` an error of 0.01 requires 7.5e4, 8.6e4, and 8.1e4 rows for the three positions. The cutoff at the end of a step without the inner cutoff exceeds 2e6 rows in the first step at 20 modes.
- The length cap gives errors of order one for every value that was tested.
- The cap `u <= 2` alone has an error that does not decrease with `delta` (0.059 at 8 modes and 0.14 at 12 modes). The cap `u <= 4` within a step and `u <= 2` at its end is the best rule. At 12 modes it reaches 0.01 with 2.9e4 rows at the ends of the steps (0.0006 with 3.3e4 rows for `delta = 1e-8`), where the cutoff alone
  has errors of order one with ten times as many rows. The largest number of rows within a step is 3.3e5 for this rule at an error of 0.01, so that the storage is reduced less than the mean number of rows indicates.
- At 20 modes no rule reaches 0.01 up to `T = 1 MeV^-1`. The smallest error is 0.33 with 1.6e5 rows. At `t = 0.2 MeV^-1` the cutoff after every rotation reaches 0.01 with 1.3e5 rows (`R = 5100`), compared with 7.5e4 rows (`R = 8300`) at 12 modes and 4.3e3 rows (`R = 1100`) at 8 modes.

Largest error up to `t` at `l_max = 1`, for the run with the smallest error that reached `t`, with its mean number of rows in parentheses.

| size | rule | `t = 0.05` | `t = 0.1` | `t = 0.2 MeV^-1` |
|---|---|---|---|---|
| `N_r = 5` (80 modes) | `delta` after every rotation | 0.17 (1.5e5) | 0.50 (7.0e3) | 1.0 (89) |
| | `delta` at the end of a step, `delta/10` after every rotation | 0.14 (2.8e4) | 0.75 (900) | 0.75 (1.1e3) |
| | `u <= 2` | 0.11 (2.5e4) | 0.57 (3.4e4) | 1.0 (89) |
| | `u <= 4` within a step and `u <= 2` at its end | 0.10 (2.4e4) | 0.59 (1.0e4) | 1.0 (89) |
| | `u <= 2`, `delta` at the end of a step | 0.075 (6.0e4) | 0.60 (1.1e4) | 1.7 (880) |
| | `k_max = 6` | 0.16 (1.4e5) | 0.53 (6.9e3) | 1.0 (89) |
| `N_r = 1` (16 modes) | `delta` after every rotation | 0.049 (5.4e4) | | 2.0 (90) |
| | `u <= 4` within a step and `u <= 2` at its end | 0.016 (1.6e4) | | 2.0 (90) |
| | `u <= 2`, `delta` at the end of a step | 0.013 (2.7e4) | | 1.5 (2.5e4) |

- At the settled size the smallest error at `t = 0.05 MeV^-1` is 0.075 with 6.0e4 rows, and at `t = 0.1 MeV^-1` every run that reached this time has an error of 0.5 or more. The runs with the smallest values of `delta` were stopped at the limit of 600 s before `t = 0.1` or `0.2 MeV^-1`, with 1e5 to 1.1e6 rows. The evolution to `T = 1 MeV^-1` was not reached with any rule.
- The caps reduce the number of rows at `t = 0.05 MeV^-1` by a factor of 6 at an error of 0.1 to 0.17 (2.5e4 against 1.5e5). This confirms the size of the gain in the review. It does not change the time at which the error is of order one.
- At `l_max = 1` and `N_r = 1` the errors at `t = 0.2 MeV^-1` are 1.5 or more for all rules within the limits.

**Weak coupling.** The couplings `C_S` and `C_T` are multiplied by a factor at 12 modes, and the two-body term of the penalty is not changed. The table gives the error up to `T = 1 MeV^-1` and the rows for `delta = 1e-6`.

| factor | `delta` after every rotation | `u <= 4` within a step and `u <= 2` at its end |
|---|---|---|
| 1 | not reached (0.034 at `t = 0.45`, 1.5e6 rows) | 0.069 (2.6e4) |
| 0.1 | 0.063 (1.9e4) | 0.053 (2.0e3) |
| 0.01 | 0.0046 (1.4e3) | 0.0045 (360) |

The number of rows and the error decrease with the coupling, as the published bounds for weak interactions state (arXiv:2601.05226). With the factor 0.01 the rule with the caps reaches an error of 0.01 with 260 rows (`R = 29`). The tuned couplings are not in this regime.

**Criterion of item 3.** The criterion was `R <= 100` at `N_r = 5` for an error of 0.01 up to `T = 1 MeV^-1`, without an increase from `N_r = 3`. The best rule has `R = 250` at `N_r = 2` and `R = 3300` at `N_r = 3`. At `N_r = 5` no rule reaches the error, and the run with the most rows has an error of 0.33 with `R = 6500`. The criterion is not met.

**Limits of these measurements.**

- Up to six runs shared four cores, so that the limits of the time correspond to different numbers of steps. The errors and rows of the complete steps do not depend on this.
- The runs with the cutoff at the end of a step without the inner cutoff, `delta = 1e-4` and `1e-5`, at 12 modes are contained twice in the file, since two scans overlapped. The values of the two copies agree.
- At the settled size the cutoff after every factor and the cutoff at the end of a step without the inner cutoff exceed the limit of 2e6 rows within the first step, so that these two rules have no result there.
- The dependence on `dt`, the channel 1S0, and the fourth-order product were not measured.

**Consequence for the open decisions of Stage 3 (accepted on 2026-12-25).** The position of the truncation is the rotation, since the other positions require an equal number of rows at equal error and a larger number of rows within a factor or a step. No value of `delta` and `k_max` gives an accurate correlator at the settled size, and `k_max` is not used.
According to the plan, no further work on the engine for Majorana monomials is proposed. Items 4 (the truncation record for the vacuum sector) and 5 (the extension of the correlators in time) are in "Results of Stage 15".

## Stage 15. Truncation record for the vacuum sector and extension of the correlators in time (2026-12-25)

Items 4 and 5 of the plan above, on the branch `claude/clever-keller-5ypnbt`.

- Item 4. The argument `lost` of `propagate` in `rlm3d/prop_rows.py`, with tests in `tests/test_prop_rows.py`, `scripts/measure_lost.py`, and `data/stage15_lost.csv`.
- Item 5. `rlm3d/extension.py` with `tests/test_extension.py`, `scripts/extend_correlators.py`, `data/stage15_spectrum_nn.npz` (the exact two-nucleon spectra), `data/stage15_extend_nn.csv`, and `data/stage15_extend_nd.csv`.

## Results of Stage 15

### Item 4. Truncation record for the vacuum sector

**Definition.** For every removed monomial with `u = A` the engine adds its coefficient times `<0| Gamma |pair>` to one number for each state of the pair. The result is a vector `a_s` for each Trotter step `s`. The record of the plan is `|sum_s a_s . v|`, where `v` is the source. It is called `direct` below.
The amplitudes for each pair were added to the plan, since they give the following identity. The record does not change the truncation, and the correlators are equal with and without it.

**Identity.** Every factor maps the vacuum to itself and conserves the number of nucleons. Therefore, an operator `dO` that is removed between two factors changes the later correlators only by `<0| dO |pair>`, which vanishes for `u` different from `A`. Two statements follow for a cutoff at the end of a step.

- The error is `sum_s a_s . U^(t-s) v` with the exact Trotter step `U` of the pair. The two sides agree to `6e-14` for all 130 entries with this rule. The evaluation requires the exact evolution of the pair, so that it is a check and not a practical estimate.
- The sum of the norms `|a_s|` is an upper bound of the error. It requires no evolution. (Corrected on 2026-12-25) For a cutoff after every factor it is not a strict bound, since the amplitudes of one step are added before the norm is taken. A strict bound would require the norm for each factor.

For a removal after a rotation the statements are approximate, since a single rotation does not conserve the number of nucleons. The part of the error that the recorded amplitudes do not contain has a median of 6.5 percent of the error over all entries.

**Exact cap.** It follows that the removal of all monomials with `u > A` at the end of a step does not change the correlator at any later time. Without another cutoff the error of this rule is below `1e-11` at 8 modes. The cap within a step is not exact. The cap at the end of a step uses the vacuum, and it was admitted on 2026-12-25 (D1). It is the default of `propagate` and of `scripts/measure_rows.py` since then. The runs of Stage 14 without this cap are reproduced with `u_step=None` and `--u-step none`.

**Comparison with the error.** The runs of Stage 14 at `l_max = 0` were repeated with a limit of 60 s for each run. 2754 of the 2951 entries (size, rule, and time) were reached. The 197 missing entries are the later times of 55 expensive runs at 12 and 20 modes. The correlators agree with the file of Stage 14 to its eight decimals.
The table gives the fraction of the entries for which a record is within a factor of 3 of the largest error up to `t`, and the median of the ratio of the record to the error. `hs` is the square root of the removed Hilbert-Schmidt weight.

| entries | number | `direct` | `sum_s abs(a_s)` | `hs` |
|---|---|---|---|---|
| all | 2754 | 0.86 (0.71) | 0.49 (2.9) | 0.34 (0.34) |
| 8 modes | 1232 | 0.88 (0.66) | 0.67 (2.3) | 0.29 (0.27) |
| 12 modes | 1052 | 0.83 (0.74) | 0.36 (3.5) | 0.39 (0.41) |
| 20 modes | 470 | 0.90 (0.83) | 0.32 (4.0) | 0.38 (0.37) |
| error below 0.001 | 655 | 0.93 (0.86) | 0.36 (3.8) | 0.53 (1.1) |
| error 0.001 to 0.01 | 612 | 0.89 (0.72) | 0.49 (2.9) | 0.49 (0.58) |
| error 0.01 to 0.1 | 600 | 0.75 (0.51) | 0.59 (2.6) | 0.37 (0.33) |
| error above 0.1 | 887 | 0.87 (0.68) | 0.53 (2.9) | 0.09 (0.12) |
| rules without a cap on `u` | 1562 | 0.92 | | 0.32 |
| `u <= 4` within a step and `u <= 2` at its end | 376 | 0.89 (0.68) | 0.51 (2.9) | 0.35 (1.2) |
| `u <= 2` within a step (both rules) | 559 | 0.66 | | |

**Criterion of item 4.** The criterion was a factor of 3 for 80 percent of the entries. The fraction is 86 percent, and it is 81 percent if every missing entry is counted as a failure. The criterion is met.

- The record is smaller than the error in 75 percent of the entries, since the later evolution of the removed part is omitted. It is an estimate of the size of the error and not a bound.
- With the cap `u <= 2` within a step the record is not reliable. The monomials with `u > 2` that this cap removes do not contribute to the record, and they return to `u = 2` within the same factor. The sum of the norms is below the error by up to a factor of 2000 in this case, and it is not a bound.
- For the cutoffs after a factor or at the end of a step without an inner cutoff (348 entries), the sum of the norms is above the error in every case, with a median ratio of 2.6 and a largest ratio of 54.
- The fraction for times of `0.5 MeV^-1` and later is 76 percent, and for the couplings multiplied by 0.1 and 0.01 it is 77 and 68 percent. The entries of one run at different times are correlated. The mean of the fractions of the single runs is 87 percent.
- The Hilbert-Schmidt weight does not indicate the error, as was found in Stage 3.
- The record does not reduce the number of rows. It provides the truncation error that hard rule 2 requires at sizes without an exact reference. The test at `l_max = 1` and for the channel 1S0 is described below.

### Item 5. Extension of exact correlators in time

**Method.** The exact correlator is given for `t <= t_max` with errors that are normal random numbers, independent at every point of a grid (0.01 and `0.02 MeV^-1`), with a size relative to `C(0)`. It is extended to `10/epsilon`, and the estimators are applied. The reference is the same estimator with the exact correlator at all times.
Two nucleons use `a = 1 fm`, `l_max = 16`, `omega = 4 MeV`, a wall at 24 fm, and `epsilon = 2 MeV`. The neutron and the deuteron use the saved Lanczos coefficients (`a = 2 fm` with a wall at 24 fm, and `a = 1.5 fm` with a wall at 18 fm) with `epsilon = 1 MeV` and the fit with one power of the energy. The disconnected correlator is exact at all times.

- `zero`: the correlator vanishes after `t_max`.
- `linear`: linear prediction with the same coefficients for all pairs of sources. The roots outside of the unit circle are moved onto it.
- `entropy`: the extension with the largest entropy, from the block Toeplitz matrix of the given values.
- `positive`: a fit with nonnegative weights on a grid of energies.

All parameters are chosen from the given values, with the last quarter of them as the test of a fit to the others. ESPRIT was not used, since it failed in the review. The local sources have a large weight at energies up to `10^4 MeV`, which the grid does not resolve. Therefore, the correlator is averaged over times of up to
0.075 (two nucleons) or `0.15 MeV^-1` before the extension, which does not change the low energies and uses only the times up to `t_max`. The error of this step alone is 0.4 and 1.1 percent of `p cot(delta)` (3S1 and 1S0) at `t_max = 1 MeV^-1`, 1.7 and 9 percent at `0.5 MeV^-1`, and at most 0.06 fm for the scattering length.

**Two nucleons.** Largest relative deviation of `p cot(delta)` in percent for energies of 0 to 10 MeV, with errors of `1e-3` (median of 20 draws).

| channel | `t_max` (MeV^-1) | `zero` | `linear` | `entropy` | `positive` |
|---|---|---|---|---|---|
| 3S1 | 0.5 | 63 | 5.2 | 30 | 132 |
| | 1 | 21 | 2.5 | 6.9 | 52 |
| | 2 | 6.5 | 3.3 | 3.4 | 4.8 |
| | 3 | 0.9 | 0.9 | 0.8 | 0.9 |
| 1S0 | 0.5 | 97 | 21 | 109 | 690 |
| | 1 | 27 | 9.3 | 25 | 230 |
| | 2 | 13 | 13 | 18 | 20 |
| | 3 | 3.3 | 3.3 | 3.2 | 3.4 |

**Quartet scattering length** in fm with errors of `1e-3`. The median and the interval with 68 percent of the draws are given (20 draws, and 10 for `t_max = 4 MeV^-1`). The references are 5.06 fm (`a = 2 fm`) and 5.05 fm (`a = 1.5 fm`).

| `a` (fm) | `t_max` | `zero` | `linear` | `entropy` | `positive` | `linear`, connected |
|---|---|---|---|---|---|---|
| 2 | 0.5 | 5.57 | 4.99 (4.25 to 5.10) | 5.60 (5.52 to 5.64) | 5.16 (4.73 to 5.49) | 2.83 |
| | 1 | 6.05 | 43 (-25 to 117) | 4.56 (4.39 to 5.05) | 4.69 (4.13 to 5.23) | 2.59 |
| | 2 | 5.36 | 4.96 (3.19 to 5.51) | 4.99 (4.94 to 5.11) | 3.93 (3.33 to 4.53) | 3.64 |
| | 4 | 4.76 | 4.72 (4.69 to 4.79) | 5.03 (5.01 to 5.07) | 4.90 (4.86 to 4.95) | 4.93 |
| 1.5 | 0.5 | 5.98 | 4.98 (-5.1 to 6.2) | 5.14 (5.03 to 5.75) | 5.10 (4.75 to 5.57) | 0.43 |
| | 1 | 7.01 | 14.9 (12.7 to 24.9) | 4.08 (3.96 to 4.41) | 4.55 (4.17 to 5.45) | 3.37 |
| | 2 | 3.97 | 5.58 (4.21 to 5.70) | 4.57 (4.47 to 4.65) | 5.04 (4.46 to 5.71) | 4.37 |

**Criterion of item 5.** The criterion was `p cot(delta)` within 3 percent and the scattering length within 0.2 fm for `t_max <= 1 MeV^-1` and errors of `1e-3`. It is not met, and the item is closed as the plan states.

- For two nucleons only 3S1 is within 3 percent (`linear` at `t_max = 1 MeV^-1`). The deviation in 1S0 is 9 percent. In units of fm^-1 it is not larger (0.004 compared with 0.005 in 3S1), since `p cot(delta)` is small in 1S0.
- For the quartet channel no method gives the scattering length at `t_max = 1 MeV^-1`. The largest entropy has a median deviation of 0.50 and 0.97 fm for the two lattices.
- Some values at `t_max = 0.5 MeV^-1` are within 0.2 fm of the reference. This agreement is accidental, since the root mean square error of the amplitudes at the fixed momenta is 50 to 380 percent in these cases, and the results at `1 MeV^-1` are less accurate.
- The failure is not caused by the added errors. Without them the deviations at `t_max = 1 MeV^-1` are 2.4 and 9.4 percent (`linear`) and 0.38 and 0.53 fm (`entropy`).
- The fit with nonnegative weights reproduces the given values to `1e-4` without added errors and differs from the exact correlator by up to 0.4 of its value at `t = 0` shortly after them. Therefore, the values up to `t_max` and the positivity of the spectrum do not determine the later correlator.
- The extension of the connected correlator is not more accurate than that of the full correlator.
- With the largest entropy at least one of the draws at `t_max = 2 MeV^-1` gave an extension that grows without a bound, since the matrix was nearly singular. The medians and intervals do not depend on it.

**Required time.** With errors of `1e-3`, `p cot(delta)` is obtained within about 3 percent for both channels at `t_max = 3 MeV^-1`, i.e. `6/epsilon`, also without an extension. The scattering length is within 0.05 fm (84 percent of the draws) at `t_max = 4 MeV^-1`, i.e. `4/epsilon`, with the largest entropy, compared with 0.3 fm without an
extension. At `2 MeV^-1` it is within 0.2 fm only for one of the two lattices. A propagation therefore has to reach 3 to 4 MeV^-1 with an error of about `1e-3` of `C(0)`. The Majorana propagation at the settled size has an error of order one at `0.1 MeV^-1` (Stage 14), and the products of pairs with rank 4 are accurate up to about `0.5 MeV^-1`.

**Limits.** The added errors are independent in time. The errors of a truncated propagation are correlated and increase with time, and they were not tested. The dependence on `epsilon`, on the width of the filter, and on the grid was not measured.

**Consequence (accepted on 2026-12-25).** The record `direct` can be reported with Majorana propagations that have no exact reference, with the cutoff `delta` and without the cap `u <= 2` within a step. The extension in time does not change the conclusion of Stage 14. Items 2 and 6 depend on the decision D3.

### Check of the record for 1S0 and at `l_max = 1` (2026-12-25)

The record was accepted under the condition of this check. The cutoff is applied after every rotation with `delta` from `1e-3` to `1e-6`, with and without the cap `u <= 2` at the end of a step. Each of the 56 runs has a limit of 30 s, and the criterion is that of item 4. The code is the part `check` of `scripts/measure_lost.py`, and the
results are in `data/stage15_lost_check.csv`.

| channel | `l_max` | `N_r` | entries | within a factor of 3 | median of record/error |
|---|---|---|---|---|---|
| 1S0 | 0 | 2 | 112 | 0.79 | 0.52 |
| 1S0 | 0 | 3 | 94 | 0.87 | 0.77 |
| 1S0 | 0 | 5 | 91 | 0.90 | 0.79 |
| 1S0 | 1 | 1 | 57 | 1.00 | 1.2 |
| 3S1 | 1 | 1 | 60 | 1.00 | 1.1 |
| 1S0 | 1 | 5 | 44 | 0.91 | 1.3 |
| 3S1 | 1 | 5 | 46 | 1.00 | 1.4 |
| all | | | 504 | 0.90 | 1.0 |

- The criterion of 80 percent is met for all entries. The fraction for 1S0 at 8 modes is 79 percent.
- Only 504 of the 784 entries were reached. The missing entries are the later times of the runs with a small `delta`. At the settled size the runs with `delta = 1e-4` ended after 16 to 20 steps, those with `1e-5` after 2 to 4 steps, and those with `1e-6` did not complete a step. More than half of all entries have an error above 0.1.
- At `l_max = 1` the record is larger than the error in most entries, in contrast to `l_max = 0`. The square root of the removed Hilbert-Schmidt weight is within a factor of 3 for 26 percent of the entries.

## Decisions of 2026-12-25 (Anthony)

- D1. Vacuum-aware pruning is allowed, and the cap `u <= A` at the end of a step is part of the method and the default.
- D3. The operators with `c^dag` are continued (ended later on the same day, see "Results of items 2 and 6 of the plan of improvements"). The next steps are item 2 (rank cutoff at the creation of a product and stored term tables) and then item 6 (number of coupled coefficients) with the criteria of the plan.
- D4. Operators that contain the wavefunction of the deuteron are used for two deuterons. The first step is their implementation in the exact reference (`rlm3d/dd_estimator.py`), where the spread of the scattering length is compared with that of the pairs at a point.
- Position and parameters of the truncation (Stage 3). The cutoff is applied after every rotation, and `k_max` is not used. No `delta` is fixed for the settled size, since no value that was tested gives an accurate correlator.
- Truncation record. The record `direct` is reported with every Majorana propagation without an exact reference.

## Results of items 2 and 6 of the plan of improvements (2026-12-25)

**Item 2, criterion met.** `apply_term` in `rlm3d/prop_opbasis.py` has the argument `r_max`, and products with more than `r_max` operators `c` are not created. `evolve_annihilator` uses it in place of the removal after every factor. `compile_term` stores the parts of the tables that are used by several terms, and
equal terms of a step share one table. The new code was compared with the previous version.

| check | result |
|---|---|
| products of `c_a(t)`, `l_max = 0`, `N_r = 3, 5` with `r_max = 2`, and `N_r = 4, 5` with `r_max = 3` | the same products, largest difference of a coefficient `9e-17` |
| tables of the step, `l_max = 0` with `N_r = 3, 4, 5` and `l_max = 1` with `N_r = 5` | the same entries, largest difference of a coefficient `1.1e-16` |
| time of `evolve_annihilator` at 20 modes, 3 steps, `r_max = 2` | 0.03 s in place of 1.9 s |
| the same with `r_max = 3`, 1 step | 0.02 s in both versions |
| time of `compile_step` at the settled size (4,327 terms) | 0.86 to 0.99 s in five runs, in place of 5.2 s |
| time of `compile_step` at `l_max = 2`, `N_r = 5` (56,637 terms) | 9.9 s (131 s for the previous version in `efficiency.md`, on another machine) |

- The time of `compile_step` is below the limit of 1 s by a small margin only, and it exceeds the limit if other programs run at the same time.
- The number of products and the error are not changed.

**Item 6, criterion not met.** The number of reduced coefficients of the blocks `B_{n L M}(t)` is computed in `scripts/count_pair_blocks.py`, and the counts are in `data/explore_pair_blocks_coupled.csv`. The coefficients of the ranks 2, 3, and 4 are coupled to the angular momentum `L` of the block, and they are compared with the amplitudes of
the state of four nucleons with total angular momentum zero. The second comparison also couples both to isospin zero. The table contains the number of coefficients divided by the number of amplitudes. The criterion was a ratio of at most 10 at `l_max = 2`.

| `l_max` | `N_r` | without coupling | coupled to `L` | coefficients | amplitudes | coupled to `L` and `T = 0` | the same for one block with `L = 0` |
|---|---|---|---|---|---|---|---|
| 0 | 5 | 151 | 151 | 15,125 | 100 | 142 | 28 |
| 0 | 8 | 549 | 549 | 430,592 | 784 | 573 | 72 |
| 1 | 3 | 2,603 | 1,142 | 185,058 | 162 | 1,044 | 71 |
| 1 | 5 | 11,746 | 5,055 | 6,824,375 | 1,350 | 5,324 | 215 |
| 2 | 3 | 36,348 | 15,391 | 15,098,859 | 981 | 15,594 | 392 |
| 2 | 4 | 85,947 | 35,970 | 114,385,280 | 3,180 | 38,839 | 729 |
| 2 | 5 | 167,658 | 69,542 | 549,384,250 | 7,900 | 77,782 | 1,166 |

- The coupling to `L` decreases the ratio by a factor of 2.3 to 2.4 for `l_max = 1` and 2, since the state is reduced by the same symmetry. The coupling to the isospin does not decrease it further in most cases.
- The ratio increases with `N_r` and `l_max`. The smallest ratio with both couplings in the file is 20 (`l_max = 0`, `N_r = 2`), where the state has one amplitude.
- One block with `L = 0` has 392 to 1,166 times the number of amplitudes at `l_max = 2` and `N_r = 3` to 5. Therefore, a smaller number of blocks, for example with operators that contain the wavefunction of the deuteron, is not sufficient. Without the rank 4 the ratio of all blocks is 106 to 187 at these sizes.
- These are numbers without a cutoff on the coefficients. The effect of a cutoff on the coupled coefficients was not measured for `l_max > 0`. For `l_max = 0` the coupling to `L` has no effect, and the data in `data/explore_pair_blocks.csv` apply. With 8 radii, 31,133 coefficients (40 times the number of amplitudes) give an error of 3 percent of the connected correlator.
- Checks. The counts without coupling are equal to the numbers of nonzero coefficients of the evolved blocks for `l_max = 0` with `N_r = 5, 8, 12`. For `l_max = 1` the evolved blocks have up to 5 percent fewer nonzero coefficients per rank, since some states with `M = 0` do not contain the angular momentum of the block. The numbers of multiplets are compared with
  the kernels of the raising operators of the angular momentum and of the isospin at small sizes, and the amplitudes with `scripts/count_four_nucleons.py`.

**Consequence (accepted on 2026-12-25).** The fast engine for the blocks (item A2 (c) of the review) was conditional on this count and is not written. The decision D3 of 2026-12-25 to continue the operators with `c^dag` was made before this count. Anthony ended this work on 2026-12-25 after the count. The change of `evolve_annihilator` and `compile_step` is kept in either case.

## Operators with the wavefunction of the deuteron in the reference for two deuterons (D4, 2026-12-25)

**Operators.** Every pair at a point is replaced by the state `(E_d + P^2/(4 m) - H_0)^-1 F` of two nucleons (`deuterons` and `deuteron_source` in `rlm3d/exact4b.py`), where `F` is the plane wave of the pair with the momentum `P`. These states are made orthonormal for each angular momentum `K` of the pair. The Hamiltonian, the functions
of the distance, the LSZ reduction, the momenta, and the fits are those of "Exact reference for two deuterons". The criterion was fixed before the first calculation. The scattering lengths for four and five momenta, the degrees 1 to 3, and both determinations of the threshold have to agree within 0.5 fm at every size.

**Criterion not met.** Only `a = 2 fm`, `l_max = 6`, and a wall at 18 fm was completed with the final operators, with 160 steps of the Lanczos recursion (1,403 s). The table contains the scattering length in fm.

| operators | mass in the LSZ reduction | degree 1 | degree 2 | degree 3 | file |
|---|---|---|---|---|---|
| pairs at a point | continuum | 2.2 to 2.4 | 3.0 to 5.1 | 3.6 to 3.8 | `data/explore_dd_reference.csv` |
| deuteron | continuum | 2.3 to 3.4 | 3.6 to 4.5 | -44 to 23 | `data/explore_dd_deuteron.csv` |
| pairs at a point | lattice (`m/s`) | 2.7 to 2.9 | 3.2 to 8.5 | 3.1 to 3.1 | `data/explore_dd_reference_mass.csv` |
| deuteron | lattice (`m/s`) | 2.3 to 2.8 | 3.6 to 5.1 | 3.1 to 3.1 | `data/explore_dd_deuteron_mass.csv` |

- The spread is not smaller than that of the pairs at a point. The other sizes were not calculated, since the criterion already fails at this size.
- The sources have the expected properties. The overlap is `Z = 0.98`, and the norm agrees with that of the function of the distance to 0.1 percent up to 20 fm. The lowest two energies of a pair in the space of these states agree with those of the exact two-nucleon problem to 0.05 MeV for `K <= 2` (`tests/test_dd_deuteron.py`). The lowest energy in the space of the sources is
  0.28 MeV above the threshold, and it is 21 MeV for the pairs at a point.
- Kinetic energy of the two deuterons. The fit of the threshold gives `s = 0.58` to 0.59, and the four lowest energies in the space of the sources (0.28, 0.97, 2.13, and 3.75 MeV) are 0.80, 0.69, 0.67, and 0.66 of those of the continuum (part `energies` of `scripts/dd_reference.py`). Therefore, the factor `s` is an error of the lattice, and it is not caused by
  the pairs at a point. The LSZ reduction uses the mass of the continuum in the momentum of the energy, and this is not consistent with `s`.
- Lattice mass. This variant was tried after the result with the mass of the continuum was known. It removes the instability of the degree 3, and both sets of operators then give 3.1 fm for the degree 3. The degrees 1 to 3 still differ by more than 2 fm, and 3.1 fm differs from the 2.59 fm of the continuum. This is not a determination of the scattering length.
- Two earlier forms of the operators were discarded, and their data are not in the repository. In the first the coupling was contained twice. In the second the states with different `P` were normalized but not orthogonal, and the norm of the sources changed from 1.95 to 1.2 of the expected value between 0 and 20 fm. With the second form and a wall at 12 fm the norm decreased for distances above 15 fm, since
  the nucleons of the deuteron reach the wall.

**Consequence.** The operators are not the main cause of the spread. A smaller `a` alone is not expected to remove it. For pairs at a point, `l_max = 8`, and a wall at 12 fm, the factor `s` increases from 0.53 to 0.64 between `a = 2 fm` and `a = 1.5 fm`, and the spread between the fits does not decrease ("Exact reference for two deuterons").
The operators with the wavefunction of the deuteron were not tested at `a = 1.5 fm`. The use of `s` in the LSZ reduction was not tested with a criterion that is fixed before the calculation. The exact reference remains unsuitable for a
precise scattering length. Its correlators are not affected and can be used to test the propagation.

**Decision of Anthony (2026-12-25).** The work on the scattering length of two deuterons in the exact reference ends here. The exact correlators are kept as the reference for the propagation.

## Note on the Majorana propagation (2026-12-25)

`writeup/majorana_note.tex` contains the results of Stages 3, 11, 14, and 15 on the Majorana propagation, with figures from `scripts/plot_majorana.py`. No new propagation was performed for it. The exact cap at the end of a step alone was not scanned at 12 and 20 modes, and the note states this. The results of "Replacement of removed monomials by a mean field" (next section) were added to the note as Section V.

## Replacement of removed monomials by a mean field (exploratory, 2026-12-25)

Anthony proposed to replace the monomials that the truncation of the Majorana propagation removes by shorter monomials with a mean field, in place of their deletion. The rules are in `rlm3d/prop_mean_field.py`, with a reference that uses dictionaries and tests in `tests/test_prop_mean_field.py`.
The measurements are in `data/explore_mean_field.csv` (`scripts/measure_mean_field.py`). `rlm3d/prop_rows.py` was not changed.

**Identity.** A mode `k` with both Majorana operators contributes `Z_k = 1 - 2 n_k`, and `<0| Z_k = <0|`. Therefore, the mean field of the vacuum replaces `Z_k` by 1 and decreases the length by two. The deletion corresponds to `Z_k = 0`. Let `V` be the product of the rotations of the current factor that are not yet applied. The replacement is exact if
no monomial of `V` has a single operator of the mode `k`, and in particular for all modes at the end of a factor. For the other modes, `<0| V^dag S = <0| V^dag prod_j exp(-2 i theta_j Gamma_j)`, where `S` is the product of the removed `Z_k` and `j` runs over the monomials of `V` that anticommute with `S`.

**Rules.** The first five act only on the monomials that `delta` or `k_max` selects.

- `mean`: every `Z_k` is replaced by `1 - 2 f`, with `f = 0` for the vacuum. `first`: the first order in `Z_k - (1 - 2 f)` is kept.
- `rotated`: `mean` with the correction above to first order in the sines of the angles.
- `merge`: `mean`, and `gamma_{2j+1}` is replaced by `-i gamma_{2j}`, since the two are equal on `<0|` up to this phase.
- `paired`: `Z_k` is removed from every changed monomial wherever this is exact. `all`: the same with the replacement of `gamma_{2j+1}`. Without a cutoff both are exact to `1e-11` (both channels, `l_max = 0` and 1, and three nucleons).

All runs use 3S1, `a = 2 fm`, `omega = 4 MeV`, and `dt = 0.005 MeV^-1` unless stated otherwise. The cap `u <= A` is applied at the end of every factor, which is exact. The tables give the largest error up to `T = 1 MeV^-1` with the mean number of rows in parentheses.

| rule | `delta` | 8 modes | 12 modes | 20 modes |
|---|---|---|---|---|
| deletion | `1e-4` | 0.87 (820) | 1.8 (1.6e3) | 0.91 (2.1e3) |
| `mean` | `1e-4` | 0.0014 (820) | 0.0013 (3.0e3) | 0.014 (3.4e3) |
| `first` | `1e-4` | 0.0004 (790) | 0.0027 (3.2e3) | 0.0084 (4.7e3) |
| `rotated` | `1e-4` | 0.0005 (820) | 0.0014 (3.0e3) | 0.014 (3.4e3) |
| `merge` | `1e-4` | 0.0013 (880) | 0.0050 (3.9e3) | 0.0040 (5.3e3) |
| `k_max = 4`, deletion | `1e-5` | 2.0 (110) | 1.6 (390) | 1.8 (1.5e3) |
| `k_max = 4`, `mean` | `1e-5` | 0.0009 (110) | 0.0003 (390) | 0.0007 (1.5e3) |
| `k_max = 2`, `mean` | `1e-5` | 0.0012 (16) | 0.0008 (36) | 0.0006 (99) |
| `paired` with `mean` | `1e-5` | 5e-7 (16) | 9e-7 (36) | 2e-4 (99) |
| `all` | `1e-5` | 3e-4 (4) | 2e-4 (9) | 2e-4 (25) |

- The replacement reduces the error of the deletion by a factor of 60 to 5000 in this table at an equal `delta` or `k_max`, with up to 2.5 times as many rows for the cutoff `delta` and an equal number for `k_max`. The rules of Stage 14 did not reach an error of 0.01 at 20 modes. At `l_max = 1` the factor is 10 to 400.
- For 1S0 (8 and 12 modes) with `delta = 1e-4` the error decreases from 1.4 and 2.2 to 0.002 and 0.003.
- `first` has no consistent advantage over `mean`. `rotated` decreases the error by up to a factor of about 2 in most cases, by a factor of 170 for `k_max = 6` at 8 modes, and has no effect with `delta = 1e-4` at 12 and 20 modes, where the error of the cutoff dominates.
- Every `f` between 0.001 and 0.4 is less accurate than the vacuum. With `mean` and `delta = 1e-4` at 12 modes the error is 0.012, 0.094, and 0.54 for `f = 0.001`, 0.01, and 0.05.
- A larger `k_max` does not decrease the error of `mean` systematically (0.0012, 0.0009, 0.0028, and 0.0010 for `k_max = 2`, 4, 6, and 8 at 8 modes).

**`l_max = 1`.** At 16 modes (`N_r = 1`) the replacements within a factor have a larger error. For `k_max = 2` and `delta = 1e-6` it is 0.19, 0.099, and 0.051 at `T = 1 MeV^-1` for `dt = 0.005`, 0.0025, and `0.00125 MeV^-1`, and for `k_max = 4` it is 0.11, 0.055, and 0.028. It is linear in `dt`, also at 12 modes. `rotated` decreases it by 20 to 40 percent.
`paired`, which replaces only where this is exact, has an error of `7e-6` for `delta = 1e-5`. With `mean` and `delta = 1e-4` the run at 16 modes was stopped by the limit of the time at `t = 0.145 MeV^-1`. At the settled size (80 modes) the results up to `t = 0.1 MeV^-1` are as follows.

| rule | `delta` | error | mean rows |
|---|---|---|---|
| deletion | `1e-4` | 0.78 | 2.6e3 |
| `k_max = 4`, deletion | `1e-5` | 1.0 | 5.4e3 |
| `mean` | `1e-4` | 0.0099 | 1.7e3 |
| `rotated` | `1e-4` | 0.0076 | 1.7e3 |
| `k_max = 4`, `mean` | `1e-5` | 0.0055 | 4.5e3 |
| `k_max = 2`, `mean` | `1e-4` | 0.010 | 230 |
| `paired` with `mean` | `1e-5` | 5e-5 | 360 |
| `all` | `1e-5` | 8e-4 | 96 |

The runs with `mean`, `rotated`, `merge`, and `k_max = 4` ended at `t = 0.115` to `0.15 MeV^-1` at the limit of 240 s. The others reached the last time of this scan, `0.2 MeV^-1`.

**Interpretation.** For fixed unpaired operators, all monomials that differ only by operators `Z_k` have the same action on `<0|` up to a sign. After all `Z_k` are replaced, `2^A` monomials for each amplitude of the state of `A` nucleons are left, and one after the unpaired operators are merged. This is the number of rows of `paired` and `all`, which are therefore the
evolution of the state, as the basis of Stage 5. The other rules lie between the deletion and this evolution. They store 20 to 160 rows for each amplitude of the pair at an error of 0.01, and the rules with the fewest rows at a given error are those that replace the most monomials. No rule with a controlled error stores fewer coefficients than the state.

**Criterion of item 3.** The criterion was `R <= 100` at `N_r = 5` without an increase from `N_r = 3`. `paired`, `all`, and `k_max = 2` with `mean` meet it with `R` of 4, 1, and 4, and they store the state. For `k_max = 4` with `mean`, `R` increases from 43 to 60, for `merge` from 38 to 78, and for `first` from 112 to 162. For `mean` with `delta` alone it is 52
at `N_r = 3` and larger than 130 at `N_r = 5`. These rules do not meet it.

**Truncation record.** The record `direct` of Stage 15 is not valid for these rules. The amplitudes `<0| dO |pair>` of a replacement with the vacuum vanish, so that the record contains only the deleted monomials. It is zero or below `1e-5` in most of the runs with errors of 0.001 to 0.2. The error of a replacement within a factor has no record at present.

**Limits.** Only the correlator of two nucleons was compared. For three nucleons only the exact replacements were tested. Runs at 12 and 20 modes with `delta = 1e-5` and `mean` ended at the limit of the time before `T`. The rows are those at the ends of the steps, and the largest number within a step is up to 4 times larger for the rules with `delta` at `l_max = 0` and up to 11 times larger at 16 modes.

## Mean field for separately evolved operators and for three nucleons (exploratory, 2026-12-25)

Anthony reopened the work on separately evolved operators to test a mean field built from the other nucleons, with operators of a higher rank. The goal is to compute systems for which the state of `A` nucleons cannot be stored, and the
small systems here only test the truncation. Therefore, the dependence of the error on `A` at a fixed rank is the quantity of interest, and not the number of coefficients at these sizes.

**Three nucleons as one operator** (`scripts/measure_mean_field_triton.py`, `data/explore_mean_field_triton.csv`). The product `c c c` of the triton is evolved with the rules of the previous section. The error is relative to the exact Trotter evolution with the same `dt`.

| modes | `l_max` | `T` (MeV^-1) | `dt` (MeV^-1) | states | `k_max = 3`, deletion | `k_max = 3`, `mean` | rows (`mean`) |
|---|---|---|---|---|---|---|---|
| 8 | 0 | 1 | 0.01 | 10 | 1.0 | 4e-4 | 140 |
| 12 | 0 | 0.4 | 0.005 | 36 | 0.81 | 7e-5 | 492 |
| 20 | 0 | 0.2 | 0.005 | 175 | 0.78 | 3e-5 | 2360 |
| 16 | 1 | 0.2 | 0.005 | 28 | 1.7 | 0.24 | 620 |
| 16 | 1 | 0.2 | 0.0025 | 28 | 1.8 | 0.13 | 620 |
| 16 | 1 | 0.2 | 0.00125 | 28 | 1.8 | 0.067 | 620 |

The error for `l_max = 1` is approximately linear in `dt`, as for two nucleons. The number of rows is 13 to 22 times the number of states.

**Separately evolved operators** (`rlm3d/separate_field.py`, `tests/test_separate_field.py`, `scripts/measure_separate_field.py`, `data/explore_separate_field.csv`). Every `c_a(t)` is a sum of terms with `r` operators `c` and `r - 1` operators `c^dag`, and the terms with a rank `r` above
`R` are removed. In the ordering relative to the density `rho` of the preceding nucleons, the removal is `exp(-C) P_R exp(C)`, where `C` contracts one pair of `c^dag` and `c` with `rho`. The contracted parts of the removed terms are therefore kept as terms of a lower rank. The field `vacuum` has `rho = 0` and deletes the terms.
The field `state` uses the density of `<0| c_1(t) ... c_(j-1)(t)`, and `separate` uses the sum of the densities of `<0| c_i(t)`, which does not require the state of the preceding nucleons. The evolution is continuous in time.

Tests. The coefficients without a field are those of the exact operator in the full Fock space, the ordering has the vanishing matrix elements that define it, and the correlators for `A` = 2, 3, and 4 are exact without removed terms (`1e-6`). The error at short times is proportional to `t` for `R = 1` without a field,
and with the field `state` it increases at least as `t^3` for `R = 1`, `t^4` for `R = 2`, and `t^5` for `R = 3`.

Half of the evolution time. For a real Hamiltonian and a real source, `<0| O(2t) O^dag |0>` is the sum of the squares of the amplitudes of `<0| O(t)`. Every operator is then evolved for half the time of the correlator. This is exact and is used in the following tables.

Largest time of the correlator in MeV^-1 with an absolute error below 0.01, for `l_max = 0`, `a = 2 fm`, one nucleon in each operator, and the couplings of the script (not tuned). `C(0) = 1`. The values in parentheses are the largest times with an error below 5 percent of `|C(t)|`.

| `A` | modes | states | `R = 1`, `state` | `R = 2`, `vacuum` | `R = 2`, `state` | `R = 3`, `vacuum` | `R = 3`, `state` | `R = 4`, `state` |
|---|---|---|---|---|---|---|---|---|
| 3 | 12 | 220 | 0.025 (0.05) | 0 (0.025) | 0.125 (0.175) | exact | exact | exact |
| 4 | 12 | 495 | 0.025 (0.05) | 0 (0) | 0.1 (0.15) | 0.025 (0.075) | 0.225 (0.35) | exact |
| 6 | 12 | 924 | 0.025 (0.05) | 0 (0.025) | 0.15 (0.15) | 0.05 (0.05) | 0.35 (0.225) | 0.55 (0.55) |
| 8 | 12 | 495 | 0.075 (0.05) | 0 (0.025) | 0.2 (0.175) | 0.05 (0.05) | 0.3 (0.25) | 0.525 (0.25) |
| 6 | 16 | 8008 | 0.05 (0.05) | 0 (0.025) | 0.175 (0.15) | 0.05 (0.05) | 0.375 (0.325) | |
| 8 | 16 | 12,870 | 0.075 (0.075) | 0 (0.025) | 0.3 (0.225) | 0.05 (0.075) | 0.375 (0.325) | |

The times are multiples of 0.025, and the runs with 16 modes end at 0.4. For `A > 4` four nucleons are at one radius and the others at the next one, and `|C|` decreases to 0.03 to 0.2, so that the relative error is the stricter measure at `A = 8`.

- With the field, the time for the absolute error increases with the rank and does not decrease between `A = 4` and `A = 8`. The time for the relative error has no systematic dependence on `A`. It increases with the rank except for `A = 8` with 12 modes, where it is 0.25 for `R = 3` and 4. Without the field it is at most 0.05 for `R = 2` and 3.
- The field `separate` gives times that are mostly equal to or shorter than those of `state`, by up to about 30 percent.
- Operators with two nucleons (`2+2` and `2+2+2`) with `R = 3` contain terms `c^dag c c c` and have similar times as single operators with `R = 2`, which contain fewer coefficients. They have no advantage here.

**Limitation for `l_max = 1`.** With the same couplings the time for `R = 2` with an absolute error below 0.05 is 0.025 for `A = 3`. The contact interaction for `l_max = 0` is diagonal in the modes up to the exchange of spin, and the field contains most of its effect. For `l_max >= 1` it scatters pairs, and the time is proportional to the inverse of the energy of a pair at
the first radius, `V = C_3S1 (l_max + 1)^2/(4 pi a r_1^2)`. The table contains the largest times with an absolute error below 0.05 for `A = 3`, `R = 2`, and the evolution over the full time.

| `l_max` | modes | factor of the couplings | `V` (MeV) | `vacuum` | `state` |
|---|---|---|---|---|---|
| 0 | 8 | 1 | -9 | 0.025 | 0.125 |
| 0 | 8 | 4 | -36 | 0 | 0.075 |
| 1 | 16 | 0.25 | -9 | 0.0875 | 0.175 |
| 1 | 16 | 0.5 | -18 | 0.0375 | 0.075 |
| 1 | 16 | 1 | -36 | 0.0125 | 0.025 |
| 1 | 32 | 0.25 | -9 | 0.0875 | 0.1625 |

The field therefore increases the time by a factor of about 2 for `l_max = 1` and by 5 or more for `l_max = 0`. Since `V` increases with the resolution at a fixed scattering length, the results for `l_max = 0` cannot be extrapolated to the settled sizes.

**Number of coefficients.** For `N` modes, `c_a(t)` contains about `N^3/2` coefficients for `R = 2` and `N^5/12` for `R = 3`, independent of `A` and without the use of the quantum numbers. For `N = 80` and `A = 8` this is 1.8e6 for `R = 2` and 1.6e9 for `R = 3` for all operators, and the state has 2.9e10 amplitudes. At the sizes tested here the operators contain more coefficients than the state.

**What is missing for larger systems.**

1. The product of the operators is evaluated here as a vector in the space of `A` nucleons. A method that evaluates the correlator without this vector is required. The field itself does not require it (`separate`).
2. The repeated scattering of a pair has to be included in the field or in the operators for `l_max >= 1`.
3. The time with a small error is 0.2 to 0.5 MeV^-1 for `R = 3` and 4 at `l_max = 0`, and the estimator uses `T = 1 MeV^-1` for `epsilon = 4 MeV`.

## Scattering of pairs at `l_max = 1` (exploratory, 2026-12-25)

Anthony asked for the treatment of the scattering of pairs, for which the mean field of the previous section increases the time with a small error only by a factor of about 2. Two truncations were tested
(`rlm3d/pair_scattering.py`, `tests/test_pair_scattering.py`, `scripts/measure_pair_scattering.py`, `data/explore_pair_scattering.csv`).

**Projection.** Every `c_a(t)` is cut at the rank `R`, and its derivative is determined such that the bra `<0| c_1(t) ... c_j(t)` has the smallest deviation from the exact derivative. The errors of the preceding operators are included in this condition. For a determinant of the preceding nucleons it is equal to the mean field, which is tested. The projection requires the state of the nucleons. It gives the
best result that a field can give at the rank `R` in this form and is not a method for large systems.

**Common exponent.** `O(t) = O exp(S(t))`, where `S` contains terms that move up to `R` nucleons from the modes of the source to other modes. These are the equations of the time-dependent coupled cluster method with the source as a fixed reference. For `R = 2` and a source with one product of operators, `S` has about `A^2 N^2/4` coefficients, and the correlator is `exp(S_0)` without the state of `A` nucleons.
The implementation evaluates the equations with vectors in the sector of the source. An implementation with the contracted equations, whose cost does not depend on the size of the state, has not been written.

**Results.** Largest time in MeV^-1 with an absolute error below 0.01 (0.05 in parentheses), for the evolution over the full time, `C(0) = 1`, and the couplings of the previous section. The field is `state` with `R = 2`. The sector is the number of states with the quantum numbers of the source, and the last two columns are the numbers of coefficients of the last `c(t)` and of `S`.

| `l_max` | modes | `A` | field | projection, `R = 2` | exponent, `R = 2` | sector | `c(t)` | `S` |
|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 3 | 0.02 (0.035) | 0.2 (0.2), end | 0.2 (0.2), end | 28 | 90 | 16 |
| 1 | 16 | 4 | 0.0125 (0.0225) | 0.105 (0.15) | 0.035 (0.05) | 94 | 90 | 28 |
| 1 | 16 | 5 | 0.0125 (0.0225) | 0.075 (0.1275) | 0.0375 (0.0525) | 148 | 90 | 33 |
| 1 | 16 | 6 | 0.0125 (0.0225) | 0.0475 (0.0625) | 0.04 (0.055) | 200 | 90 | 39 |
| 1 | 32 | 3 | | 0.15 (0.15), end | 0.0625 (0.0825) | 232 | 716 | 80 |
| 1 | 32 | 4 | | 0.095 (0.15) | 0.035 (0.05) | 1580 | 716 | 148 |
| 0 | 12 | 4 | 0.0725 (0.105) | 0.3 (0.3), end | 0.145 (0.255) | 99 | 120 | 40 |
| 0 | 12 | 6 | 0.1225 (0.1525) | 0.3 (0.3), end | 0.1125 (0.1625) | 99 | 120 | 40 |
| 0 | 12 | 8 | 0.105 (0.18) | 0.3 (0.3), end | 0.16 (0.215) | 99 | 120 | 40 |

"end" denotes that the error is below the limit up to the end of the run. The projection has more coefficients than states in the sector for `A = 3` and for `l_max = 0`, so that these cases do not test it. The time step is 0.0025 MeV^-1, and 0.005 MeV^-1 for the projection with 32 modes and `A = 4`. For 16 modes and `A = 4`, half the time step gives the same times within 0.0025 MeV^-1.

- Operators `c^dag c c` can describe the scattering of pairs. With the projection, the time is 3 to 8 times longer than with the field for `A` = 4 to 6. It decreases with `A` from 4 to 6 nucleons.
- With the exponent the time is about 2 to 3 times longer than with the field at `l_max = 1`, and it does not decrease from 4 to 6 nucleons. For `l_max = 0` it is not systematically longer than with the field.
- Terms with three nucleons in `S` do not increase the time at `l_max = 1` for `A` = 4 to 6. Terms with four nucleons do (0.07 for `A = 6` and an error below 0.01). Four nucleons at one point are correlated as a group.
- For `A = 4` the time with the exponent is 0.17, 0.075, and 0.035 for 0.25, 0.5, and 1 times the couplings. It is approximately proportional to the inverse of the energy of a pair, as with the field.
- The fixed reference is singular if `C(t)` vanishes, and the coefficients diverge in some of the runs after the times of the table.

Other forms were tested in this session without a record in the repository. A contraction with the two-nucleon cumulant of the density gives the same times as the one-body field. A sum of projections for all pairs of the preceding nucleons gives small improvements and diverges for `A >= 4`. The variational determination of `S` conserves the norm and does not give longer times. An operator that contains correlations at `t = 0` gives an error of the energy of about 2 MeV for `A = 4` with 16 modes, and
the test with 32 modes was not conclusive.

**Direction (Anthony, 2026-12-25).** The common exponent is not a path propagation, since it evolves the coefficients of an exponent and not a sum of operator products. It is kept as a comparison and is not developed further. The next step is a larger cutoff of the weight in the propagation of the separate operators `c(t)`.

**Consequence.** The common exponent is the only form tested here that has a longer time at `l_max = 1` and that can be evaluated without the state of `A` nucleons. Its time is about 20 times shorter than `T = 1 MeV^-1` at these couplings. Therefore, none of the forms gives the correlator for the estimator at present.

## Larger cutoff of the weight for separately evolved operators (exploratory, 2026-12-25)

Anthony asked for a larger cutoff of the weight in place of the common exponent. The weight `2 R - 1` is the number of operators in a product with `R` operators `c` and `R - 1` operators `c^dag`. For the product of `A` operators `c` that is evolved as one operator, the terms with weight `A` are the state of `A` nucleons. Therefore, the cutoff is studied for the separate operators `c_a(t)`.
The scan uses sparse tensors (`SparseSectors` in `rlm3d/separate_field.py`), which agree with the dense ones, and `scripts/measure_weight.py` (`data/explore_weight.csv`, `data/explore_weight_cutoff.csv`). The couplings are those of the previous sections.

**Time with a small error.** Largest time in MeV^-1 with an error below 0.01 (0.05 in parentheses), for the evolution over the full time. "field" replaces the removed products by contractions with the density of the preceding nucleons, and "deleted" removes them. The time step is 0.005 MeV^-1 or less, which is also the resolution of the times.

| `l_max` | modes | `A` | | weight 3 | 5 | 7 | 9 | 11 |
|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 4 | field | 0.0125 (0.0225) | 0.0325 (0.045) | exact | | |
| 1 | 16 | 5 | field | 0.0125 (0.0225) | 0.03 (0.04) | 0.04 (0.055) | exact | |
| 1 | 16 | 6 | field | 0.0125 (0.0225) | 0.03 (0.0425) | 0.04 (0.055) | 0.055 (0.075) | exact |
| 1 | 16 | 8 | field | 0.0125 (0.0225) | 0.025 (0.045) | 0.05 (0.06) | 0.065 (0.09) | 0.07 (0.095) |
| 1 | 16 | 8 | deleted | 0 (0.0025) | 0.01 (0.0175) | 0.02 (0.03) | 0.03 (0.04) | |
| 1 | 32 | 4 | field | | 0.03 (0.045) | exact | | |
| 1 | 32 | 5 | field | | 0.03 (0.04) | | | |
| 0 | 12 | 6 | field | 0.12 (0.15) | 0.19 (0.39) | 0.375 (0.44) | 0.30 (0.635) | exact |
| 0 | 12 | 6 | deleted | 0.005 (0.02) | 0.035 (0.065) | 0.14 (0.225) | 0.29 (0.4) | exact |
| 0 | 12 | 8 | field | 0.105 (0.18) | 0.18 (0.225) | 0.22 (0.27) | | |

- At `l_max = 1` the time increases by about 0.01 to 0.025 MeV^-1 for each increase of the weight by 2, and the increase from weight 9 to 11 is only 0.005 MeV^-1.
- At a fixed weight, the time with the field does not decrease systematically with `A` from 4 to 8, and it is the same with 16 and 32 modes. For `l_max = 0` and the weight 7 it decreases from 6 to 8 nucleons. If the products are deleted, the time decreases with `A`.
- The field remains useful at a larger weight. For `A = 8` it increases the time by a factor of 2 to 2.5 at the weights 5 to 9, which corresponds to an increase of the weight by 2 to 4. For the largest weight below the exact one (`A = 5` and `6`), it gives no longer time than the deletion.
- With 0.25 times the couplings and `A = 5`, the times are 0.055, 0.135, and 0.21 for the weights 3, 5, and 7. They are 4 to 5 times longer than with the full couplings, and the relevant variable is the product of the time and the energy of a pair.

**Number of products.** The number of products of one `c_a(t)` with the conserved quantum numbers (`count`), and the number of states of `A` nucleons with fixed quantum numbers, are the following.

| modes | weight 3 | 5 | 7 | 9 | `A = 4` | `A = 6` | `A = 8` |
|---|---|---|---|---|---|---|---|
| 80 (`l_max = 1`, `N_r = 5`) | 5.6e3 | 3.2e6 | 1.1e9 | 2.3e11 | 3.4e4 | 3.7e6 | 2.4e8 |
| 180 (`l_max = 2`, `N_r = 5`) | 4.2e4 | 1.2e8 | 2.0e11 | 2.2e14 | 5.2e5 | 3.1e8 | 1.1e11 |

The number of products does not depend on `A`. The weight 5 has fewer products than the state for 8 or more nucleons, and the weight 7 requires more than 8 nucleons.

**Cutoff of the coefficients.** A propagation stores only the products above `delta`. The coefficients were removed after an exact evolution, so that the numbers are a lower limit for a propagation. For 32 modes and `A = 4` the products with weight 5 (7) that are kept in the four operators together for a change of the correlator below 0.01 are 742 of 62872 (2 of 1.6e6) at `t = 0.02 MeV^-1`, 8846 (22670) at 0.05 MeV^-1, and 20904 (84872) at 0.1 MeV^-1. For 16 modes and `A = 5` at 0.1 MeV^-1, about 90 percent of the products with weight 5 and 60 percent of those with weight 9 are required.
The coefficients become numerous at the same times at which the weight is required, and the products with the largest weight are more sparse than those with a small one.

**Consequence.** A larger weight increases the time in a systematic way, and at `l_max = 1` the time does not depend systematically on `A` or the number of modes in the tested range. At `l_max = 1` and these couplings, the largest weight that was tested gives 0.07 MeV^-1. The estimator with `epsilon = 4 MeV` uses `T = 1 MeV^-1`, and a linear extrapolation gives a weight above 100, which is larger than the exact weight `2 A - 1` for all systems considered here. Therefore, a larger weight alone does not give the correlator at this coupling. Since the time is inversely proportional to the energy of a pair, a smaller energy of a pair is required in addition.
The four nucleons of the source are at one point, which is the case with the largest interaction energy. Sources with separated nucleons and the cutoff `delta` applied during the evolution have not been tested.

## Separated nucleons with a cutoff of the weight and of the coefficients (exploratory, 2026-12-25)

Anthony asked for the test of the preceding section with nucleons that are separated in space. The sources contain pairs of a proton and a neutron with spin up. For `l_max = 0` the pairs are at different radii. For `l_max = 1` they are at the same radius on opposite sides of the origin, in the orbitals `(Y_00 + Y_10)/sqrt(2)` and `(Y_00 - Y_10)/sqrt(2)`. This is the channel `S = 2` for two pairs. The comparison is with four different nucleons in one orbital at the
same radius. The program is `scripts/measure_separated.py`, the results are in `data/explore_separated.csv`, and the correlators are in `data/explore_separated_*.npz`.

The correlator of separated pairs contains a large part without an interaction between the pairs, which the weight 3 can describe. Therefore, the error is also compared with the difference of the exact correlator and the antisymmetrized product of separately evolved pairs, which is called the contribution of the interaction below. The time "10 percent" is the largest time up to which the error is below 0.1 times the largest value of this contribution up to the same time (or below 0.001).

Times in MeV^-1 for the evolution over the full time, followed by those for the correlator from the squares of the amplitudes. "end" denotes the end of the run (1 and 2 MeV^-1). The field is `state`, `separate`, or absent (deleted).

| `l_max`, modes | source | weight | field | error below 0.01 | 10 percent |
|---|---|---|---|---|---|
| 1, 32 | four in one orbital at 4 fm | 3 | state | 0.075, 0.10 | 0.115, 0.19 |
| 1, 32 | four in one orbital at 4 fm | 5 | state | 0.11, 0.20 | 0.19, 0.29 |
| 1, 32 | pairs on opposite sides at 4 fm | 3 | deleted | 0.035, 0.05 | 0.035, 0.07 |
| 1, 32 | pairs on opposite sides at 4 fm | 3 | state | 0.12, 0.18 | 0.135, 0.21 |
| 1, 32 | pairs on opposite sides at 4 fm | 3 | separate | 0.12, 0.18 | 0.135, 0.21 |
| 1, 32 | pairs on opposite sides at 4 fm | 5 | deleted | 0.16, 0.26 | 0.19, 0.34 |
| 1, 32 | pairs on opposite sides at 4 fm | 5 | state | 0.19, 0.32 | 0.215, 0.41 |
| 1, 32 | pairs on opposite sides at 4 fm | 5 | separate | 0.215, 0.40 | 0.225, 0.43 |
| 1, 48 | pairs on opposite sides at 6 fm | 3 | state | 0.165, 0.34 | 0.33, 0.42 |
| 1, 48 | pairs on opposite sides at 6 fm | 3 | separate | 0.165, 0.34 | 0.32, 0.42 |
| 0, 24 | four at 6 fm | 3 | state | 0.32, 0.52 | 0.33, 0.56 |
| 0, 24 | four at 6 fm | 5 | state | 0.665, 0.70 | 0.675, 0.71 |
| 0, 24 | pairs at 2 and 10 fm | 3 | state | 0.67, 1.01 | 0.315, 1.06 |
| 0, 24 | pairs at 2 and 10 fm | 3 | separate | 0.585, 0.81 | 0.36, 0.85 |
| 0, 24 | pairs at 2 and 10 fm | 5 | state | end, end | end, end |
| 0, 24 | three pairs at 2, 6, and 10 fm | 3 | deleted | 0.31, 0.56 | 0.23, 0.24 |
| 0, 24 | three pairs at 2, 6, and 10 fm | 3 | state | 0.58, 0.60 | 0.24, 1.34 |
| 0, 24 | three pairs at 2, 6, and 10 fm | 3 | separate | 0.30, 0.58 | 0.24, 0.58 |
| 0, 24 | three pairs at 2, 6, and 10 fm | 5 | deleted | 0.60, 1.08 | 0.68, 1.38 |
| 0, 24 | three pairs at 2, 6, and 10 fm | 5 | state | end, 1.44 | end, end |
| 0, 24 | three pairs at 2, 6, and 10 fm | 5 | separate | 0.82, 1.24 | end, end |

- The separation increases the time with an error below 0.01 by a factor of 1.6 to 2 at the same radius for `l_max = 1`. A larger radius increases it further. For `l_max = 1` this also contains the smaller energy of a pair at a larger radius.
- For `l_max = 0`, the weight 5 with the field gives the correlator of three pairs up to `T = 1 MeV^-1` with an error below 0.01 and below 10 percent of the contribution of the interaction. The exact weight for six nucleons is 11. This time is the one that the estimator uses with `epsilon = 4 MeV`.
- For `l_max = 1` the largest time is 0.4 MeV^-1 with the weight 5 for `A = 4`, for which the exact weight is 7. This is shorter than `T = 1 MeV^-1` by a factor of 2.5.
- The field `separate` does not require the state of the preceding nucleons. For `l_max = 1` it gives the same times as `state` with the weight 3 and longer ones with the weight 5. For `l_max = 0` it gives shorter times than `state`, and with the weight 5 the correlator of three pairs has an error below 0.01 up to 0.82 MeV^-1 (1.24 MeV^-1 from the squares of the amplitudes).
- Half the time step gives the same times for 32 modes and the weight 3 within 0.005 MeV^-1. The runs with three pairs use a time step of 0.01 MeV^-1, and the others 0.005 MeV^-1.

**Cutoff `delta` during the evolution.** Coefficients below `delta` were removed after every step of 0.005 MeV^-1. The table contains the time with an error below 0.01 (full time) and the largest number of products with the largest weight in all `c(t)`.

| source | weight | `delta = 0` | 0.0001 | 0.001 | 0.01 |
|---|---|---|---|---|---|
| `l_max = 1`, 4 fm, opposite sides | 3 | 0.12, 2096 | 0.12, 2090 | 0.10, 2062 | 0, 604 |
| `l_max = 1`, 4 fm, opposite sides | 5 | 0.19, 123228 | | 0.04, 86925 | 0, 5247 |
| `l_max = 0`, 2 and 10 fm | 3 | 0.67, 2772 | 0.66, 2765 | 0.50, 1999 | 0.025, 331 |
| `l_max = 0`, 2 and 10 fm | 5 | 1.0, 115968 | | 0.395, 23888 | |

The cutoff removes coefficients that are created in one step with a magnitude proportional to the time step, so that they do not increase later. At these sizes it does not reduce the number of products considerably without a loss of accuracy. The numbers without a cutoff for `l_max = 0` with 80 modes are 2.6e7 products with the weight 5 for each `c(t)`, compared with 2.4e9, 1.1e11, and 3.6e12 states of 8, 10, and 12 nucleons.

**Consequence.** Separated nucleons reduce the weight that is required, and the weight 5 with a field is sufficient for `l_max = 0` at the tested sizes. The case `l_max = 0` contains only spherical shells and is not a physical scattering problem. At `l_max = 1` the time is still too short. The product of the operators was evaluated with the state of `A` nucleons in all runs, and the evaluation without it is open.

## Product of separately evolved operators without the state of `A` nucleons (exploratory, 2026-12-25)

Anthony asked for the evaluation of the correlator without the state of `A` nucleons. The code is `rlm3d/operator_product.py`, `tests/test_operator_product.py`, and `scripts/measure_operator_product.py`, and the results are in `data/explore_operator_product.csv` and `data/explore_operator_product_*.npz`.

**Method.** The operators `c_1(t) ... c_j(t)` are applied to `<0|`, and `c_A(t) ... c_(j+1)(t)` are applied to the source `O^dag |0>`. Both results contain `j` nucleons, and the correlator is their overlap. This is exact for the given operators and agrees with the evaluation with the state of `A` nucleons within 1e-12 for all `j`. With `j = A/2` the final bra and ket have the size of a state of `A/2` nucleons. The ket contains few modes outside the source after few operators, since each operator with the weight `2 R - 1` adds at most `R - 1` nucleons in other modes.
The operators are evolved with the field `separate`, which requires only the sectors with up to `R + 1` nucleons. The correlator from the squares of the amplitudes contains `2 A` operators and cannot be evaluated in this way. The exact reference is obtained in the sector of the source (`sector_hamiltonian`).

**Results.** The pairs have the spin up and down alternately, for `l_max = 0` at different radii and for `l_max = 1` on opposite sides of the origin and at the first two radii. "states" is the size of the sector of the source, and "largest" is the largest number of amplitudes in the product. The times are in MeV^-1 and for the evolution over the full time.

| `l_max`, modes | `A` | weight | states | largest | error below 0.01 | 10 percent of the interaction between the pairs |
|---|---|---|---|---|---|---|
| 0, 24 | 4 | 3 | 1746 | 36 | 0.27 | 0.13 |
| 0, 24 | 6 | 3 | 11700 | 446 | 0.33 | 0.27 |
| 0, 24 | 8 | 3 | 79875 | 2690 | 0.79 | 0.33 |
| 0, 24 | 12 | 3 | 263844 | 52668 | 0.60 | 0.35 |
| 0, 24 | 4 | 5 | 1746 | 131 | 0.45 | 0.24 |
| 0, 24 | 6 | 5 | 11700 | 1746 | 0.82 | 0.44 |
| 0, 24 | 8 | 5 | 79875 | 7892 | 1.0, end | 0.36 |
| 0, 24 | 12 | 5 | 263844 | 109773 | 0.60 | 0.35 |
| 1, 32 | 4 | 3 | 1580 | 42 | 0.115 | 0.13 |
| 1, 32 | 6 | 3 | 18048 | 324 | 0.075 | 0.07 |
| 1, 32 | 8 | 3 | 220254 | 1580 | 0.03 | 0.035 |
| 1, 48 | 8 | 3 | | 8154 | no reference | |

- The product requires at most 10 seconds for all times of a run with 8 nucleons or less and at most 270 seconds for 12 nucleons. The evolution of the operators is the largest part of the cost. It requires about 12 seconds for one step with 80 modes, 8 nucleons, and the weight 3.
- The absolute error is not a sufficient measure for more nucleons. The magnitude of the correlator is between 0.0002 and 0.05 for `A` = 6 to 12 at `t >= 0.2 MeV^-1` and `l_max = 0`, so that an error of 0.01 can be as large as the correlator. The comparison with the interaction between the pairs is the relevant one.
- With this measure, the time is 0.24 to 0.44 MeV^-1 for `l_max = 0` with the weight 5, and it does not decrease systematically with `A`. This is shorter than for the pairs with equal spin of the previous section, where the error is below 10 percent up to 1 MeV^-1. The interaction between neutrons and protons of different pairs in all spin states is present here.
- For `l_max = 1` the time decreases from 0.13 to 0.035 MeV^-1 between 4 and 8 nucleons. The sources with 6 and 8 nucleons contain pairs at 2 fm, where the energy of a pair is 4 times larger than at 4 fm, so that this comparison contains both the number of nucleons and the energy.

**Connected parts of the pairs.** The correlator was also expanded in the connected parts of the pairs with the same operators, which requires only products for up to 1 or 2 pairs. With up to 2 pairs the error is below 0.01 up to 0.34 (0.80) MeV^-1 for `A = 6`, 0.44 (0.78) MeV^-1 for `A = 8`, and 0.35 (0.30) MeV^-1 for `A = 12` at `l_max = 0` with the weight 3 (5). For `A = 12` the error after 0.4 MeV^-1 is as large as the correlator. For `l_max = 1` the times are 0.055 MeV^-1 for `A = 6` and 0.025 MeV^-1 for `A = 8`.
This expansion is therefore not accurate for a larger number of pairs at these distances.

**Consequence.** The state of `A` nucleons is not required for the correlator over the full time, and the number of amplitudes is that of a state of about `A/2` nucleons. This number still increases exponentially with `A`. The truncation of the operators at `l_max = 1` limits the time, and not the evaluation of the product. The next steps for larger systems are a faster evolution with the weight 5 without the terms of the weight 7, which are now computed before the contraction, and the measurement of the error relative to the interaction in all tests.

## Faster evolution with the weight 5 and comparison at the same radius (exploratory, 2026-12-25)

Anthony asked for a faster evolution with the weight 5. In `rlm3d/separate_field.py` the terms above the largest rank `R` were computed as tensors of the rank `R + 1` before they were contracted with the density.

**Method.** The contraction with `rho` is distributed over the two-body interaction `V` and the operator `X`. With the eigenvectors `u` of `rho`, the eigenvalues `n`, and `a = sum_l u_l c_l`, the contraction of the terms `z` of the rank `R + 1` in `i [H, X]` is

`C z = i ([F, X] + [V, C X]) - i sum_u n ([[a, V], {X, a^dag}] + [[V, a^dag], {a, X}])`,

where `F` is the mean field and only the terms with one contraction are taken in each commutator (`contracted_top`). The number of eigenvectors is at most the number of the preceding nucleons for the field `separate`. No tensor with a rank above `R` is computed. The products of operators with one or two contractions are computed by a Numba kernel
(`rlm3d/contractions.py`), which adds the results to an array with one entry for each pair of sets that is allowed by the conserved quantum numbers. These numbers are obtained from the terms of the Hamiltonian. The result agrees with the explicit tensors within a relative difference of 1e-10 for the ranks 1 to 3, random coefficients, and a random density.

**Cost.** The time for one step with 4 nucleons in 32 modes is 1.0 s in place of 6.9 s on one core. With 48 modes it is about 5 s, and the first step, in which few coefficients are different from zero, requires less than 2 s in place of 31 s. The sectors are required only up to `R` nucleons. The option `--threads` treats several operators at the same time, and it reduces the time only by about 25 percent for 4 nucleons.

**Comparison at the same radius.** In the previous section the time with a small error decreased from 4 to 8 nucleons at `l_max = 1`, but the larger sources contained pairs at a smaller radius. Here all pairs are at the same radius, on opposite sides of the origin and with the spin up and down. The times are in MeV^-1 for the evolution over the full time with the field `separate`, and "interaction" is the largest contribution of the interaction between the pairs.

| radius, modes | `A` | weight | error below 0.01 | 10 percent of the interaction | interaction | evolution (s) |
|---|---|---|---|---|---|---|
| 4 fm, 32 | 4 | 3 | 0.115 | 0.13 | 0.30 | 10 |
| 4 fm, 32 | 6 | 3 | 0.075 | 0.12 | 0.81 | 25 |
| 4 fm, 32 | 8 | 3 | 0.065 | 0.12 | 1.18 | 41 |
| 4 fm, 32 | 4 | 5 | 0.175 | 0.21 | 0.30 | 59 |
| 4 fm, 32 | 6 | 5 | 0.105 | 0.165 | 0.81 | 174 |
| 4 fm, 32 | 8 | 5 | 0.095 | 0.195 | 1.18 | 315 |
| 4 fm, 32 | 6 | 7 | 0.12 | 0.17 | 0.81 | 4125 |
| 4 fm, 32 | 8 | 7 | 0.11 | 0.16 | 1.17 | 7544 |
| 6 fm, 48 | 4 | 3 | 0.15 | 0.31 | 0.31 | 11 |
| 6 fm, 48 | 6 | 3 | 0.11 | 0.41 | 0.51 | 26 |
| 6 fm, 48 | 4 | 5 | 0.28 | 0.36 | 0.31 | 290 |
| 6 fm, 48 | 6 | 5 | 0.21 | 0.36 | 0.51 | 845 |

- At the same radius, the time with an error below 10 percent of the interaction does not decrease systematically with `A`. The decrease in the previous section is a result of the pairs at 2 fm. With pairs at 2 and 4 fm, the times with the weight 5 are 0.095 MeV^-1 for 6 nucleons and 0.065 MeV^-1 for 8 nucleons.
- The time with an absolute error below 0.01 decreases with `A`, since the contribution of the interaction increases by a factor of 4 from 4 to 8 nucleons at 4 fm.
- The weight 5 increases the time by a factor of 1.4 to 1.6 relative to the weight 3 at 4 fm. At 6 fm the increase of the time with the measure of 10 percent is small, and that with the error of 0.01 is a factor of 1.9.
- The weight 7 was computed up to 0.3 MeV^-1 with the time step 0.01 MeV^-1 and two threads. For 6 nucleons the time increases only from 0.105 to 0.12 MeV^-1 (error below 0.01) relative to the weight 5, with 24 times the time of the calculation. For 8 nucleons the time with an error below 10 percent of the interaction is not longer than with the weight 5.
- For 8 nucleons and the weight 5, the time step 0.01 gives the same times as 0.005 MeV^-1 within 0.005 MeV^-1. The runs with 48 modes use the time step 0.01 MeV^-1.
- The expansion in the connected parts of up to 2 pairs fails for 6 and 8 nucleons at the same radius (error below 0.01 only up to 0.01 MeV^-1).

**Relation to other methods.** The contraction with a density corresponds to the normal ordering relative to a reference state in the in-medium similarity renormalization group (arXiv:1612.08315), which transforms the Hamiltonian and not the operators of the nucleons. The common exponent of an earlier section is the time-dependent coupled cluster method (arXiv:1205.4002). In the time-dependent density matrix theory the density matrices are evolved, which do not directly give the amplitude `<0| O(t) O^dag |0>`. This comparison is based on abstracts and is not a complete search of the literature.

**Consequence.** With the energy of a pair fixed, the truncation error relative to the interaction does not increase systematically with the number of nucleons in the tested range. The largest time at `l_max = 1` is 0.36 to 0.41 MeV^-1 for pairs at 6 fm, compared with `T = 1 MeV^-1` for `epsilon = 4 MeV`.

## Estimate of the error without an exact reference (exploratory, 2026-12-25)

Anthony proposed to use conservation laws as an estimate of the accuracy for systems without an exact solution. The number of nucleons and the other additive quantum numbers are conserved exactly by the truncated evolution and contain no information about the error. The norm `<0| O(t) O(t)^dag |0>` and the energy are not conserved, but they contain `2 A` operators and require the state of `A` nucleons.

**Residual of the equation of motion.** Without a truncation, `i dC/dt = <0| O(t) H O^dag |0>`. Both sides are obtained with the bras and kets of about `A/2` nucleons. The estimate is the integral of the magnitude of the difference from zero to `t` (`residual` in `rlm3d/operator_product.py`, `scripts/measure_residual.py`, `data/explore_residual.csv`). It contains only the component of the residual along the source, so that it is not a bound.

**Results.** The estimate is compared with the largest error up to the same time, for errors between 0.001 and 0.3.

| `l_max` | runs | points | median of estimate/error | range | within a factor of 2 | within a factor of 3 |
|---|---|---|---|---|---|---|
| 1 | 7 (`A` = 4, 6, 8, weights 3 and 5) | 57 | 1.06 | 0.56 to 2.44 | 95 percent | 100 percent |
| 0 | 3 (`A` = 6, 8, weights 3 and 5) | 26 | 1.73 | 0.23 to 3.26 | 50 percent | 88 percent |

- For `l_max = 0` the estimate is too small by a factor of up to 4 when the error first becomes large (three pairs, weight 3, `t` = 0.33 to 0.42 MeV^-1).
- For errors below about 0.001 the estimate is larger than the error by a factor of up to 2000, since the derivative is obtained from the correlator at discrete times. It has a lower limit of about 0.0003 to 0.0005 for the time step 0.005 MeV^-1 at `l_max = 1`, which decreases with the time step.
- The norm and the energy were computed for four of the runs. At short times their violation has the size of the error, and at later times it increases to values above 1 where the error is 0.1 to 0.2. They are therefore less suitable than the residual and also more expensive.
- A conserved norm does not imply a small error. The variational determination of the common exponent conserved the norm and had a larger error than the form without this property.

**Consequence.** The residual can be reported with every run of the separate operators that has no exact reference. It has been tested only for the contact interaction with the couplings of the previous sections and up to 8 nucleons.

**Separation of the phase (later on 2026-12-25).** The derivative of the correlator was inaccurate for sources at a large radius, where the energy of the penalty is large. The phase `exp(-i E t)` with the energy of the source is now separated, and the exact derivative at `t = 0` is used (`data/explore_residual_phase.csv`, same runs). For errors between 0.001 and 0.3 the median of the ratio is 1.02 at `l_max = 1` (range 0.44 to 2.43) and 0.91 at `l_max = 0` (0.21 to 2.07).
For smaller errors the ratio is at most 4 in place of 1850.

## Tuned couplings and the contribution of the penalty (exploratory, 2026-12-25)

Anthony asked for runs with the tuned couplings, with the estimate of the error for sizes without an exact reference. The couplings are those of `wigner_couplings` for two nucleons in the same basis (`scripts/measure_tuned.py`, `data/explore_tuned.csv`). The energy of a pair in 3S1 at `l_max = 1` is -24, -12, and -7.7 MeV at 2, 4, and 6 fm, compared with -36, -9, and -4 MeV for the constant couplings of the previous sections.
The tuned couplings are therefore weaker only at the first radius. The energies depend slightly on `N_r`.

**The penalty contributes to the interaction between the pairs.** The two-body term `r_i . r_j` of the penalty acts between different pairs, and it increases with the radius. For two pairs on opposite sides, the correlator minus that of separate pairs at `t = 0.1 MeV^-1` is 0.22, 0.33, and 0.70 at 4, 6, and 10 fm. Without the contact interaction it is 0.12, 0.27, and 0.67, and without the penalty it is 0.09, 0.06, and 0.02. The measure "10 percent of the interaction" of the previous sections contains mostly the penalty for the pairs at 6 fm. Therefore, the runs were repeated without the penalty (`--no-trap`, `data/explore_tuned_free.csv`), where only the contact interaction acts between the pairs.

**The measure of 10 percent is not sufficient.** It compares the error with the largest interaction at earlier times. For 8 nucleons at 10 fm it gives 0.87 MeV^-1, although the estimate of the error is as large as the correlator after 0.2 MeV^-1. The relevant quantity for the estimator is the Fourier transform `int dt exp(i E t - epsilon t) C(t)`.
The table contains the largest error of this integral for `E` between 0 and 20 MeV, divided by the largest contribution of the interaction between the pairs in the same range (`scripts/transform_error.py --energies 0 20`). For runs without a reference it is replaced by a bound from the estimate of the error, which is marked with "<" and is larger than the error by a factor of 1.3 to about 15 in the runs with a reference. This bound is not rigorous, since the estimate is not a bound.

| pairs, no penalty | modes | `A` | weight | time with an error below 0.01 (estimate) | `epsilon = 4 MeV` | 10 MeV | 20 MeV |
|---|---|---|---|---|---|---|---|
| 4 fm, opposite sides | 32 | 4 | 3 | 0.095 (0.07) | 0.97 | 0.24 | 0.04 |
| 4 fm, opposite sides | 32 | 4 | 5 | 0.235 (0.17) | 1.14 | 0.14 | 0.01 |
| 4 fm, both sides | 32 | 6 | 5 | 0.105 (0.10) | 0.23 | 0.05 | 0.01 |
| 4 fm, both sides | 32 | 8 | 3 | 0.04 (0.055) | 0.31 | 0.08 | 0.02 |
| 4 fm, both sides | 32 | 8 | 5 | 0.115 (0.105) | 11 | 1.6 | 0.09 |
| 6 fm, opposite sides | 48 | 4 | 3 | 0.17 (0.14) | 0.13 | 0.03 | 0.01 |
| 6 fm, opposite sides | 48 | 4 | 5 | 0.345 (0.35) | 0.20 | 0.02 | 0.00 |
| 10 fm, opposite sides | 80 | 4 | 3 | 0.55 (0.52) | 0.09 | 0.03 | 0.01 |
| 10 fm, same side | 80 | 4 | 3 | 0.14 (0.15) | 0.09 | 0.04 | 0.01 |
| 6 and 10 fm, same side | 80 | 4 | 3 | 0.83 (0.61) | 0.56 | 0.38 | 0.22 |
| 10 fm, both sides | 80 | 8 | 3 | (0.14) | < 0.82 | < 0.14 | < 0.02 |

The runs end at 0.4 MeV^-1 for 32 modes with 6 and 8 nucleons, at 0.6 MeV^-1 for the other runs with 32 and 48 modes, and at 1 MeV^-1 for 80 modes. The part of the integral after the end is omitted in all correlators, and it is not negligible for `epsilon = 4 MeV` and the shorter runs. The time steps are 0.005 MeV^-1, and 0.01 MeV^-1 for 80 modes.

- The estimate of the error reproduces the time with an error below 0.01 within 30 percent in all runs except one (0.055 in place of 0.04 MeV^-1).
- With `epsilon = 10 MeV` the error is 2 to 4 percent for two pairs at the same radius of 6 or 10 fm. With `epsilon = 4 MeV` it is 9 to 20 percent.
- For pairs at 6 and 10 fm on the same side the interaction is small (0.06), and the relative error is 20 to 60 percent.
- For 8 nucleons at 4 fm the run with the weight 5 diverges before 0.4 MeV^-1, so that the integral over the full time is not useful. A shorter time has to be used in this case.
- With the penalty and 48 modes, 8 nucleons at 6 fm have an estimated error below 0.01 up to 0.085 MeV^-1 with the weight 3 and 0.13 MeV^-1 with the weight 5. The run with the weight 5 required 53 minutes with other programs on the same machine. At `l_max = 2` and 4 fm the time is 0.095 MeV^-1 for 4 nucleons and 0.025 MeV^-1 (estimate) for 8 nucleons with the weight 3.

**Consequence.** The weights 3 and 5 give the low-energy part of the interaction between separated pairs within a few percent for `epsilon >= 10 MeV` and within 10 to 20 percent for `epsilon = 4 MeV` at 6 to 10 fm. According to "Errors of the correlators in the LSZ reduction at a large epsilon", the estimator for bound states requires a smaller `epsilon`. The sources consist of pairs at one point of the radial lattice and are not deuterons with a momentum. The results at 6 fm in the previous sections have to be read with the contribution of the penalty in mind.

## Neutron-deuteron scattering with separately evolved operators and sources with the deuteron (exploratory, 2026-12-25)

Anthony asked for sources with the wavefunction of the deuteron, and for the scattering of a neutron and a deuteron with this method and the RESOS estimator. The quartet channel is used, with the couplings `C(L, r_n)` and `omega = 1 MeV` of Stage 12. The code is `rlm3d/nd_separate.py`, with `tests/test_nd_separate.py`,
`scripts/measure_nd_separate.py`, and `scripts/measure_nd_field.py`.

**Weight.** The operators `c(t)` of the pair act first and are exact with weight 3. The operator of the other neutron acts on two nucleons, so that it is exact with weight 5. This was checked (error of `1e-5` from the time step). Therefore, weight 5 has no truncation for three nucleons, and weight 3 is the only truncation that can be tested with this system.

**Correlator with weight 3 at the size of a scattering calculation.** With weight 3 and the deletion of the terms of rank 3, the neutron interacts with one nucleon of the pair at a time. The product of the operators is then a product of evolutions in which one pair interacts, which are computed from the levels of two nucleons with a fixed total angular momentum.
This is the same truncation without the tensors of `c(t)`, and it agrees with the operators to `1e-5` to `1e-3` (time step of the operators) for up to 72 modes. The form `half` is `<0| O(t/2) O^dag(-t/2) |0>`, in which each operator is evolved for half of the time. It requires the state of three nucleons.

**Mean field of the pair.** The field is the density of the pair, averaged over the sources. The table contains the largest error divided by the connected correlator at the same time (`data/explore_nd_field.csv`).

| `N_r`, `l_max` | source | `t` (MeV^-1) | terms deleted | mean field | `half` |
|---|---|---|---|---|---|
| 6, 1 | point | 0.2 | 0.34 | 0.37 | 0.18 |
| 6, 1 | deuteron | 0.2 | 0.26 | 0.27 | 0.14 |
| 6, 1 | deuteron | 0.4 | 0.83 | 0.83 | 0.53 |
| 4, 2 | point | 0.2 | 0.58 | 0.52 | 0.21 |
| 4, 2 | deuteron | 0.2 | 0.15 | 0.12 | 0.09 |
| 4, 2 | deuteron | 0.4 | 0.28 | 0.33 | 0.26 |
| 4, 2 | deuteron | 0.6 | 0.35 | 0.44 | 0.41 |

The field does not reduce the error systematically, and it increases the error in most cases for `t >= 0.4 MeV^-1`. This differs from the pairs at one radius of the previous sections. A likely reason is that the deuteron contains only two nucleons, whose correlation is not contained in a density, and that the bare contact interaction in the field is much stronger than the scattering of two nucleons. This was not tested.

**Interpolation for sources with the deuteron.** The interpolation of Stage 12 to the momentum of the energy is valid for the pair operator at one point. If it is applied to sources with the deuteron, the amplitude of the exact correlators is wrong by a factor of 10 or more, while the fit still gives scattering lengths near 5 fm. These values are not results. For sources with the deuteron the external
momenta enter through `b(k, q) = (m/2) int dx 1/(k^2/4 + q^2 + k q x + gamma^2)`, which does not depend on the energy, and the exchange of a nucleon contains the wavefunctions of both deuterons (`on_shell_weights` in `rlm3d/nd_estimator.py`). With the amplitudes of the STM equation at the three or four momenta of a wall at 18 fm and `E = 0.5 MeV`, the relative error of `f` is

| | `epsilon = 1` | 2 | 4 MeV |
|---|---|---|---|
| pair at one point | 0.009 | 0.030 | 0.38 |
| deuteron | 0.003 | 0.008 | 0.024 |

Therefore, with sources that contain the deuteron, the interpolation itself does not require `epsilon` of 1 MeV. This removes one of the two obstacles of "Errors of the correlators in the LSZ reduction at a large epsilon". The increase of the errors of the amplitudes by the interpolation remains.

**Amplitudes** for `a = 2 fm`, `l_max = 6`, and a wall at 18 fm with four momenta below 0.42 fm^-1 (`data/explore_nd_separate.csv`). The fifth momentum does not create the pole of the deuteron (`Z = 0.05`) and has to be omitted before the matrices are inverted. The first four rows contain the largest error of `T(k', k)` at `E = 0.5 MeV` from the truncation, divided by the largest amplitude.

| | `epsilon = 1` | 2 | 4 | 10 MeV |
|---|---|---|---|---|
| point, weight 3 | 0.72 | 0.58 | 0.51 | 0.34 |
| point, `half` | 0.39 | 0.43 | 0.23 | 0.20 |
| deuteron, weight 3 | 0.46 | 0.29 | 0.13 | 0.03 |
| deuteron, `half` | 0.51 | 0.33 | 0.13 | 0.02 |
| deuteron, difference of the lattice and the continuum | 0.48 | 0.41 | 0.35 | 0.33 |
| point, `f` at the momentum of the energy, weight 3 | 1.1 | 0.47 | 1.1 | 1.6 |
| deuteron, `f` at the momentum of the energy, weight 3 | 0.91 | 0.98 | 1.6 | 0.07 |

- The sources with the deuteron reduce the error of the amplitudes at real momenta by a factor of 4 at `epsilon = 4 MeV` and of 12 at 10 MeV. At `epsilon = 1 MeV` the factor is 1.6.
- The amplitude `f` at the momentum of the energy has an error of order one with weight 3 for `epsilon <= 4 MeV` and both sources, also at `E = 2 MeV`. At `epsilon = 10 MeV` the amplitude of the exact correlators is wrong by more than a factor of 50 from the interpolation of the lattice data, so that the small error of the truncation is not relevant.
- Scattering length. At `epsilon = 1 MeV` the exact correlators, i.e. weight 5, give 5.07 fm with the pair at one point and 6.0 fm with the deuteron, compared with 4.98 fm for the same fit to the STM equation. Weight 3 gives 1.4 and -1.3 fm, and `half` gives 3.6 and -25 fm. The scattering length is not obtained with weight 3.
- The fit returns a value between 2.4 and 4.6 fm for `epsilon >= 4 MeV` even if the connected correlator is set to zero (form `zero`). The agreement of scattering lengths at such `epsilon` is therefore not a test, and the amplitudes have to be compared.
- For `l_max = 8` with a wall at 18 fm, the errors of the amplitudes from weight 3 with the deuteron are 0.46, 0.29, 0.14, and 0.03 for `epsilon` of 1, 2, 4, and 10 MeV, and the scattering lengths at 1 MeV are 5.07 fm (exact) and 1.3 fm (weight 3) for the pair at one point, and 6.1 and -1.7 fm for the deuteron. The conclusions are also the same for `l_max = 4` with a wall at 14 fm.
- The largest difference of the lattice and the continuum for the sources with the deuteron is in the matrix elements with the fourth momentum. The scattering length from these sources is 1 fm larger than that of the continuum also without a truncation, so that these lattices are less accurate for them than for the pair at one point.
- A continuation of the correlators in time from the matrices at short times (transfer tensors) was also tested (not in the repository). It fails for the truncated correlators, and also with the exact ones up to 2 MeV^-1 the error at 4 MeV^-1 is as large as 20 to 70 percent, since the states of a few momenta are not closed on these lattices.

**Consequence.** The truncation of weight 3 omits the repeated scattering of the neutron from both nucleons of the deuteron, which determines the scattering length. For three nucleons weight 5 is required, and it is the exact evolution, so that this system does not show an advantage of the method. The first system in which weight 5 is a truncation contains four nucleons, for which the exact correlators of
two deuterons with `S = 2` exist as a reference (`data/explore_dd_reference_*.npz`). **Proposal, not decided.** Weight 5 is tested for two deuterons with `S = 2` with sources that contain the deuteron, where the first question is the error of the amplitudes at `epsilon` of 2 to 4 MeV.

## Two deuterons with separately evolved operators of weight 5 (exploratory, 2026-12-26)

Anthony approved the test of weight 5 for two deuterons with `S = 2`, which is the first system in which weight 5 is a truncation. The code is `rlm3d/dd_separate.py`, with `tests/test_dd_separate.py`, `scripts/measure_dd_separate.py`, and `data/explore_dd_separate*`. The sources contain the wavefunctions of both deuterons.

**Method.** The operators act in the order p1, n1, p2, n2. With weight 5 the first three operators are exact, and the operator of n2 contains the interaction with up to two of the other three nucleons. As for the neutron and the deuteron, the product is a combination of exact evolutions of two and three nucleons that act on states of four nucleons with a fixed
total angular momentum. This form contains no other approximation. It agrees with the tensors of `c(t)` for the weights 3 and 5 within `1e-5` in a basis of 16 modes, and weight 7 agrees with the exact evolution. A third form evolves the second pair as one operator `c c` with up to one `c^dag` (weight 4), in which the second pair interacts with one nucleon of the first pair at a time. It
was also compared with its tensors.

**Penalty.** The penalty of the center of mass acts between the deuterons, and its truncation has an error also without an exchange of nucleons. Therefore, the disconnected correlator was computed with the same truncation and subtracted. Without the penalty it is exact (`1e-14`). The error of the full correlator with weight 3 is larger than the connected correlator from `0.2 MeV^-1` on because of the penalty. For weight 5 this contribution is small up to about `0.5 MeV^-1`.

**Error of the connected correlator**, divided by its largest element at the same time, for `a = 2 fm`.

| `l_max`, wall | `t` (MeV^-1) | weight 3 | weight 4 (pair) | weight 5 |
|---|---|---|---|---|
| 4, 12 fm | 0.1 | 0.10 | 0.17 | 0.04 |
| 4, 12 fm | 0.2 | 0.47 | 0.71 | 0.44 |
| 4, 12 fm | 0.4 | 0.75 | 1.4 | 1.2 |
| 4, 16 fm | 0.1 | 0.11 | 0.28 | 0.06 |
| 4, 16 fm | 0.2 | 0.50 | 0.73 | 0.38 |
| 4, 16 fm | 0.4 | 1.1 | 1.3 | 1.2 |
| 6, 12 fm | 0.1 | 0.10 | 0.18 | 0.05 |
| 6, 12 fm | 0.2 | 0.46 | 0.66 | 0.42 |
| 6, 12 fm | 0.4 | 0.58 | 0.97 | 0.87 |

**Error of the amplitudes `T(k', k)`** at real momenta below 0.5 fm^-1 and `E = 0.5 MeV`, divided by the largest amplitude.

| `l_max`, wall | form | `epsilon = 1` | 2 | 3 | 4 | 10 MeV |
|---|---|---|---|---|---|---|
| 4, 16 fm | weight 3 | 0.61 | 0.60 | 0.49 | 0.40 | 0.16 |
| 4, 16 fm | weight 5 | 2.1 | 1.9 | 1.4 | 0.95 | 0.16 |
| 6, 12 fm | weight 3 | 0.59 | 0.73 | 0.63 | 0.51 | 0.20 |
| 6, 12 fm | weight 5 | 1.5 | 1.6 | 1.2 | 0.84 | 0.17 |

- Weight 5 reduces the error by a factor of about 2 at `0.1 MeV^-1`. From about 0.25 to `0.3 MeV^-1` on it is not more accurate than weight 3 in most cases, and the error is of the size of the connected correlator for both.
- The amplitudes at `epsilon` of 1 to 4 MeV have errors of 40 to 200 percent. An amplitude of zero has an error of 100 percent in this measure, so that weight 5 is not useful for `epsilon <= 3 MeV`. At 10 MeV both weights have errors of 16 to 21 percent.
- The time with a small error does not change between walls at 12 and 16 fm or between `l_max = 4` and 6, although the contact interaction at the first radius increases from -87 to -140 MeV. Therefore, the strength of the contact interaction at the first radius does not determine this time.
- The runs end at 2.5, 2.0, and `1.5 MeV^-1`, and the part of the integral after the end is omitted. It is not negligible for `epsilon = 1 MeV`.
- The fitted scattering lengths at `epsilon >= 4 MeV` with degree 2 are 2.9 to 3.0 fm for all forms, also with amplitudes that are wrong by 90 percent. As for the neutron and the deuteron, they are not a test. The scattering length from the exact correlators depends strongly on the degree of the interpolation at these sizes and is not a result.
- The mean field was not tested for two deuterons.

**Consequence.** Separately evolved operators with weight 5 do not give the scattering of two deuterons at low energy. Together with the result for three nucleons, the truncation gives the scattering of bound states only if the weight is sufficient for the exact evolution. The expansion in the number of nucleons that interact with one operator is an expansion at short times (up to about 0.1 to `0.2 MeV^-1` here), while the
estimator requires times of about `1/epsilon`. **Proposal, not decided.** The work on low-energy scattering with a cutoff of the weight ends here. Quantities that require only short times, i.e. `epsilon` of 10 MeV or more, are the remaining application of this method.

## Pair operators with a mean field from the other pair (exploratory, 2026-12-26)

Anthony proposed to evolve products of two operators and to apply the mean field to both. For two deuterons with `S = 2` the operator is `sum_a A_a B_a`, where `A_a` and `B_a` are products `c c` of a proton and a neutron with the wavefunction of the deuteron (`rlm3d/pair_field.py`, `tests/test_pair_field.py`, `scripts/measure_pair_field.py`, `data/explore_pair_field.csv`).
`B(t)` contains the terms `c c` and `c^dag c c c` (rank 3, weight 4), and the terms `c^dag c^dag c c c c` are deleted or replaced by their contractions with the density of the other pair. `A(t)` acts on the vacuum and is exact without a field. In the form `second` only `B` contains the field, and in the form `both` each operator contains the field of the other one.
With rank 4 the correlator is exact, and with rank 3 without a field it is that of weight 4 of the previous section (`1e-4`, from the time step).

The table contains the error divided by the connected correlator at the same time. The source is a Gaussian function of the distance of the deuterons with the center given in the table.

| `l_max`, wall, distance (fm) | `t` (MeV^-1) | weight 5, single `c` | rank 3, deleted | rank 3, `second` | rank 3, `both` | rank 2, `second` | rank 2, `both` |
|---|---|---|---|---|---|---|---|
| 1, 4, 4 | 0.2 | 0.57 | 0.53 | 0.20 | 0.34 | 0.46 | 0.29 |
| 1, 4, 4 | 0.4 | 1.6 | 0.23 | 0.49 | 0.86 | 0.78 | 1.6 |
| 1, 6, 5 | 0.2 | 0.28 | 0.28 | 0.11 | 0.21 | 0.67 | 0.28 |
| 1, 6, 5 | 0.4 | 0.22 | 0.41 | 0.27 | 0.45 | 0.79 | 0.48 |
| 1, 6, 5 | 0.8 | 1.2 | 0.54 | 0.35 | 0.35 | | |
| 1, 8, 6 | 0.2 | 0.23 | 0.33 | 0.11 | 0.15 | 0.89 | |
| 1, 8, 6 | 0.4 | 0.46 | 0.41 | 0.30 | 0.28 | 0.80 | |
| 1, 8, 6 | 0.8 | 0.17 | 0.50 | 0.50 | | | |
| 2, 4, 4 | 0.1 | 0.39 | 0.77 | 0.54 | 0.66 | 1.3 | 0.70 |
| 2, 4, 4 | 0.2 | 1.2 | 1.4 | 0.98 | 1.0 | 1.1 | 0.60 |

The integrated error `int dt exp(-epsilon t) |error|`, divided by the same integral of the connected correlator, measures the error of the Fourier transform with the full weight of late times. It contains no cancellation. For the runs up to 1.2 and `1.0 MeV^-1` with walls at 6 and 8 fm (`l_max = 1`) it is

| form | 6 fm, `epsilon = 4` | 10 | 20 MeV | 8 fm, `epsilon = 4` | 10 | 20 MeV |
|---|---|---|---|---|---|---|
| weight 5, single `c` | 0.29 | 0.13 | 0.04 | 0.29 | 0.17 | 0.05 |
| rank 3, deleted | 0.40 | 0.18 | 0.06 | 0.32 | 0.22 | 0.09 |
| rank 3, `second` | 0.24 | 0.08 | 0.02 | 0.23 | 0.10 | 0.03 |
| rank 3, `both` | 0.33 | 0.14 | 0.04 | | | |

- For `l_max = 1` the field in the second operator reduces the error of the rank 3 by a factor of 2.5 to 4 up to about `0.2 MeV^-1` and gives a smaller error than weight 5 in this range. After 0.4 to `0.6 MeV^-1` the reduction is small or absent.
- For `l_max = 2` the reduction is a factor of about 1.4, and the error is as large as the connected correlator at `0.2 MeV^-1`. Only a wall at 4 fm was computed, where the deuterons overlap. The dependence on `l_max` at a larger wall is not known.
- With the rank 3 the field in both operators is less accurate than in the second one in most cases. The second operator contains a part of the interaction between the pairs explicitly, so that a field in the first one counts it twice. With the rank 2, where the field is the only interaction between the pairs, the field in both operators is more accurate up to 0.2 to `0.3 MeV^-1`.
- For `epsilon = 4 MeV` the integrated error is 23 to 24 percent of the connected part, compared with 32 to 40 percent without the field. The amplitudes were not computed, since the walls are too close for scattering.

**Consequence.** The mean field in pair operators is the most accurate form with a low weight that was tested for two deuterons at `l_max = 1`, and it extends the time with an error below about 10 percent only to `0.2 MeV^-1`. The estimator requires `T` of 4 to 8 divided by `epsilon`, i.e. 1 to `2 MeV^-1` for `epsilon = 4 MeV`. The method is accurate to 2 to 10 percent only for `epsilon` of 10 to 20 MeV.

### Pair operators with a mean field at `l_max = 2` and larger walls (2026-12-26)

**Faster evolution.** The equations of motion of the pair operator with the rank 3 and the field are written explicitly (`PairRankThree` and `FastPairFields` in `rlm3d/pair_field.py`). The isospin of the pair is zero, so that only one block of the tensor of `c^dag c c c` is stored. The conservation of the magnetic quantum number and of the parity reduces every term to products of small matrices.
The result agrees with the general form to a relative accuracy of `1e-12` for the derivative and to `1e-9` for the correlator, and it is 20 times faster for 48 modes. The runs with walls at 6, 8, and 10 fm required 10, 55, and 67 minutes for one form.

The table contains the error divided by the connected correlator at the same time for `l_max = 2` (`data/explore_pair_field.csv`). The distance of the deuterons increases with the wall.

| wall, distance (fm) | `t` (MeV^-1) | weight 5, single `c` | rank 3, deleted | rank 3, `second` | rank 3, `both` |
|---|---|---|---|---|---|
| 6, 5 | 0.1 | 0.14 | 0.36 | 0.20 | 0.27 |
| 6, 5 | 0.2 | 0.59 | 0.86 | 0.62 | 0.64 |
| 6, 5 | 0.4 | 1.1 | 1.1 | 0.64 | 1.0 |
| 6, 5 | 0.6 | 0.73 | 2.7 | 1.4 | 2.0 |
| 8, 6 | 0.1 | 0.07 | 0.14 | 0.09 | |
| 8, 6 | 0.2 | 0.35 | 0.54 | 0.36 | |
| 8, 6 | 0.4 | 1.0 | 0.90 | 0.71 | |
| 8, 6 | 0.6 | 1.1 | 1.2 | 0.90 | |
| 10, 7 | 0.1 | 0.06 | 0.04 | 0.09 | |
| 10, 7 | 0.2 | 0.12 | 0.26 | 0.17 | |
| 10, 7 | 0.3 | 0.38 | 0.62 | 0.45 | |

- The error of all forms decreases with the distance of the deuterons and the wall. The field reduces the error of the pair operators by a factor of 1.3 to 1.8 in most cases, which is less than for `l_max = 1` at early times. At 10 fm and `0.1 MeV^-1` the field increases the error.
- The field in the second operator is not more accurate than weight 5 up to `0.2 MeV^-1`. It is more accurate at 6 and 8 fm between about 0.3 and `0.5 MeV^-1`, and it is less accurate at 10 fm up to `0.3 MeV^-1`, where this run ends.
- The integrated error for `epsilon` of 4, 10, and 20 MeV at 8 fm is 0.61, 0.31, and 0.12 with the field, 0.91, 0.44, and 0.18 with the deletion, and 0.74, 0.37, and 0.12 with weight 5 (runs up to `1 MeV^-1`). For `l_max = 1` at the same wall it is 0.23, 0.10, and 0.03 with the field.

**Consequence.** The advantage of the mean field in pair operators at `l_max = 1` is mostly lost at `l_max = 2`, and a larger wall does not restore it relative to weight 5. For `epsilon = 4 MeV` no form with a low weight gives the interaction of two deuterons at `l_max = 2` with an error below 60 percent at 8 fm in this measure. **Proposal, not decided.** This confirms the proposal of the section
"Two deuterons with separately evolved operators of weight 5" to end the work on low-energy scattering with a cutoff of the weight.

## Note on the separately evolved operators (2026-12-26)

The method, the scattering of a neutron and a deuteron, that of two deuterons, and the pair operators with a mean field are described in `writeup/separate_note.tex`, on Anthony's request. The figures are drawn with `scripts/plot_separate.py`. 
**Decision of Anthony (2026-12-26).** The work on low-energy scattering with separately evolved operators and a cutoff of the weight ends here, including the mean field. The code, the data, and the note are kept. The proposed response function at short times was not started.

## Mean field propagation on a cubic lattice (exploratory, 2026-12-26)

Anthony asked for the code that is required to use the mean field propagation on a cubic lattice in place of the basis `|r l m>`. The lattice is in `rlm3d/cubic.py`, with tests in `tests/test_cubic.py` and measurements in `scripts/measure_cubic.py`
(`data/explore_cubic_rows.csv`, `data/explore_cubic_separate.csv`, `data/explore_cubic_phase.csv`). The code of the basis `|r l m>` is kept.

**Formulation.** The modes are `(x, y, z, spin, isospin)` on `L^3` sites with periodic boundary conditions. The kinetic term is the nearest neighbor stencil, and the contact interaction has the Wigner form at one site with constant `C_S` and `C_T`. A three-body coupling `D` is included and has not been tuned.
The total momentum is conserved, so that the center of mass separates exactly without a penalty. The interaction is diagonal in the modes apart from one exchange of spins at each site, and its factors commute. Therefore, the Trotter error comes only from the kinetic term.
The couplings follow from `1/C = m/(4 pi a_s) - 0.252731 m/a`, which is the condition for the scattering length on the infinite lattice.

**Engines.** `prop_mean_field.py`, `prop_rows.py`, and `separate_field.py` are used without a change, since they depend only on the fermion terms and the Trotter factors. `NucleonBasis` in `prop_numba.py` has a new argument `codes` for the quantum numbers of the modes.
The operator `O` can be placed at the origin with the readout at total momentum zero. This starts from one product of operators in place of `L^3`. The two are equal in continuous time and differ by the Trotter error.

**Tests.** The interaction is compared with its definition in the Fock space, the kinetic term with the dispersion relation, and the correlator of the pair with the solution of the relative motion (`pair_spectrum`), which can be used up to large `L`. The amplitude at `L = 80` gives the two scattering lengths with an error of `1/a_s` below `0.001 fm^-1`. The propagation with the exact replacements agrees with the state to `1e-11` for
two nucleons (`L` = 2 and 3) and for three nucleons with `D` (`L = 2`).

**Replacement of removed monomials**, for `a = 2 fm`, 3S1, and `dt = 0.005 MeV^-1`. The error is the largest one up to the time `t` for the correlator with total momentum zero and `C(0) = 1`, relative to the state with the same Trotter circuit. For two nucleons the state has the given number of amplitudes.

| `A` | `L` | modes | amplitudes | rule | `delta` | `t` (MeV^-1) | error | mean rows |
|---|---|---|---|---|---|---|---|---|
| 2 | 2 | 32 | 64 | `k_max = 2`, deletion | `1e-4` | 0.2 | 1.3 | 210 |
| 2 | 2 | 32 | 64 | `k_max = 2`, `mean` | `1e-4` | 0.2 | 0.11 | 230 |
| 2 | 2 | 32 | 64 | `k_max = 2`, `mean` | `1e-6` | 0.2 | 8e-4 | 250 |
| 2 | 2 | 32 | 64 | `k_max = 4`, `mean` | `1e-6` | 0.095 (limit of the time) | 3e-4 | 6.4e3 |
| 2 | 3 | 108 | 729 | `k_max = 2`, `mean` | `1e-6` | 0.2 | 0.002 | 2.7e3 |
| 2 | 4 | 256 | 4096 | `k_max = 2`, `mean` | `1e-6` | 0.15 (limit of the time) | 0.005 | 1.2e4 |
| 3 | 2 | 32 | 712 | `k_max = 3`, deletion | `1e-6` | 0.1 | 0.99 | 3.6e3 |
| 3 | 2 | 32 | 712 | `k_max = 3`, `mean` | `1e-6` | 0.1 | 0.002 | 4.7e3 |
| 3 | 2 | 32 | 712 | `all` | `1e-6` | 0.1 | 1e-4 | 650 |

- The replacement by the mean field reduces the error as in the basis `|r l m>`. The most accurate rules with few rows are again those that store the state of the `A` nucleons, with up to `2^A` monomials for each amplitude.
- For total momentum zero the errors of the cutoff `delta` add over all sites. At `L = 4` the error is 0.4 to 1.4 for `delta = 1e-4` and all four rules, and `delta = 1e-6` is required.

**Separately evolved operators**, for `A = 3` nucleons at one site, `L = 2`, and the field `state`. The table contains the largest time in MeV^-1 with an error below 0.01 (0.05 in parentheses), with a resolution of 0.005. `V = C_3S1/a^3` is the energy of a pair at one site.

| `a` (fm) | `V` (MeV) | weight 1 | weight 3 | product of `V` and the first time for weight 3 |
|---|---|---|---|---|
| 2 | -46 | 0.005 (0.01) | 0.02 (0.03) | 0.9 |
| 3 | -22 | 0.015 (0.03) | 0.045 (0.065) | 1.0 |
| 4 | -13 | 0.03 (0.05) | 0.085 (0.12) | 1.1 |

- At `a = 2 fm` the time for weight 3 is that of `l_max = 1` (0.0125 to 0.025), where `V = -36 MeV`. The lattice does not remove the limitation of the separate operators at this spacing, although the interaction is nearly diagonal in the modes. Without the field the time is zero.
- The time is approximately proportional to `1/V`. On the lattice `V` is approximately proportional to `a^-2` and does not depend on `L`, so that a larger spacing increases the time. With `C_S = C_T = 0` the operators with weight 1 are exact (`1e-13`).
- For `A = 4` and `a = 2 fm` the time for weight 3 is 0.015 (0.025).

**Exact phase shifts.** For 3S1, `a = 2 fm`, `epsilon = 4 MeV`, and `E` between 1 and 10 MeV, `p cot(delta)` at `L = 16` and 24 differs by less than `0.006 fm^-1`. At `L = 8` the difference is up to `0.025 fm^-1`. Therefore, the estimator requires `L a` of about 32 fm at this `epsilon`, which corresponds to 16384 modes at `a = 2 fm`.

**Limits.** The propagation was tested only for `L <= 4`, which is too small for a phase shift, and the separate operators only for `L = 2`. The results for the separate operators use the density of the state of the preceding nucleons. Neither the symmetry under translations nor the locality of the factors is used in the engines, and every factor
tests all stored monomials. Larger sizes require these two changes.

## Engines for larger cubic lattices, and test of the separate operators (exploratory, 2026-12-26)

Anthony confirmed the setup of the previous section, decided that the lattice is used alongside the basis `|r l m>` to compare their performance, and asked for the scalability of the engines first and the test of the separate operators second.

**Majorana propagation at total momentum zero** (`rlm3d/prop_cubic.py`). A group of links with one direction and parity acts on every Majorana operator as a linear map, and the interaction is a table for the 256 products of the operators of one site. For even `L` these groups are invariant under translations by an even number of sites, so that one monomial is stored for `(L/2)^3` translated ones.
The truncation is applied at the end of a group and not after every rotation, where the replacement of `Z_k` by its vacuum value is exact. The results agree with the state and the same Trotter circuit to `1e-12` for two nucleons (`L` = 2 to 4), three nucleons (`L` = 2 and 4), and four nucleons (`L = 2`).

- For 3S1 at `L = 4` it stores 512 monomials, and `prop_mean_field.py` with the operator at the origin stores about 1.2e4. At `L = 16` (16384 modes) it stores 32768 monomials and requires 0.9 s for each step.
- Phase shift of 3S1 from the propagated correlator, for `L = 16`, `a = 2 fm`, `T = 1.5 MeV^-1`, `epsilon = 4 MeV`, and `delta = 1e-6`, with the extrapolation in `dt^2` from `dt = 0.01` and 0.005 (`data/explore_cubic_propagated.csv`). `exact` is the correlator of the exact solution with the same `T`.

| `E` (MeV) | `p cot(delta)`, `dt = 0.005` | extrapolated | exact (fm^-1) |
|---|---|---|---|
| 1 | -0.1758 | -0.1775 | -0.1774 |
| 2 | -0.1791 | -0.1807 | -0.1806 |
| 5 | -0.1943 | -0.1955 | -0.1954 |
| 10 | -0.2135 | -0.2134 | -0.2133 |

This rule is the state of the pair. The result therefore tests the engine and the estimator on the lattice, and not a truncation that stores fewer coefficients than the state.

An index of the stored rows by site was tested in `prop_mean_field.py`. It gave identical results and reduced the time by only 10 percent at `L = 4`, and it was not kept.

**Separate operators without the state of `A` nucleons** (`rlm3d/separate_cubic.py`). This engine removes the first item under "What is missing for larger systems" on the lattice, up to weight 3.

- The products `c^dag c c` are stored as at most five arrays over three sites for each operator. The interaction and the field `separate` change only elements with equal sites, apart from factors of the legs.
- The matrix element `<0| c_1(t) ... c_A(t) c^dag ... c^dag |0>` is evaluated with a coherent state of anticommuting variables. Each operator maps this state to a coherent state, so that only functions of one site are stored. The number of these functions increases exponentially with `A` and does not depend on the lattice.
- The results agree with `separate_field.py` for `A` = 2 to 4 up to the Runge-Kutta error, which decreases as `dt^4`. The matrix element is also tested with random coefficients for `A = 4`.
- One step requires 0.2 s for `A = 8` at `L = 3` (108 modes) and 0.9 s for `A = 4` at `L = 4` (256 modes), and the matrix element requires 0.8 s for `A = 8`. For `A = 8` at `L = 4` the state would have about 1.7e13 amplitudes, and 9.2e6 coefficients are stored. The memory increases as `L^9`, which limits this form to about `L = 5`.

**Results.** Largest time in MeV^-1 with an absolute error below 0.01 (0.05 in parentheses) for weight 3, the field `separate`, `C(0) = 1`, and all nucleons at one site (for `A > 4` at two neighboring sites). The time step is 0.0025 (`data/explore_cubic_operators.csv`).

| `a` (fm) | `V` (MeV) | `A = 3`, `L = 2` | `A = 3`, `L = 3` | `A = 3`, `L = 4` | `A = 4`, `L = 2` | `A = 4`, `L = 3` | `A = 6`, `L = 2` | `A = 8`, `L = 2` |
|---|---|---|---|---|---|---|---|---|
| 2 | -46 | 0.02 (0.0275) | 0.025 (0.035) | 0.0275 (0.035) | 0.015 (0.0225) | 0.02 (0.0275) | 0.0175 (0.0225) | |
| 3 | -22 | 0.0475 (0.065) | 0.06 (0.08) | 0.06 (0.08) | 0.0375 (0.05) | 0.0475 (0.065) | 0.04 (0.055) | 0.035 (0.0475) |
| 4 | -13 | 0.085 (0.1125) | 0.105 (0.1425) | 0.1075 (0.1425) | 0.065 (0.09) | 0.085 (0.115) | 0.07 (0.095) | |

- The time does not decrease with the size of the lattice, and it is nearly the same at `L = 3` and 4. It has no systematic dependence on `A` between 4 and 8.
- It increases by a factor of about 4 from `a = 2` to 4 fm. The product of `|V|` and the time is 0.7 to 1.4.
- With weight 1 it is 2.5 to 4 times shorter.
- The runs for `A = 8` at `L = 3` and 4 have no reference. The correlators for the two values of `L` agree within 0.003 up to 0.04 MeV^-1.

**Separated nucleons.** Four nucleons at different sites with the distance `sqrt(2) a`. `|C|` decreases to values below 0.1, so that the relevant measure is the largest time with an error below `0.05 |C(t)|`.

| `a` (fm) | `L` | weight 1 | weight 3 |
|---|---|---|---|
| 3 | 2 | 0.1 | 0.185 |
| 3 | 3 | 0.155 | 0.21 |
| 4 | 2 | 0.175 | 0.335 |
| 4 | 3 | 0.275 | 0.38 |

These times are 3 to 4 times longer than those for four nucleons at one site with an error below 0.05, where `|C|` is close to 1. At later times the correlator of the truncated operators has an error of the size of the correlator itself.

**Comparison with the basis `|r l m>`** for weight 3 and the field `separate`, with nucleons at one point (`scripts/measure_weight.py`, `data/explore_weight.csv`, `a = 2 fm`). `V` is the energy of a pair at the first radius or at one site. The coefficients are the products of weight 3 of one operator that are allowed by the quantum numbers.

| basis | modes | coefficients | `V` (MeV) | `A = 3` | `A = 4` | product of `V` and the time |
|---|---|---|---|---|---|---|
| `l_max = 1` | 16 | 44 | -36 | 0.02 | 0.0125 | 0.7, 0.45 |
| `l_max = 1` | 32 | 356 | -36 | 0.02 | | 0.7 |
| `l_max = 0` | 12 | 117 | -9 | 0.0925 | 0.0725 | 0.8, 0.65 |
| lattice, `a = 2 fm`, `L = 3` | 108 | 9.8e4 | -46 | 0.025 | 0.02 | 1.2, 0.9 |
| lattice, `a = 4 fm`, `L = 3` | 108 | 9.8e4 | -13 | 0.105 | 0.085 | 1.4, 1.1 |

At an equal energy of a pair the time on the lattice is longer by a factor of about 1.5 to 2. The lattice requires more coefficients (5.6e3 for `l_max = 1` and `N_r = 5`, and 1.3e6 for `L = 4`). In the basis `|r l m>` the evaluation without the state has not been implemented. The couplings of the two bases are not tuned to the same observable (the table for `|r l m>` uses fixed values), and the sources differ, so that this comparison is
qualitative.

**Consequence.** The engines are no longer the limit up to about `L = 5` and `A = 8`. The limit is the time with a small error, which is 0.1 MeV^-1 for nucleons at one site and 0.2 to 0.4 MeV^-1 for separated nucleons in the best cases, and the estimator with `epsilon = 4 MeV` uses `T = 1 MeV^-1`. A larger spacing decreases `|V|`, and `a = 4 fm` corresponds to a momentum cutoff
`pi/a` of 155 MeV. Weight 5 at `L = 3` would require arrays over five sites with 1.4e7 elements for each set of components.

## Separate operators at weight 5 on the cubic lattice (exploratory, 2026-12-26)

Anthony asked for weight 5 after the results of the previous section. The engine is `rlm3d/separate_sparse.py`, the runs are made with `python scripts/measure_cubic.py sparse L A`, and the results are in `data/explore_cubic_sparse.csv`.

**Storage.** The number of products of weight 5 with the conserved spin and isospin is 2.5e5 for one operator at `L = 2`, 1.2e8 at `L = 3`, and 8.9e9 at `L = 4`. Therefore, the products are stored in a hash table, and those with a coefficient below `delta` are deleted at the end of every step.

**Trotter step (order confirmed by Anthony on 2026-12-26).** The step is `K(dt/2) V(dt) K^T(dt/2)`. `K` applies the links in the x, y, and z directions in this order, with the links that start at even sites before those that start at odd sites, and the link across the boundary last for odd `L`. `K^T` is the opposite order, and `V` is the contact interaction at all sites.
The hopping terms in different directions commute, so that the Trotter error comes from the even and odd links of one direction and from `K` and `V`. For `L = 2` all links commute. The largest Trotter error of the correlator of four nucleons at `L = 2` is 4e-3 for nucleons at one site (`a = 4 fm`, `dt = 0.01`, up to 0.16 MeV^-1, and `a = 2 fm`, `dt = 0.0025`, up to 0.04) and 1e-4 for separated nucleons (up to 0.4). It decreases by a factor of 4 for half the step.

**Removal of products within a step.** If the removal is applied after a finite step of the interaction, the error is linear in `dt` (0.006 for `dt = 0.00125` at `a = 3 fm`). The derivative with the removal is integrated instead with the fourth order Runge-Kutta method for the operators that are truncated, and the error is of second order (5e-5 for the same step).

**Tests.** The results agree with `separate_field.py` or `separate_cubic.py` for the ranks 1 to 3 with an error of second order in `dt`, including rank 3 with the field for four nucleons. Without removed products they agree with the state and the same Trotter circuit.

**Results for nucleons at one site.** Largest time in MeV^-1 with an error below 0.01 (0.05 in parentheses) for the field `separate`. The reference is the state with the same Trotter circuit, so that the error contains the removal of products and the cutoff. The times are interpolated between the steps. For `A > 4` the nucleons are at two neighboring sites.

| `a` (fm) | `L` | `A` | weight 3 | weight 5 | `delta` | ratio |
|---|---|---|---|---|---|---|
| 2 | 2 | 4 | 0.017 (0.023) | 0.025 (0.031) | `1e-5` | 1.5 (1.4) |
| 2 | 3 | 4 | 0.022 (0.030) | 0.034 (0.040) | `1e-4` | 1.6 (1.4) |
| 3 | 2 | 4 | 0.038 (0.052) | 0.056 (0.070) | `1e-5` | 1.5 (1.4) |
| 4 | 2 | 4 | 0.067 (0.091) | 0.097 (0.122) | `1e-5` | 1.5 (1.3) |
| 4 | 3 | 4 | 0.084 (0.115) | 0.123 (0.153) | `3e-5` | 1.5 (1.3) |
| 4 | 2 | 6 | 0.071 (0.096) | 0.100 (0.125) | `3e-5` | 1.4 (1.3) |
| 4 | 2 | 8 | 0.064 (0.085) | 0.096 (0.114) | `1e-4` | 1.5 (1.3) |

- The increase of the weight from 3 to 5 increases the time by a factor of 1.3 to 1.6. The factor does not depend systematically on `a`, `L`, or `A`.
- The time is proportional to `a^2`, as for weight 3.
- The values for `delta = 1e-4` and for the smaller cutoff differ by up to 6 percent (0.130 and 0.123 for `a = 4 fm` and `L = 3`).
- Without the field (`vacuum`) the times for weight 3 and 5 are 0.002 and 0.018 at `a = 4 fm`, `L = 2`, and `A = 4`. The field increases the time for weight 5 by a factor of 5.
- At `L = 3` and `a = 4 fm`, 8.2e4 products of weight 5 are stored at the end of the run for `delta = 1e-4` and 2.6e5 for `3e-5`. The number increases with the time.

**Separated nucleons.** Four nucleons at different sites with the distance `sqrt(2) a`, for `a = 4 fm` and `L = 2`. The run for weight 5 with `delta = 1e-4` uses `dt = 0.02`, which is sufficient since the Trotter error is small for this source.

| time (MeV^-1) | `\|C\|` | error, weight 5, `delta = 1e-4` |
|---|---|---|
| 0.2 to 0.32 | 0.17 to 0.035 | below 0.001 |
| 0.34 | 0.031 | 0.002 |
| 0.38 | 0.041 | 0.008 |
| 0.44 | 0.069 | 0.017 |

- The largest time with an error below `0.05 |C|` is 0.335 for weight 5 and 0.33 to 0.34 for weight 3. The two are equal within the resolution, since `|C|` has a minimum of 0.031 at 0.34 MeV^-1, where a small absolute error is a large relative error.
- At later times weight 5 is more accurate. At 0.44 MeV^-1 the error is 25 percent of `|C|`, and it is 75 percent for weight 3. The time with an absolute error below 0.01 increases from 0.364 to 0.39.
- The run with `delta = 3e-4` crosses `0.05 |C|` at 0.306 because of the cutoff, and an absolute error of 0.05 at 0.60, compared with 0.437 for weight 3.
- At `L = 3` the runs for weight 5 ended at the limit of the time at 0.24 (`delta = 1e-4`) and 0.34 MeV^-1 (`3e-4`), with errors of 0.5 and 4 percent of `|C|`. Weight 3 exceeds 5 percent at 0.38. Therefore, these runs do not determine the time for weight 5. They store 0.8e6 and 1.0e6 products at the end.

**Consequence.** For nucleons at one site the largest time with weight 5 is 0.12 MeV^-1 at `a = 4 fm`, and the estimator with `epsilon = 4 MeV` uses `T = 1 MeV^-1`. A larger weight alone does not give the correlator, as in the basis `|r l m>`.

## Accuracy of the RESOS estimator for correlators at short times (2026-12-26)

The separate operators give correlators with a small error up to about 0.1 MeV^-1 for nucleons at one site and 0.3 to 0.4 MeV^-1 for separated nucleons. This test determines what the RESOS estimator gives with exact correlators that are known only up to a time `T`, where `epsilon` is changed with `T`.
No operator is propagated. The code is `scripts/scan_time_window.py` with `data/explore_time_window_nn.csv` and `data/explore_time_window_nd.csv`. Stage 15 (item 5) contains the results for one value of `epsilon` in each system. Finite volume methods such as that of Luscher are not used (Anthony, 2026-12-26).

**Two nucleons on the cubic lattice** (64 fm, `epsilon T = 4`, fit with one power of the energy at 0 to 2 MeV). The first error is that of the correlator at infinite time, and the second is the change if the correlator is set to zero after `T`, both for `1/a_s` of 3S1 in fm^-1. The target is 0.185 fm^-1.

| `T` (MeV^-1) | `epsilon` (MeV) | infinite time, `a = 2 fm` | infinite time, `a = 4 fm` | cut at `T`, `a = 2 fm` | cut at `T`, `a = 4 fm` |
|---|---|---|---|---|---|
| 0.1 | 40 | -0.205 | -0.033 | -0.006 | -0.001 |
| 0.2 | 20 | -0.105 | -0.130 | -0.005 | -0.002 |
| 0.35 | 11 | -0.052 | -0.120 | -0.004 | -0.002 |
| 0.5 | 8 | -0.032 | -0.095 | -0.003 | -0.002 |
| 1 | 4 | -0.013 | -0.049 | 0.0004 | 0.001 |
| 2 | 2 | -0.006 | -0.024 | 0.0006 | 0.0005 |

- The error from the finite time is small, at most 4 percent of the target. Errors of 1 percent of `C(0)` change `1/a_s` by less than 0.002 fm^-1.
- The error at infinite time is large and is the same for all couplings. It is the difference between the loop on the lattice and the loop in the continuum at the energy `E + i epsilon`. The estimator with the loop of the lattice (`p_cot_delta_lattice` in `rlm3d/cubic.py`) removes it, and the error of the cut remains.
- This is not evidence that short times are sufficient in general. For the contact interaction, `1/T + I(z) = 1/C`, so that the scattering length is contained in the coupling and the corrected estimator gives it at every energy.

**Quartet channel of the neutron and the deuteron** (saved correlators of Stage 12, wall at 24 fm for `a = 2 fm` and at 18 fm for `a = 1.5 fm`). The connected correlator is set to zero after `T`, with errors of `1e-3` of the full correlator. The amplitude is the root mean square of the relative error at the fixed momenta, relative to infinite time at the same `epsilon`. The scattering length of the continuum is 5.09 fm.
The two values are those for `a = 2` and 1.5 fm.

| `epsilon` (MeV) | `T` (MeV^-1) | `epsilon T` | error of the amplitude (percent) | `a_nd` (fm) | `a_nd` at infinite time (fm) |
|---|---|---|---|---|---|
| 1 | 0.35 | 0.35 | 102, 109 | 0.7, 0.5 | 5.06, 5.05 |
| 1 | 2 | 2 | 29, 23 | 3.24, 3.74 | |
| 1 | 4 | 4 | 3.0, 3.2 | 4.69, 5.17 | |
| 1 | 6 | 6 | 0.7, 0.7 | 5.13, 5.25 | |
| 2 | 1 | 2 | 33, 35 | 2.00, 2.53 | 4.80, 4.92 |
| 2 | 2 | 4 | 4.9, 4.2 | 3.82, 4.15 | |
| 2 | 3 | 6 | 0.9, 0.7 | 4.85, 5.16 | |
| 4 | 0.35 | 1.4 | 61, 60 | 5.1, 6.5 (uncertain by 2) | 4.89, 4.97 |
| 4 | 1 | 4 | 7.1, 6.8 | 3.38, 3.50 | |
| 4 | 2 | 8 | 1.1, 0.8 | 5.55 (3.7 to 7.7), 5.24 (4.4 to 5.9) | |
| 8 | 0.35 | 2.8 | 25, 24 | 2.67, 2.70 | 3.54, 3.45 |
| 8 | 0.5 | 4 | 9.8, 8.9 | 2.62, 2.69 | |
| 8 | 1 | 8 | 3.1, 2.0 | 2.67, 2.74 | |

- The error of the amplitude at fixed momenta is determined mainly by `epsilon T`. It is 3 to 10 percent for `epsilon T = 4` and about 1 to 3 percent for 6 to 8. Therefore, a time of 0.35 to 0.5 MeV^-1 gives this amplitude within 10 to 25 percent at `epsilon = 8 MeV`.
- The scattering length requires `epsilon` of 1 to 2 MeV, since the interpolation to the complex momentum of the energy fails at larger values, as was found before. With `epsilon T` of about 6 the smallest time is 3 MeV^-1 (`epsilon = 2 MeV`, within 0.25 fm of the continuum).
- For 0.35 and 0.5 MeV^-1 no value of `epsilon` gives the scattering length. Values near 5 fm at `epsilon = 4 MeV` are accidental, since the error of the amplitude is 40 to 60 percent.
- With the extension with the largest entropy and the exact disconnected correlator, `T = 2 MeV^-1` and `epsilon = 2 MeV` give 4.93 and 4.99 fm. At 1 MeV^-1 the values are 5.44 and 4.72 fm. The extension is an assumption about the later correlator. At one point (`a = 1.5 fm`, `epsilon = 1 MeV`, `T = 4`) it grew without a bound and gave no value.
- With errors of `1e-2` the interval of the scattering length at `epsilon = 2 MeV` and `T = 3 MeV^-1` is 4.4 to 5.7 fm.

**Required time.** The propagation has to reach about 3 MeV^-1 with errors of about `1e-3` of `C(0)` for the scattering length in the quartet channel, or about 2 MeV^-1 with an extension. The separate operators at weight 5 reach 0.12 MeV^-1 for nucleons at one site and 0.3 to 0.4 for separated nucleons, which is shorter by a factor of 5 to 25.
The second quantity that limits the method is the interpolation. If the amplitude at the momentum of the energy could be obtained at `epsilon = 8 MeV`, a time of 0.5 to 1 MeV^-1 would be sufficient.

**Limits.** The added errors are independent in time, and the errors of a truncated propagation are not. The neutron-deuteron correlators are those of the basis `|r l m>`, since the estimator for this system has not been written for the cubic lattice.

## Pair operators with a mean field on the cubic lattice (exploratory, 2026-12-26)

Anthony decided that the work in the basis `|r l m>` is done and asked for the test of the pair operators with a mean field (section "Pair operators with a mean field from the other pair") on the cubic lattice. The code is `rlm3d/pair_cubic.py`, with `tests/test_pair_cubic.py`, `scripts/measure_pair_cubic.py`, and `data/explore_pair_cubic.csv`.

**Formulation.** The system is two deuterons with `S = 2`, for which only protons and neutrons with spin up are required. The deuterons are the bound states of a proton and a neutron on the lattice for all total momenta, so that the evolution of one deuteron is known exactly. The operator is `sum_R F(R) D(0) D(R)`, and the sink has total momentum zero.
`D(R)(t)` contains the terms `c c` and `c^dag c c c` (rank 3, weight 4). The terms of rank 4 are deleted (`none`), or replaced by their contractions with the density of the other deuteron in the second operator (`second`) or in both operators (`both`). The contact interaction changes only elements with equal sites. The number of elements is `L^12`, which limits this form to `L = 4`.

**Tests.** The equations of motion agree with `PairRankThree` of `rlm3d/pair_field.py` to a relative accuracy of `1e-12`, and with the general form of `rlm3d/separate_field.py` for rank 2. The exact reference agrees with the state of four nucleons for `L = 2`. The error of all forms starts at the order `t^2`, and its coefficient is smaller by a factor of about 20 with the field at `L = 2`.

**Measures.** The connected correlator is the exact one minus that of two deuterons without an interaction and without an exchange of nucleons. `t10` is the largest time with an error below 10 percent of it. The transform error is the largest relative error of `int_0^T dt exp(i (E + 2 E_d + i epsilon) t) C(t)` for the connected correlator at `E` = 0, 2, 5, and 10 MeV, and it is the
measure that is relevant for RESOS. The integrated error is `int dt exp(-epsilon t) |error|` divided by the same integral of the connected correlator, as in the section on `|r l m>`. It contains no phases and is not a bound on the transform error. The connected correlator also contains the exchange at `t = 0`, which is exact in all forms, and this decreases both measures.

The source is a Gaussian function of the distance with the given center, or two deuterons with zero momentum. The runs end at `T = 1 MeV^-1`, except for `a = 2 fm` (0.4) and for `a = 3 fm` with `L = 4` (0.5), so that the transforms of these two cases cannot be compared with the others.

| `a` (fm) | `L` | source | form | `t10` (MeV^-1) | transform error, `epsilon = 4` (percent) | 10 MeV | integrated error, 4 MeV | 10 MeV |
|---|---|---|---|---|---|---|---|---|
| 4 | 3 | 6 fm | `none` | 0.19 | 47 | 6.8 | 27 | 6.4 |
| | | | `second` | 0.27 | 29 | 4.2 | 9.0 | 2.7 |
| | | | `both` | 0.28 | 35 | 2.9 | 15 | 3.4 |
| 4 | 3 | zero momentum | `none` | 0.18 | 28 | 6.5 | 22 | 6.3 |
| | | | `second` | 0.27 | 18 | 3.3 | 9.1 | 2.6 |
| | | | `both` | 0.33 | 12 | 2.0 | 8.3 | 2.7 |
| 4 | 4 | 8 fm | `none` | 0.24 | 20 | 3.9 | 17 | 3.8 |
| | | | `second` | 0.34 | 18 | 3.0 | 8.0 | 2.0 |
| | | | `both` | 0.35 | 23 | 3.1 | 12 | 2.2 |
| 4 | 4 | zero momentum | `none` | 0.22 | 18 | 4.5 | 16 | 4.4 |
| | | | `second` | 0.32 | 16 | 2.3 | 7.3 | 1.9 |
| | | | `both` | 0.38 | 11 | 1.8 | 8.6 | 2.1 |
| 3 | 3 | 4.5 fm | `none` | 0.12 | 63 | 15 | 31 | 12 |
| | | | `second` | 0.17 | 30 | 8.4 | 11 | 5.3 |
| | | | `both` | 0.17 | 52 | 8.8 | 16 | 6.9 |
| 3 | 4 | 6 fm | `none` | 0.18 | 41 | 6.7 | 15 | 6.2 |
| | | | `second` | 0.21 | 38 | 6.5 | 8.8 | 3.9 |
| 2 | 3 | 3 fm | `none` | 0.063 | 45 | 30 | 26 | 19 |
| | | | `second` | 0.083 | 13 | 13 | 12 | 9.4 |
| | | | `both` | 0.085 | 20 | 16 | 13 | 10 |

- The field in the second operator increases `t10` by a factor of 1.2 to 1.5 and decreases the integrated error at 4 MeV by a factor of 1.7 to 3 in all cases.
- With the field in the second operator, the transform error at `epsilon = 4 MeV` decreases only from 20 to 18 percent and from 18 to 16 percent at `L = 4` and `a = 4 fm`, and from 41 to 38 percent at `a = 3 fm`. The field removes the error at early times, and the error at later times determines the transform.
- `t10` increases with the size of the box, from 0.27 to between 0.32 and 0.34 MeV^-1 at `a = 4 fm` and from 0.17 to 0.21 at `a = 3 fm` with the field. The distance of the source increases with the box. It decreases with the spacing, as for the single operators.
- The integrated error at 4 MeV is 7 to 12 percent with the field, compared with 23 to 24 percent in the basis `|r l m>` for `l_max = 1`. The walls, the distances, the couplings, and the size of the exchange at `t = 0` are different, so that this comparison is qualitative.
- For the source with zero momentum the field in both operators gives the smallest transform error at 4 MeV and the largest `t10` for both sizes (12 and 11 percent, 0.33 and 0.38 MeV^-1). For the sources with a distance between the deuterons it is less accurate than the field in the second operator (23 to 52 percent compared with 18 to 30 percent at 3 and 4 fm).
  The two deuterons are equivalent in the source with zero momentum. Whether this is the reason has not been tested.

**Consequence.** The mean field in pair operators is more accurate on the lattice than in the basis `|r l m>` in the integrated measure. At `L = 4` the smallest transform error at `epsilon = 4 MeV` is 11 percent (zero momentum, field in both operators), compared with 18 percent without a field. At 10 MeV the errors with a field are 2 to 7 percent. The scattering length requires `epsilon` of 1 to 2 MeV (section "Accuracy of the RESOS estimator for correlators at short times"), which has not been tested here.

**Limits.** The boxes are 6 to 16 fm, and the deuterons overlap at the smaller sizes. The amplitudes were not computed, since an estimator for two deuterons on the lattice has not been written. The dependence on `L` was tested only between 3 and 4. The sources with zero momentum were evaluated with the field of a deuteron at a fixed position, which is one choice for this source.

## Pair operators on the cubic lattice at small `epsilon`, and with definite momenta (exploratory, 2026-12-26)

Anthony asked for two continuations of the previous section, which are longer times for `epsilon` of 1 to 2 MeV and operators with definite momenta. The runs use two deuterons with zero momentum. The results are in `data/explore_pair_cubic_eps.csv`, and the correlators are saved in `data/explore_pair_cubic_corr_*.npz`.

**Small `epsilon`.** The transform error is the largest one at `E` = 0, 2, 5, and 10 MeV, as before. The error at the threshold is that at `E = 0`. All values are in percent. For `a = 4 fm` the runs end at 3 MeV^-1 (`L = 3`) and 2 MeV^-1 (`L = 4`), and for `a = 3 fm` at 2 MeV^-1. For `epsilon = 1 MeV` and `T = 2 MeV^-1` the factor `exp(-epsilon T)` is 0.14,
so that these transforms are not complete.

| `a` (fm), `L` | form | transform, `epsilon = 1` | 2 | 4 | 10 MeV | threshold, 1 | 2 | 4 | 10 MeV |
|---|---|---|---|---|---|---|---|---|---|
| 4, 3 | `none` | 103 | 63 | 28 | 6.5 | 38 | 38 | 24 | 6.4 |
| | `second` | 109 | 49 | 19 | 3.2 | 13 | 11 | 7.7 | 2.2 |
| | `both` | 118 | 38 | 11 | 2.1 | 1.7 | 5.3 | 6.6 | 2.1 |
| 4, 4 | `none` | 97 | 54 | 20 | 4.5 | 53 | 38 | 19 | 4.5 |
| | `second` | 66 | 47 | 16 | 2.3 | 2.0 | 3.5 | 5.5 | 1.4 |
| | `both` | 47 | 29 | 9.8 | 1.8 | 13 | 13 | 7.9 | 1.3 |
| 3, 3 | `none` | 337 | 139 | 47 | 12 | 33 | 30 | 25 | 11 |
| | `second` | 238 | 76 | 24 | 7.3 | 9.1 | 10 | 11 | 5.2 |
| | `both` | 354 | 109 | 30 | 3.8 | 11 | 4.9 | 4.8 | 3.5 |

- The error of the correlator does not saturate. With the field it is 10 to 35 percent of the connected correlator between 0.4 and 1.5 MeV^-1 at `L = 4`, and it increases to 40 percent at 2 MeV^-1. At `L = 3` it is larger than the connected correlator at 3 MeV^-1.
- The transform error for `epsilon` of 1 and 2 MeV is 29 to more than 100 percent. The largest values are at energies at which the transform of the connected correlator is small.
- At the threshold the field reduces the error by a factor of 3 to 26 for `epsilon` of 1 to 4 MeV. It is 2 to 13 percent, compared with 19 to 53 percent without the field. Neither of the two forms with the field is the more accurate one in all cases, and the error does not decrease systematically with `epsilon`. The difference between the two forms of up to 11 percent
  indicates that the smallest values contain a cancellation of errors at different times.
- Half the time step changes the transform errors at `L = 3` and `a = 4 fm` by at most 3 percent of the connected part.

**Definite momenta** (`momentum_correlator` in `rlm3d/pair_cubic.py`). The product `D_P D_(-P)` is evolved in place of the sum over the positions, which could reduce the storage by a factor `L^3`. The density of each deuteron is then uniform. This was tested with the existing code before a reduced storage was written, for `P = 0`, `a = 4 fm`, and `T = 1 MeV^-1`.

| `L` | form | transform error, `epsilon = 4` | error at 1 MeV^-1 relative to the connected correlator | the same for operators at fixed positions |
|---|---|---|---|---|
| 3 | `second` | 21 | 37 | 18, 20 |
| 3 | `both` | 27 | 49 | 12, 19 |
| 4 | `second` | 15 | 45 | 16, 11 |
| 4 | `both` | 17 | 56 | 11, 27 |

- With definite momenta the field in both operators is less accurate than in the operators at fixed positions, and close to the result without a field at `L = 3` (28 percent). The field in the second operator gives a similar transform error at `L = 4`, and the error at late times is larger by a factor of 2 to 4.
- The field depends on the form in which the operator is written, although the operator is the same. The localized density contains the position of the other deuteron, and the uniform density does not. A form with reduced storage was therefore not written.

**Consequence.** The pair operators with a field do not give the energy dependence at `epsilon` of 1 to 2 MeV. At the threshold their error is 2 to 13 percent at these values. This is the error of the amplitude for two deuterons with zero momentum, since the deuterons are exact and the factors of the LSZ reduction contain no error. **Proposal, not decided.** An estimator for two deuterons on the lattice
is written and applied to the exact correlators, in order to determine whether the amplitude at the threshold and `epsilon` of 1 to 2 MeV gives the scattering length for the accessible sizes, and what an error of 10 percent of the amplitude implies.

## RESOS estimator for two deuterons on the cubic lattice with exact correlators (2026-12-26)

Anthony agreed to the test of an estimator for two deuterons on the lattice with exact correlators, in order to determine whether the amplitude at the threshold for `epsilon` of 1 to 2 MeV gives the scattering length for `S = 2`. The code is `rlm3d/dd_cubic.py`, with `tests/test_dd_cubic.py`, `scripts/measure_dd_cubic.py`, `data/explore_dd_cubic.csv`, and the Lanczos coefficients in `data/explore_dd_cubic_*.npz`.

**Estimator.** The source contains two deuterons with zero momentum, which are exact bound states on the lattice. The LSZ reduction gives `T(z)` for `z = E + i epsilon` relative to the threshold, and `1/a_dd(z) = 4 pi/(M T(z)) - i sqrt(M z)`. The norm of the source is smaller than 2 because of the exchange of nucleons. This gives a term of the amplitude that is linear in `z` and
larger than the rest above about 1 MeV. It is subtracted, which gives the form `C + C^2 G` with the interaction in the source. The form for an infinite volume is used without a correction for the box. The Lanczos coefficients give the correlator at all times. For `a = 4 fm` boxes of up to 24 fm (`L = 6`, `10^7` amplitudes) were computed in 2 minutes.

**Tests.** The normalization agrees with the exact amplitude of two particles with a contact interaction. The correlators agree with those of `rlm3d/pair_cubic.py`, and the two forms of the amplitude agree with each other.

**Kinetic mass.** The mass of the deuteron on the lattice is 1.89, 1.64, 1.53, and 1.41 times `2 m` for `a` = 4, 3, 2.5, and 2 fm. It is used in the estimator. The binding energy for `a_s = 5.42 fm` is 1.29 to 1.31 MeV on the infinite lattice. A second coupling is fitted to 2.2246 MeV.

**Results with exact correlators at all times.** Scattering length in fm from fits to `1/a_dd(z)` at `z = i epsilon` with `1/a + c z` (first value) and with an additional term `(-M z)^(3/2)` (second value).

| `a` (fm) | `L` | coupling | `epsilon` = 0.25, 0.5 | 0.5, 1 | 1, 2 | 1, 2, 4 | 2, 4 |
|---|---|---|---|---|---|---|---|
| 4 | 4 | `a_s` | 5.0, 5.2 | 4.0, 5.0 | 3.1, 4.3 | 2.6, 3.8 | 2.3, 3.5 |
| 4 | 5 | `a_s` | 5.0, 6.0 | 4.0, 5.3 | 3.1, 4.4 | 2.6, 3.9 | 2.3, 3.5 |
| 4 | 6 | `a_s` | 4.7, 5.9 | 3.8, 5.1 | 3.0, 4.3 | 2.6, 3.8 | 2.3, 3.4 |
| 3 | 5 | `a_s` | 5.1, 4.6 | 4.1, 4.8 | 3.2, 4.3 | 2.7, 3.9 | 2.4, 3.5 |
| 4 | 5 | binding | 4.0, 4.8 | 3.3, 4.3 | 2.6, 3.6 | 2.3, 3.3 | 2.0, 3.0 |

- The dependence on the box is small for `epsilon >= 1 MeV` (about 3 percent between 16 and 24 fm). The dependence on the fit and on `epsilon` is large. The values increase as `epsilon` decreases and do not reach a constant. The range for `epsilon` of 1 to 4 MeV is 2.3 to 4.4 fm.
- The imaginary part of `1/a_dd(z)` would vanish for an amplitude at the threshold. It is -0.19 fm^-1 for a real part of 0.29 fm^-1 at `epsilon = 1 MeV`, and -0.29 for 0.37 fm^-1 at 2 MeV (`a = 4 fm`, `L = 6`), so that these values of `epsilon` are not close to the threshold.
- The probable reason is the size of the deuteron. Its breakup is at 1.3 MeV (2.2 MeV for the second coupling), and the corresponding length is 4 to 6 fm. An expansion in `z` requires `epsilon` well below the breakup energy. The boxes would then have to be larger than those that are accessible, since the values for `epsilon = 0.25 MeV` still depend on `L`.

**Control.** The amplitude was multiplied by a factor, and it was removed (`1/T = 0`), so that the result contains only the kinematic term and the fit. The values are those for `a = 4 fm` and `L = 6`.

| fit, `epsilon` (MeV) | exact | amplitude times 0.5 | times 2 | `1/T = 0` |
|---|---|---|---|---|
| linear, 1 and 2 | 3.0 | 2.5 | 3.4 | 3.9 |
| linear, 1, 2, and 4 | 2.6 | 2.2 | 2.9 | 3.2 |
| with `(-M z)^(3/2)`, 1, 2, and 4 | 3.8 | 2.9 | 4.5 | 5.4 |
| with `(-M z)^(3/2)`, 2 and 4 | 3.4 | 2.7 | 4.0 | 4.7 |

- The interaction contributes 0.07 fm^-1 to `1/a_dd(z)`, and the kinematic term contributes 0.2 to 0.4 fm^-1. A change of the amplitude by a factor of 2 changes the scattering length by 10 to 30 percent.
- Therefore, an error of 10 percent of the amplitude changes the scattering length by at most about 4 percent, and the correlators of the pair operators with a field in both operators reproduce the exact fits for the same `epsilon` within 10 percent, except for one fit with a deviation of 18 percent (`epsilon` of 1 and 2 MeV at `L = 4`, where the runs end at 2 MeV^-1). This is not evidence for the accuracy of a scattering length, since these fits are not sensitive to the amplitude.
- Values near 3.25 fm, which is 0.6 times 5.42 fm as expected for two deuterons without a range, occur in some of the fits. This agreement depends on the fit.

**Consequence.** Exact correlators of two deuterons at the threshold with `epsilon >= 1 MeV` do not determine the scattering length in boxes of up to 24 fm. The pair operators cannot do so either, independent of their accuracy. The amplitude `T(z)` at a fixed `epsilon` of 2 MeV or more is determined, and its dependence on the box is small. An observable that is defined at a finite `epsilon` is therefore
a more suitable target. **Proposal, not decided.** Such an observable is a response function that is averaged over an energy of several MeV, which was proposed before for the basis `|r l m>`.

## Density response of a model of helium-4 from the evolution of the probe (2026-12-26)

Anthony chose a response function as the next observable, since it is defined at a finite `epsilon`. The code is `rlm3d/alpha_cubic.py` (nucleus and exact response) and `rlm3d/probe_cubic.py` (evolution of the probe), with `tests/test_probe_cubic.py`, `scripts/measure_response.py`, `scripts/plot_response.py`, `data/explore_response.csv`, `data/explore_response_*.npz`, and
`figures/response_alpha_a2_L4_eps10.pdf`.

**Nucleus.** The interaction does not depend on spin and isospin. With an attractive contact interaction for pairs alone and `a = 2 fm`, the four nucleons are at one site (radius of 0.4 fm). The interaction is therefore distributed over neighboring sites, with 19.7 MeV for two nucleons at one site and -26.4 MeV for neighboring sites. These values are fitted to an energy of -28.3 MeV at `L = 4` and to a
binding energy of 0.4 MeV for a pair. The radius is 1.88 fm. This is a model at a fixed spacing and not a prediction. The potential has not been derived from the couplings of the effective theory.

**Observable.** `C(t) = <Psi| Theta(t) Theta^dag |Psi>` for the density operator `Theta` of all nucleons with the momentum `q`, and `S(q, w)` is its Fourier transform with `epsilon`, i.e. the strength at the excitation energy `w` averaged with a Lorentz function.

**Method.** The operator `Theta(t)` is evolved and not the operators `c(t)`. The terms above the rank 1 (`c^dag c`) or 2 (`c^dag c^dag c c`) are deleted or replaced by their contractions with the density of the nucleus. This is the rule of the mean field of the previous sections. The number of coefficients is `N^2` or `N^4` for `N = L^3` sites and does not depend on the number of
nucleons. Since `Theta(t)` acts on the nucleus at the time zero, the density does not depend on the time. The nucleus has the total momentum zero, and its density is uniform. The state is therefore divided into parts at the sites, with a Gaussian function of the width 2 fm, and the density of one part is used.
The last step, the expectation value, uses the densities of one and two nucleons between the ground state and `Theta^dag |Psi>`, which are computed here from the exact state of four nucleons.

**Tests.** The equations agree with the general form of `rlm3d/separate_field.py` to `1e-12` for both ranks with and without the field. The exact response satisfies the sum rule and the energy-weighted sum rule.

**Results** for `a = 2 fm`, `L = 4`, and `dt = 0.01 MeV^-1`. The error is the largest one of `S(q, w)` for `w` of 0 to 80 MeV, divided by the largest value of the exact response, in percent. The exact response contains all times, and `cut` is the exact correlator up to `T`. Each entry contains the errors for `T` = 0.3 and 0.4 MeV^-1.

| `q` (fm^-1) | form | `epsilon = 5 MeV` | 10 MeV | 20 MeV |
|---|---|---|---|---|
| 0.79 | `cut` | 22, 13 | 4.9, 1.7 | 0.6, 0.4 |
| | rank 1, free | 66, 71 | 42, 44 | 18, 18 |
| | rank 1, field | 25, 24 | 6.0, 6.2 | 2.7, 2.8 |
| | rank 2, no field | 19, 23 | 6.6, 8.2 | 2.7, 2.6 |
| | rank 2, field | 23, 22 | 4.2, 4.0 | 2.2, 2.3 |
| 1.11 | `cut` | 22, 13 | 4.8, 1.5 | 0.6, 0.4 |
| | rank 1, free | 78, 82 | 50, 51 | 20, 20 |
| | rank 1, field | 52, 50 | 29, 28 | 9.2, 9.2 |
| | rank 2, no field | 43, 63 | 23, 30 | 5.4, 5.7 |
| | rank 2, field | 32, 25 | 13, 9.8 | 2.4, 2.5 |
| 1.36 | `cut` | 21, 12 | 4.4, 1.4 | 0.7, 0.5 |
| | rank 1, free | 63, 70 | 50, 55 | 25, 26 |
| | rank 1, field | 66, 72 | 41, 43 | 16, 16 |
| | rank 2, no field | 66, 112 | 38, 50 | 12, 12 |
| | rank 2, field | 26, 22 | 10, 11 | 3.7, 3.7 |

- The rank 2 with the field has an error of 4 to 13 percent at `epsilon = 10 MeV` and of 2 to 4 percent at 20 MeV for all three momenta. At the two larger momenta it is smaller by a factor of 2 to 5 at 10 MeV than for the rank 2 without the field, the mean field alone, and the free evolution. Both parts are required.
- At the smallest momentum the mean field alone gives 6 percent at 10 MeV with `N^2 = 4096` coefficients. The response at this momentum is mostly the elastic peak of the recoil, which contains more information on the nucleus as a whole than on its excitations. At the larger momenta the mean field alone is not sufficient.
- For `epsilon = 5 MeV` the error is 22 to 32 percent, of which 12 to 22 percent are the result of the finite time.
- With the rank 2 and the field the error increases after about 0.4 MeV^-1. At `T = 0.6 MeV^-1` it is 4 to 19 percent for `epsilon = 10 MeV` and 31 to 88 percent for 5 MeV. The truncated evolution is not unitary, and the time at which the correlator is cut has to be chosen. The values at 0.3 and 0.4 MeV^-1 differ by at most 3 percent at 10 MeV. A criterion for this time without
  the exact result has not been tested.
- The density has to be localized. For the mean field alone at `q = 1.11 fm^-1`, `epsilon = 10 MeV`, and `T = 0.3 MeV^-1` the error is 26 to 32 percent for widths of 1 to 3 fm, and 41 percent for a uniform density, compared with 50 percent without the field. The width of 2 fm was chosen before the comparison.
- Half the time step changes the error of the mean field by at most 0.2 percent. The rank 2 requires about 14 minutes with 4 processors, and the rank 1 less than one second.

**Consequence.** The response averaged over 10 MeV or more agrees with the exact result within 4 to 13 percent for a nucleus with a realistic size. In contrast to a scattering length, it does not require an extrapolation in `epsilon`. The cost of the evolution does not depend on the number of nucleons. For a larger nucleus only the densities of one and two nucleons in the final step
depend on the state, and they have to be obtained without the exact state, for example from a determinant.

**Limits.** One spacing and one box were used, and the box of 8 fm is about four times the radius. The interaction does not contain the difference between 3S1 and 1S0. Only the density response was computed, and `epsilon` of 10 MeV does not resolve the structure of the spectrum. The number of nucleons was not changed, so that the independence of the accuracy from it is not known.

## Approximate state of the nucleus and last time of the probe (2026-12-27)

Anthony asked for a test on helium-4 of two requirements of larger nuclei. The expectation value in the final step has to be computed without the exact state, and the last time `T` of the correlator has to be chosen without the exact response. The code is in `rlm3d/probe_cubic.py` (`determinant`, `projected_determinant`, `hartree_fock`, `error_estimate`, and `stopping_time`)
and `rlm3d/alpha_cubic.py` (`jastrow_state`), with tests in `tests/test_probe_cubic.py`. The runs are made with `python scripts/measure_response.py approximate`, and the results are in `data/explore_response_approximate.csv`.

**Determinant.** The expectation values in a determinant follow from its density for any number of nucleons with filled shells, also with a projection onto total momentum zero. The formulas agree with matrices in the Fock space for one and two orbitals. For this interaction the Hartree-Fock state of helium-4 is not bound. The density is uniform with an energy of -13.0 MeV in the box of 8 fm, and localized
starting densities of different widths did not give a localized state with a lower energy. The binding is caused mostly by the correlations of the pairs, so that a determinant is not used for this nucleus.

**Product of pair functions.** The state `prod_{i < j} F(|x_i - x_j|)` has one value of `F` for each distance on the lattice, i.e. nine parameters without the norm for `L = 4`. The minimum of the energy is -28.15 MeV in comparison with -28.30 MeV for the exact state, and the overlap is 0.9989. This state is used for the density of the field and for the expectation value.

**Estimate of the error.** The interaction commutes with the density. Therefore, `J = [H, Theta^dag]` is a one-body operator, and `dC/dt = -i <Theta(t) J>` for an eigenstate and the exact evolution. The truncated evolution violates this identity. The difference between `C(0) - i int_0^t <Theta(s) J> ds` and `C(t)` is used as the estimate of the error of `C(t)`. It requires one further expectation value and no further
evolution.

**Rule for the last time.** `T` minimizes the sum of the largest transform of this estimate up to `T` and of `exp(-epsilon T) C(0)/(pi epsilon)`, which is a bound of the omitted part. The rule was fixed before the results were compared with the exact response, and it was not changed.

**Results** for `a = 2 fm`, `L = 4`, and the product state. The errors are relative to the largest value of the exact response in percent. The best error is the smallest one for all times up to 0.6 MeV^-1, which requires the exact response.

| `q` (fm^-1) | form | `epsilon` (MeV) | `T` (MeV^-1) | estimate | error | best error |
|---|---|---|---|---|---|---|
| 0.79 | rank 1, field | 5 | 0.50 | 23 | 26 | 23 |
|  |  | 10 | 0.60 | 6.3 | 6.7 | 5.8 |
|  |  | 20 | 0.60 | 3.4 | 2.5 | 1.2 |
|  | rank 2, no field | 5 | 0.35 | 26 | 19 | 18 |
|  |  | 10 | 0.36 | 7.6 | 7.5 | 6.8 |
|  |  | 20 | 0.42 | 1.8 | 2.5 | 2.2 |
|  | rank 2, field | 5 | 0.36 | 24 | 22 | 22 |
|  |  | 10 | 0.43 | 5.2 | 4.4 | 3.9 |
|  |  | 20 | 0.48 | 1.7 | 1.9 | 1.7 |
| 1.11 | rank 1, field | 5 | 0.60 | 30 | 48 | 48 |
|  |  | 10 | 0.60 | 11 | 28 | 28 |
|  |  | 20 | 0.60 | 2.8 | 9.2 | 9.0 |
|  | rank 2, no field | 5 | 0.49 | 51 | 80 | 34 |
|  |  | 10 | 0.48 | 23 | 33 | 15 |
|  |  | 20 | 0.23 | 4.3 | 5.5 | 4.6 |
|  | rank 2, field | 5 | 0.33 | 40 | 24 | 17 |
|  |  | 10 | 0.35 | 14 | 8.4 | 8.4 |
|  |  | 20 | 0.51 | 2.6 | 2.3 | 2.3 |
| 1.36 | rank 1, field | 5 | 0.60 | 34 | 67 | 59 |
|  |  | 10 | 0.60 | 13 | 42 | 34 |
|  |  | 20 | 0.60 | 4.7 | 16 | 12 |
|  | rank 2, no field | 5 | 0.60 | 68 | 141 | 34 |
|  |  | 10 | 0.60 | 38 | 54 | 16 |
|  |  | 20 | 0.60 | 14 | 11 | 6.2 |
|  | rank 2, field | 5 | 0.30 | 65 | 25 | 15 |
|  |  | 10 | 0.32 | 24 | 9.3 | 8.3 |
|  |  | 20 | 0.47 | 6.1 | 3.3 | 3.2 |

- The rank 2 with the field, the product state, and the rule for the last time has an error of 4 to 9 percent at `epsilon = 10 MeV` and of 2 to 3 percent at 20 MeV for all momenta. This calculation contains no information from the exact state or the exact response.
- The product state and the exact state give the same errors within 0.4 percent for the rank 1. For the rank 2 with the field the difference is at most 0.4 percent at 10 and 20 MeV and 2.4 percent at 5 MeV, where the times of the rule are different.
- For the rank 2 with the field, the errors at the times of the rule are larger than the best errors by a factor of at most 1.2 at 10 and 20 MeV and of at most 1.6 at 5 MeV.
- Without the field the rule is not reliable for the rank 2. At the two larger momenta the estimate is too small at late times, `T` is too large, and the error is up to 4 times larger than the best one.
- The estimate for the rank 2 with the field is between 0.9 and 2.6 times the error. For the mean field alone it is too small by a factor of up to 3.3 at the two larger momenta. Therefore, it is not a bound, and a small estimate for the rank 1 is not evidence for a small error.

**Consequence.** Both requirements are met for helium-4 at `epsilon >= 10 MeV`. For a larger nucleus the product of pair functions has to be multiplied by a determinant, and its densities of one and two nucleons have to be obtained by a sum over sampled positions. This introduces statistical errors, which have not been studied.

**Limits.** The nucleus has a simple structure without nodes of the wavefunction, for which a product state is very accurate. The product state of a larger nucleus is expected to be less accurate. The estimate was tested for three momenta of one nucleus.

## Binding of larger nuclei and sampled densities for helium-4 (2026-12-27)

Anthony asked for two checks before a larger nucleus is studied. The first is whether the interaction of the model of helium-4 describes larger nuclei, and the second is the statistical error of densities that are obtained from sampled positions. The scripts are `scripts/check_binding.py` (`data/explore_binding.csv`) and
`python scripts/measure_response.py sampled` (`rlm3d/sampled_cubic.py`, `data/explore_response_sampled.csv`, and `data/explore_response_sampled_*.npz`), with tests in `tests/test_sampled_cubic.py`.

**Binding.** The energy of a determinant is an upper bound of the energy of the nucleus. With the interaction that is fitted to helium-4 at `a = 2 fm`, the bound is -67.3 MeV for 8 nucleons (-56.5 MeV in nature) and -746.1 MeV for 16 nucleons (-127.6 MeV in nature), with 3.9 of the 4 possible nucleons at one site. A larger repulsion at one site with the attraction of neighbors
fitted to the pair decreases the binding of 16 nucleons to at least 351 to 423 MeV, which is still a factor of 3 too large. Therefore, an interaction of two nucleons of this form does not describe helium-4 and oxygen-16 at the same time, and a three-body repulsion is required. As test models, two weaker interactions are fitted to the Hartree-Fock energy -127.6 MeV of 16
nucleons at `L = 6`.

| `g_0` (MeV) | `g_1` (MeV) | radius (fm) | nucleons at the densest site | exact energy of helium-4 (MeV) |
|---|---|---|---|---|
| 0 | -9.978 | 2.12 | 3.66 | -7.2 |
| 20 | -15.654 | 2.37 | 2.67 | -10.3 |

**Sampled densities.** The positions of the nucleons are sampled from the square of the product state with the Metropolis algorithm, and the density of the field and the expectation values are averages over the samples. The evolution is the rank 2 with the field. The noise is the largest difference of the response from that of the exact sum for the same state. Both are in percent of
the largest value of the exact response for `epsilon = 10 MeV`.

| `q` (fm^-1) | samples | error | noise |
|---|---|---|---|
| 1.11 | 1000 | 8.1 to 11.4 | 2.0 to 2.6 |
|  | 10,000 | 8.0 to 8.5 | 0.5 to 0.9 |
|  | 100,000 | 8.4 | 0.1 |
|  | exact sum | 8.5 | 0 |
| 1.36 | 1000 | 8.8 to 9.8 | 2.3 to 2.9 |
|  | 10,000 | 9.1 to 9.2 | 0.7 to 1.7 |
|  | 100,000 | 9.3 | 0.2 |
|  | exact sum | 9.3 | 0 |

- With 10,000 samples the noise is smaller than the error of the truncation by a factor of 5 or more. The noise decreases approximately with the inverse square root of the number of samples.
- For 10,000 samples the times of the rule for the last time change by at most 0.01 MeV^-1 at `epsilon = 10 MeV`.

**Decision** (Anthony, 2026-12-27). The method is first tested for more nucleons with the weaker interactions of the table. The three-body repulsion that was planned after this test is not pursued as the next step (Anthony, 2026-12-27).

## Error of the evolution of the probe for 4 to 16 nucleons in small boxes (2026-12-27)

The test on helium-4 does not show whether the error increases with the number `A` of nucleons. Therefore, the evolution of the probe is compared with the exact response for `A = 4`, 8, 12, and 16 in open boxes with 8 or 12 sites and `a = 2 fm` (`rlm3d/exact_box.py`, `tests/test_exact_box.py`, `python scripts/measure_nucleon_number.py`, `data/explore_nucleon_number.csv`). The elastic part is subtracted, and `q = 1.12 fm^-1`.
The interactions are the two weaker ones of the previous section. The exact state agrees with matrices in the Fock space for 4 and 8 nucleons, and the error of the evolution increases as `t^2` for rank 1 and `t^3` for rank 2 without a field.

**Error with the exact state** for `g = (20, -15.654) MeV`, in percent of the largest value of the response, at the time of the rule for the last time (`T` is that of the rank 2 with the field at 10 MeV). The number in parentheses is the smallest error for all times.

| `A` | sites | nucleons per site | rank 1, field, 10 MeV | rank 2, no field, 10 MeV | rank 2, field, 10 MeV | `T` (MeV^-1) | rank 2, field, 20 MeV |
|---|---|---|---|---|---|---|---|
| 4 | 12 | 0.33 | 17 (15) | 14 (13) | 14 (12) | 1.0 | 3.8 (3.2) |
| 4 | 8 | 0.5 | 24 (22) | 20 (15) | 15 (14) | 0.47 | 4.4 (4.1) |
| 8 | 12 | 0.67 | 20 (17) | 33 (28) | 31 (19) | 0.99 | 15 (8.2) |
| 8 | 8 | 1.0 | 21 (19) | 40 (39) | 21 (21) | 0.78 | 14 (11) |
| 12 | 8 | 1.5 | 21 (18) | 51 (47) | 17 (14) | 0.54 | 14 (11) |
| 16 | 8 | 2.0 | 24 (23) | 59 (56) | 31 (23) | 0.17 | 18 (12) |

- For the rank 2 with the field the error at `epsilon = 10 MeV` is 14 to 15 percent for 4 nucleons and 17 to 31 percent for 8 to 16 nucleons. At 20 MeV it is 4 percent and 14 to 18 percent. For 8 to 16 nucleons there is no clear dependence on `A` or on the density.
- The error without the field increases with `A` up to 59 percent. The field is therefore more important for more nucleons.
- For 8 to 16 nucleons and 10 MeV the rank 2 with the field is not more accurate than the mean field alone, except for `A = 12`. The largest time with an error of `C(t)` below 5 percent is 0.04 MeV^-1 for `A = 4` and 0.015 to 0.025 MeV^-1 for more nucleons.
- For `g = (0, -9.978) MeV` the errors of the rank 2 with the field are 2 to 10 percent at 10 MeV and 1 to 2 percent at 20 MeV. However, the nucleons form clusters with nearly 4 nucleons at one site for this interaction, and the mean energy of the response decreases to 0.3 MeV for `A = 16`. These errors are not evidence for the accuracy in a nucleus.

**Approximate state.** For 4 nucleons and for the filled shell `A = 16`, a determinant multiplied by a function of the distance for each pair (`correlated_state`) is accurate for `g = (20, -15.654) MeV`. For `A = 16` its energy is -153.0 MeV in comparison with -153.9 MeV for the exact state, the overlap is 0.991, and the error of the response is the same as that with the exact state (31 percent at 10 MeV). The
Hartree-Fock determinant has the energy -91.2 MeV, and its strength is too large by a factor of 1.6. For 8 and 12 nucleons the shell is not filled, one determinant does not have the symmetry of the exact state, and the overlap is at most 0.35. The energy of the determinant is also far from the exact one. Therefore, the fits of the weaker interactions to
the Hartree-Fock energy of oxygen-16 underestimate its binding.

**Consequence.** The accuracy for helium-4 is not obtained for more nucleons with this interaction, and the cause is the evolution and not the state. The error is not smaller than about 15 percent at `epsilon <= 10 MeV`, where the largest matrix element of the interaction is 20 MeV and that of its difference between neighbors is 36 MeV.

**Limits.** The boxes are smaller than a nucleus of 16 nucleons, only one momentum was used, and the response consists of a small number of levels. Oxygen-16 in a box of normal size has not been computed.

## Correlations of two nucleons in the replacement of the terms of rank 3 (2026-12-27)

In the mean field, a term `z` of rank 3 is replaced by `C z - C^2 z/2`, where `C` contracts one pair of `c^dag` and `c` with the density `rho` of the nucleus. The second term contains products of `rho` in place of the density of two nucleons. Anthony asked for the addition of the correlated part `lambda` of this density, `z -> C z - C^2 z/2 + Lambda z`, where `Lambda` contracts two pairs with `lambda`. The new term has the rank 1. It is
implemented for components that are equivalent (`one_from_three` in `rlm3d/probe_cubic.py`, argument `pairs` of `Probe`), and the cost of a step remains `N^5`. The contraction agrees with the sum over all operators and components for an exact state, and the correction vanishes for a determinant (`tests/test_exact_box.py`). The runs are made with `python scripts/measure_nucleon_number.py run ... --forms 2:pairs`.

**Results** for the exact state, `g = (20, -15.654) MeV`, and the rank 2 with the field, without and with `lambda`. The errors are in percent at the time of the rule for the last time, with the smallest error for all times in parentheses. `t05` is the largest time in MeV^-1 with an error of `C(t)` below 5 percent.

| `A` | sites | 10 MeV, without | 10 MeV, with | 20 MeV, without | 20 MeV, with | `t05`, without | `t05`, with |
|---|---|---|---|---|---|---|---|
| 4 | 12 | 14 (12) | 2.0 (2.0) | 3.8 (3.2) | 0.3 (0.3) | 0.045 | 0.29 |
| 4 | 8 | 15 (14) | 3.5 (3.5) | 4.4 (4.1) | 1.1 (1.1) | 0.04 | 0.10 |
| 8 | 12 | 31 (19) | 26 (15) | 15 (8.2) | 11 (5.5) | 0.025 | 0.04 |
| 8 | 8 | 21 (21) | 22 (18) | 14 (11) | 10 (7.0) | 0.025 | 0.04 |
| 12 | 8 | 17 (14) | 10 (10) | 14 (11) | 7.0 (6.6) | 0.02 | 0.03 |
| 16 | 8 | 31 (23) | 34 (21) | 18 (12) | 11 (8.3) | 0.015 | 0.03 |

- For 4 nucleons the error decreases by a factor of 4 to 12. Most of the error of the mean field is therefore caused by the omission of `lambda` in this case. For the interaction that is fitted to helium-4 it decreases from 21 to 12 percent at 10 MeV (12 sites).
- For 8 to 16 nucleons the error at 20 MeV decreases from 14 to 18 percent to 7 to 11 percent. At 10 MeV there is no consistent improvement, although the smallest error for all times is lower in every case. `t05` increases by a factor of 1.5 to 2. The remaining error is caused by the terms that are not included, i.e. the fluctuations of three nucleons and their correlations in the nucleus. Which of
  them dominates is not known.
- The rule for the last time is less reliable for `A = 16`. It selects 0.43 MeV^-1 at 10 MeV, and the estimate of 21 percent is smaller than the error of 34 percent.
- With the determinant multiplied by pair functions, the errors for 4 nucleons are 3 to 4 percent at 10 MeV. For `A = 16` they are 54 percent at 10 MeV (31 without `lambda`) and 18 percent at 20 MeV (21 without `lambda`), with an estimate of 24 and 10 percent. The evolution with `lambda` is therefore more sensitive to the error of this state, although its overlap with the exact state is 0.991.
- For `g = (0, -9.978) MeV` the error for 4 nucleons decreases from 3 to 1 percent at 10 MeV. For 8 nucleons and 8 sites it increases from 1.9 to 4.5 percent. Larger `A` and 8 nucleons on 12 sites were not computed with `lambda` for this interaction.

**Consequence.** The term improves the result strongly for 4 nucleons and by a factor of 1.3 to 2 at `epsilon = 20 MeV` for more nucleons. It does not give a controlled error at 10 MeV for 8 or more nucleons.

**Limits.** These are the limits of the previous section. The term has not been applied to helium-4 in the periodic box with `L = 4`.

## Proposals for the mean field truncation on the cubic lattice (2026-12-27)

Anthony asked for a team of agents that proposes improvements of the mean field truncation on the cubic lattice, with a part of the agents on speed and memory and a part on a more accurate truncation. He selected the evolution of the probe and the separate operators `c(t)`, proposals without a change of the code, and both benchmarks (4 to 16 nucleons
in the open boxes, and helium-4 in the periodic box with `L = 4`). Six agents made the proposals and a seventh checked the claims below with its own code. No file of the package was changed. The measurements were made with scripts in the temporary folder of the session, which is not part of the repository, so that every number of this section has to be
reproduced by the implementation before it is used. The errors of the response are in percent of the largest value of the exact response for `g = (20, -15.654) MeV` and the exact state unless stated otherwise.

**Finding 1. The closure limits the probe, and the missing rank 3 does not.** The rule `C z - C^2 z/2 + Lambda z` is the complete rule of the generalized normal ordering for the rank 3 (derived by two agents and checked by the review). The cumulant of three nucleons enters only a constant, which does not contribute to the connected correlator. Therefore, the density of three
nucleons in the replacement changes nothing, and the statement of the previous section on the correlations of three nucleons is made more precise as follows. The only omitted object is the normal ordered operator of rank 3, and no rule of contractions at rank 2 includes it. A different closure is the orthogonal projection of the removed terms on the kept operators with the
inner product `<Psi| A^dag B |Psi>` of the nucleus. With this projection the full rank 2 has an error of 0.6 percent at `epsilon = 10 MeV` for 8 nucleons on 8 sites, where the present rule gives 21 to 22 percent.

**Finding 2. The generator of the rank 2 with the field has growing modes.** For 4 nucleons on 8 sites the rank 1 with and without the field and the rank 2 without the field have only real frequencies. The rank 2 with the field has growth rates up to 5.65 MeV (5.96 MeV with `lambda`), with 390 of 4160 eigenvalues above 1 MeV. Whether these modes are the reason that `epsilon = 5 MeV` is not reached was
not shown, since their overlap with the probe was not measured.

**Finding 3. The time of the separate operators is limited by the hopping more than by `V`.** With `V` and the hopping `t_h` scaled separately (`A = 3` at one site, `a = 4 fm`, `L = 2`, weight 3), the error of the correlator is approximately `(V t)^2 (t_h t)^3.8`. On the lattice both scale as `a^-2`, so that the earlier result of a time proportional to `1/|V|` is the same statement.
The fields `state` and `separate` and the field with the exact cumulant give the same error of the state. The missing part is the connected component of rank 3, which no contraction restores. Since the error increases as about `t^5.8`, a prefactor that is smaller by a factor of 10 extends the time by a factor of 1.5. This finding is from one agent and was not repeated by the review.

### Accuracy of the probe

1. **Projection on the operators of rank 1 with the metric of the nucleus** (new for this project, found independently by two agents and reproduced by the review). The vectors are `E_{ll'} |Psi>` with `E_{ll'} = sum_s c^dag_{l s} c_{l' s}`. The matrices `S = <E^dag E>` and `K = <E^dag (H - E_0) E>` are computed, and `K x = w S x` gives the response. No evolution in time and no last time are used. The
   frequencies are real, the response is positive, and the moments `m_0` to `m_3` are exact for an eigenstate, since `(H - E_0) Theta^dag |Psi> = J |Psi>` is in the space.

   | case | state | operators / symmetric states | 5 MeV | 10 MeV | 20 MeV | rank 2 with `lambda`, 10 MeV |
   |---|---|---|---|---|---|---|
   | `A = 4`, 2x2x2 | exact | 64 / 330 | 1.2 | 0.7 | 0.3 | 3.5 |
   | `A = 4`, 3x2x2 | exact | 144 / 1365 | 4.7 | 1.0 | 0.2 | 2.0 |
   | `A = 4`, 3x3x3 | exact | 729 / 27405 | 2.2 | 0.6 | 0.1 | |
   | `A = 8`, 2x2x2 | exact | 64 / 31465 | 14.7 | 7.0 | 2.8 | 22 |
   | `A = 16`, 2x2x2 | exact | 64 / 1.1e6 | 3.2 | 1.6 | 0.6 | 34 |
   | `A = 4`, 2x2x2 | determinant with pair functions | 64 | 3.1 | 1.5 | 0.8 | 3 to 4 |
   | `A = 16`, 2x2x2 | determinant with pair functions | 64 | 9.1 | 7.1 | 5.7 | 54 |

   - One agent obtained 4.9 percent at 10 MeV for `A = 12` on 8 sites and, for helium-4 at `L = 4` with the exact state, 0.2, 2.7, and 9.6 percent at 10 MeV for the three momenta. These were not checked by the review. The present values for helium-4 (4.4, 8.4, and 9.3 percent) are without `lambda` and with the product state, so that this comparison is not for equal inputs.
   - The inputs are larger than those of the present method. `K` requires the density of three nucleons with one index contracted with `V` for an eigenstate, and the density of four nucleons for an approximate state. In the periodic box only `N` operators are required for each momentum (64 at `L = 4`).
   - All eigenvalues of `S` have to be kept. A cutoff that removes directions increases the error (56, 33, and 19 percent for `A = 16` with a relative cutoff of `1e-3`). Noise of `1e-3` of the largest element of `S` and `K` increases the error for `A = 16` from 1.6 to 4.3 percent at 10 MeV in a model of the noise. With 10,000 sampled positions one agent obtained 0.7 percent against 0.68 for `A = 4`, and 7 percent with 1000.
   - For an approximate state there is no estimate of the error. The open shell `A = 8` is the least accurate case. Not computed: 8 nucleons on 12 sites, the weaker interaction, and a nucleus in a box of normal size.
   - Exact test: `S` and `K` against matrices of the Fock space with 3 sites and the moments against `ExactNucleus.response`.
2. **Larger projected spaces.** With the operators `c^dag_l c_l' n_x` added (`N^3` in an open box, `N^2` for each momentum in the periodic box), the moments up to `m_5` are exact. The error at 10 MeV decreases from 7.0 to 4.4 percent for 8 nucleons on 8 sites and to 0.7 and 1.1 percent for helium-4 at the two larger momenta (single precision, and the result depends on the cutoff of the metric). With
   `c^dag_l c_l' n_x n_y` added it is 0.8 percent for 8 nucleons. The metric requires densities of four and five nucleons with diagonal indices, which have to be sampled, and the noise for these spaces was not measured. The full rank 2 in the periodic box at `L = 4` has the dimension of the exact problem of helium-4 and is not a method.
3. **Divided evolution** `C(t) = <Psi| Theta(t/2) Theta(-t/2)^dag |Psi>` for the present rank 2 with `lambda`. For 8 nucleons on 8 sites the error at 10 MeV decreases from 22 to 7 percent at the best time and to 10 to 12 percent at later times (checked by the review). For 4 nucleons there is no gain. It requires the density of four nucleons, it does not remove the growth of the norm, and it is less accurate
   than item 1 at a higher cost. The form `half` of the operator products is the same idea.
4. **Terms `c^dag_k c_k' n_l n_x` in the evolution with the rule of contractions for the rank 4.** These terms give the `t^3` error of the rank 2, with `N^4/2` coefficients and `N^5` for each step. The gain is a conjecture, and Finding 1 indicates that the closure and not the class of operators is the limit.
5. **Largest growth rate of the generator as a diagnostic**, from a few Arnoldi vectors of `Probe.derivative`, reported with each run.

Proposals from the literature that were not tested: a term of rank 2 that is linear in `lambda` and `Y` for the cumulant of three nucleons (Nakatsuji and Yasuda, with the normalization of Tohyama and Schuck), a replacement that is consistent with the number of nucleons, and densities `rho` and `lambda` that are stationary under the truncated equations. The projection of item 1 with a product state as the reference is the
method of arXiv:2610.22069 for Pauli propagation. No reference was found for a mean field replacement in Majorana propagation.

Tested and not recommended: the generalized normal ordering from the start (equivalent to the present rule), the double commutator form (sum rule of 0.81 to 0.84 and errors of 33 to 47 percent), moments alone, the correlator corrected by `error_estimate` (3.5 to 2.4 percent for 4 nucleons and no gain for 8), a fit of positive strengths, and the removal of the growing modes.

### Accuracy of the separate operators

1. **Transition field.** The density of the bra is replaced by `rho_tr = Phi (E^T Phi)^-1 E^T` between the orbitals `Phi` of the preceding operators and the modes `E` of the sink. The time with an error below 0.01 at weight 3 increases from 0.088 to 0.136 MeV^-1 for `A = 3` and from 0.067 to 0.097 for `A = 4` (`a = 4 fm`, `L = 2`, continuous time), which is the value of weight 5. No coefficients are added.
   The review confirmed the formula and the measurement and added three limits. The removed terms vanish exactly only for a determinant as the bra and for the last operator. The fixed density of the modes of the source gives most of the gain (0.120 and 0.086). Only the matrix element with the sink for which the field is built is improved. The field is singular where `E^T Phi` is (0.30 MeV^-1 at `L = 2`), and a
   regularization was not tested. The Trotter circuit, `L = 3`, and weight 5 were not run.
2. **`Lambda` for a target that is correlated at the time zero.** For point sources the cumulant of the bra gives no gain, as recorded before. For one operator on a bound pair the error changes from the order `t^2` to `t^3` (8.8e-4 against 5.5e-3 at 0.03 MeV^-1). It is proposed for `PairField.derivative` in `rlm3d/pair_cubic.py`, with a gain at early times only.
3. **Selection of the products of weight 5 by the densities of the bra and the ket** in place of the coefficient alone. Not measured.

Tested and not recommended: a resummed interaction in the field (the field scaled by 0.5 gives the error of the deletion) and a field from the following operators. By Finding 3 no proposal reaches `T = 1 MeV^-1` for nucleons at one site.

### Speed and memory of the probe (`rlm3d/probe_cubic.py`, `N = 64`, 2 threads)

1. **One Numba kernel for the derivative that uses the range of `V`** (7 nonzero elements for each row). The derivative requires 0.52 s in place of 3.27 s without arrays of `N^4` as temporaries, and it agrees with `Probe.derivative` to `1e-15` (run again by the review). The kernel assumes a real `rho`, covers the form with the field without `lambda`, and is slower than numpy for 8 or 12 sites because of the
   compilation.
2. **Hopping inside the kernel in place of the interaction picture.** All operations of order `N^5` are removed. A step is estimated at 2.7 s in place of the measured 16.1 s, and the errors of `S(q, w)` at `dt = 0.01` are equal to three digits. The Runge-Kutta method of fourth order is then stable only for `dt` below about 0.014 at `a = 2 fm`.
3. **Fixed arrays and single precision.** 13 arrays of `N^4` decrease to 4, and to 2 or 3 with a scheme of five stages. Single precision changes the correlator by `7e-5` of `C(0)`.
4. **`one_from_three` with the range of `V`.** An estimate without a prototype (2.2 s to below 1 s).
5. **Uniform density of the field**, which gives `N^3` coefficients. This changes the result (15 to 17 percent in place of 10 to 12 percent at 10 MeV for one momentum).

With items 1 to 3, `L = 5` is estimated at 40 minutes and 8 to 16 GB for each run. `L = 6` with a dense `Y` requires 35 GB or more. `Y` is dense, has the full rank, and is spread over all sectors of the total momentum for the localized density. The FFT, a packed storage, a larger step, and a symmetric splitting are not recommended.

### Speed and memory of the separate operators (`rlm3d/separate_sparse.py`)

1. **Group of links as a map of blocks with a sort.** `_links` requires 66 to 84 percent of a step. A prototype without the hash table is 4.7 to 9.3 times faster for the half step and agrees to `5e-16` for `floor = 0`. For `floor > 0` it is a different truncation, since the present code removes every contribution below `floor` times `delta` before the sum. At `floor = 0.1` this removal has an error
   of 3.7e-3 in one half step, in comparison with 6.0e-5 for the sum and with the weight 6.8e-3 below `delta`. The effect on the correlator was not measured.
2. **Sparse engine with the rank 2 for `L >= 5`.** About 2e4 products are stored at `L = 5` and 6 for `delta = 1e-5` and times up to 0.12 MeV^-1, where the dense arrays require 469 MB and 2.4 GB for each copy.
3. **Threads over the operators.** A factor of 1.6 to 2 with 4 threads and identical results.
4. **Symmetry under permutations of the axes** for nucleons at one site (a factor of about 4.5, estimated), tables with half the size, and a cutoff of the intermediate states of `vacuum_element`.

An index by site and the translations give no gain (4 percent of the products).

**Implementation (Anthony, 2026-12-27).** The proposals for speed and memory were implemented following `SPEED_PLAN.md` and are merged into `main` (section "Speed and memory of the engines on the cubic lattice"). The prototypes of the agents for them are in `reports/mean_field_truncation/scripts/`.

**Tests of the truncation methods (Anthony, 2026-12-27).** The proposals for the accuracy that keep the evolution in time were tested in a cloud session following `TRUNCATION_PLAN.md`, with the note `writeup/truncation_note.tex` as the result, and are merged into `main` (section "Tests of the proposed truncation methods"). The projection is set aside for another project and is used there only as a reference in the small boxes.

### Decisions for Anthony

- Whether the projection (item 1 of the accuracy of the probe) is admitted as the method under study. It replaces the truncated Heisenberg evolution by a diagonalization in a space of operators, and it requires the densities of three and four nucleons from sampled positions.
- Which of the proposals are implemented. The proposed first tests of the projection are helium-4 at `L = 4` with the product state and sampled densities, 8 nucleons on 12 sites, and the weaker interaction.
- Whether the work on the separate operators continues after Finding 3.

## Tests of the proposed truncation methods (2026-12-27 and 2026-12-28)

The proposals of the previous section for the accuracy were tested following `TRUNCATION_PLAN.md` on the branch `mean-field-truncation-tests`, which was merged into `main` on 2026-12-29. The code is `rlm3d/probe_contraction.py` (general contractions), `rlm3d/probe_truncation.py` (techniques), the functions `growth_rate`, `generator_matrix`, and `hopping` in `rlm3d/probe_cubic.py`, `apply_operator`, `class_expectation`, `symmetric_part`, and `expand` in `rlm3d/exact_box.py`, and the fields `transition` and `source` in `rlm3d/separate_sparse.py`. The tests are
`tests/test_probe_truncation.py` and `test_transition_field` in `tests/test_cubic.py`. The scripts are `scripts/measure_truncation.py`, `scripts/measure_closure.py`, `scripts/measure_separate_scaling.py`, and `scripts/plot_truncation.py`, and the note is `writeup/truncation_note.tex`. The data are `data/explore_truncation.csv` (all techniques and the best closure), `data/explore_truncation_generator.csv` (A0), `data/explore_truncation_stationary.csv` (A7),
`data/explore_truncation_helium.csv`, `data/explore_truncation_helium_sampled.csv`, and `data/explore_truncation_helium_*.npz` (Benchmark 3), and `data/explore_separate_scaling.csv` and new rows of `data/explore_cubic_sparse.csv` (Part C). The defaults of `Probe` and of the scripts were not changed. Every number of the previous section that is used here was reproduced, and the reproduced values are marked.

**Result.** No technique meets the five criteria for a large nucleus. The corrected correlator (A8) is the only technique that reduces the error according to the criterion of the plan. The divided evolution (A1) has the largest gain (a factor of 1.4 to 2.1 for 8 and 16 nucleons at 10 MeV) and fails the criterion by 0.2 percent for 4 nucleons on 8 sites. A2 to A7 do not reduce the error. The selection of a technique is a decision for Anthony.

**Baselines.** The techniques `1:field`, `2:field`, and `2:pairs` reproduce the 54 rows of `data/explore_nucleon_number.csv` for the six cases with the exact state without a difference (`python scripts/measure_truncation.py baselines`), and the rows of the approximate state for (4, 8) and (16, 8). The baselines of Benchmark 3 reproduce the rows of `data/explore_response_approximate.csv` for the rank 1 and 2 with the field (4.4, 8.4, and 9.3 percent at 10 MeV for the rank 2).

**Changes of the plan, with their reasons.** They were applied to all techniques.

- arXiv cannot be reached from the session. The term of A2 was therefore not taken from Donsa et al. and Tohyama and Schuck. Its form, sign, and normalization were fixed with the second order of perturbation theory and tested against the exact cumulant of three nucleons (below).
- The first form of A3 corrected only the average of the removed term over the site of the third nucleon. It vanishes in the cubic box by symmetry. The form that was run projects on the partial trace, as in Lackner et al.
- A5 was added to `dC/dt` and not to `d theta/dt`, since the conversion to an operator of rank 1 requires the inverse of the metric of the nucleus, which is the projection that was set aside.
- The exact test of A4 against `separate_field.py` was replaced by three other tests (below).
- The growth rate is computed from Arnoldi vectors of the evolution over 0.25 MeV^-1 and not of the generator, since the imaginary parts of the eigenvalues are larger than the real parts by a factor of 30 and the iteration for the generator does not converge. For the slower derivatives with the general contractions, the rate is estimated from the norm of a random operator over 2 MeV^-1, which is about 5 percent below the largest rate. For `L = 4` no growth rate was computed (cost of about 50 evolutions).
- The divided evolution failed the criterion by 0.2 percent. It was run on Benchmark 3 in addition to the protocol, since the statistical error of its sampled overlap is required for the decision.
- All runs use one thread for each process. With two threads and more processes than cores, the setup of a case with 12 nucleons did not finish in 20 minutes.

### A0. Diagnostics

Growth rates in MeV, number of eigenvalues with a real part above 1 MeV (of 4160), part of `C(0)` in the modes that increase (`|sum b_j|` and `sum |b_j|` divided by `C(0)`), error at 10 MeV without these modes, and violation of `sum_p c^dag_p y c_p = (A - 2) y` for a random `y` and for the `Y` of the evolution at 0.1 MeV^-1, for the rank 2 with `lambda` (`python scripts/measure_truncation.py diagnose`). The values without `lambda` differ by less than 10 percent, except for the part of `C(0)`.

| `A` | sites | growth rate | above 1 MeV | part of `C(0)` | error without the modes | violation (random, evolved) |
|---|---|---|---|---|---|---|
| 4 | 8 | 5.963 | 382 | 0.5808, 2.374 | 74 | 0.2168, 0.2786 |
| 4 | 12 | 4.943 | - | - | - | 0.2159, 0.3221 |
| 8 | 8 | 4.734 | 409 | 0.3539, 3.481 | 54 | 0.1042, 0.0814 |
| 8 | 12 | 3.454 | - | - | - | 0.1441, 0.1181 |
| 12 | 8 | 15.607 | 547 | 0.3516, 9.696 | 68 | 0.0404, 0.0325 |
| 16 | 8 | 26.147 | 614 | 0.7410, 2.857 | 94 | 0.0229, 0.0190 |

- The rank 1 with the field and the rank 2 without the field have no growing modes on 8 sites (largest real part below `1e-9` MeV from the full matrix). On 12 sites the rank 1 with the field has rates of 0.18 and 0.27 MeV.
- The earlier values of 5.65 and 5.96 MeV for 4 nucleons on 8 sites are reproduced (5.649 and 5.963). The rate increases with the number of nucleons on 8 sites, to 26 MeV for 16.
- The modes that increase are not a small part of the operator. The correlator without them has errors of 30 to 74 percent, and the sum over the modes cancels strongly, since the eigenvectors are not orthogonal. For 16 nucleons the sum over the modes differs from the evolution with the Runge-Kutta steps at late times by more than `C(0)`, so that this decomposition is not accurate there.
- Whether the growth is the reason that `epsilon = 5 MeV` is not reached: the damping (A6) removes the growth and does not reduce the error at 5 MeV, and the error of `C(t)` exceeds 5 percent after 0.03 to 0.04 MeV^-1 for 8 to 16 nucleons, which is before the growth acts. The growth is therefore not the only reason.
- The replacement violates the relation for the number of nucleons by 22 to 34 percent for 4 nucleons and by 2 percent for 16. For a determinant the violation vanishes (tested). Since the growth rate is above 2 MeV, A6 was run in the order of the plan.

### Errors on Benchmark 1

Error of the response in percent of the largest exact value at the time of the rule, with the smallest error for all times in parentheses, for the exact state and `g = (20, -15.654) MeV` (`python scripts/measure_truncation.py criteria`). The cases are (`A`, sites). The corrected correlator (A8) of every technique is in the file with the ending `+corrected`.

`epsilon = 10 MeV`

| technique | (4, 8) | (4, 12) | (8, 8) | (8, 12) | (12, 8) | (16, 8) |
|---|---|---|---|---|---|---|
| rank 1, field | 24.1 (21.6) | 16.7 (15.1) | 20.7 (18.8) | 20.2 (16.9) | 20.8 (18.0) | 23.9 (23.0) |
| rank 2, field | 14.6 (14.2) | 14.1 (12.4) | 21.3 (21.2) | 30.9 (18.9) | 17.0 (14.4) | 30.9 (23.2) |
| rank 2, `lambda` | 3.5 (3.5) | 2.0 (2.0) | 21.5 (18.2) | 25.9 (15.3) | 10.4 (10.0) | 34.2 (20.5) |
| A8, corrected | 2.5 (2.5) | 1.3 (1.3) | 26.0 (18.8) | 15.7 (14.7) | 10.1 (9.6) | 32.2 (15.4) |
| A1, divided | 4.7 (4.7) | 2.1 (2.0) | 10.3 (6.9) | 16.4 (10.2) | 11.0 (10.9) | 24.7 (16.9) |
| A1 with A8 | 12.7 (10.8) | 4.7 (4.6) | 23.2 (20.7) | 26.5 (18.8) | 28.2 (23.3) | 29.6 (27.3) |
| A2, `sign` | 9.2 (8.9) | 5.1 (5.1) | 21.7 (17.4) | 29.0 (16.2) | 15.8 (15.7) | 22.4 (21.3) |
| A2, `inverse` | 9.2 (9.0) | 5.5 (5.4) | 21.1 (18.0) | 32.9 (17.2) | 28.4 (28.4) | 25.9 (24.5) |
| A2, `normalized` | 9.0 (8.7) | 4.8 (4.8) | 21.6 (17.4) | 28.8 (16.1) | 14.8 (14.8) | 17.3 (16.7) |
| A3, consistent | 4.8 (4.2) | 6.3 (5.9) | 21.4 (18.1) | 28.0 (15.5) | 9.3 (9.3) | 32.1 (20.5) |
| A4, class of rank 3 | 12.1 (10.5) | 6.6 (6.1) | 23.7 (18.1) | 12.8 (10.3) | 37.6 (14.7) | 29.9 (20.4) |
| A5, two `lambda` | 6.4 (6.0) | 2.6 (2.6) | 32.7 (18.4) | 16.1 (12.2) | 27.8 (20.9) | 27.5 (16.0) |
| A5 with A8 | 3.2 (3.1) | 2.7 (2.7) | 18.9 (11.1) | 30.4 (12.3) | 19.9 (15.7) | 25.8 (19.9) |
| A6, damped | 3.7 (3.6) | 2.0 (2.0) | 21.6 (18.2) | 25.9 (15.3) | 13.0 (12.9) | 26.9 (21.6) |
| A7, stationary | 5.0 (5.0) | - | - | - | - | 25.6 (17.0) |
| best closure, rank 1 | 0.7 | 1.0 | 7.0 | 5.6 | 4.9 | 1.6 |
| best closure, rank 2 | 0.0 | 0.0 | 0.6 | - | - | - |

`epsilon = 20 MeV`

| technique | (4, 8) | (4, 12) | (8, 8) | (8, 12) | (12, 8) | (16, 8) |
|---|---|---|---|---|---|---|
| rank 1, field | 9.0 (8.7) | 6.0 (5.9) | 12.0 (9.7) | 12.1 (10.6) | 10.6 (9.7) | 11.9 (9.9) |
| rank 2, field | 4.4 (4.1) | 3.8 (3.2) | 13.6 (10.7) | 15.3 (8.2) | 13.7 (10.5) | 17.6 (11.8) |
| rank 2, `lambda` | 1.1 (1.1) | 0.3 (0.3) | 10.3 (7.0) | 11.1 (5.5) | 7.0 (6.6) | 11.5 (8.3) |
| A8, corrected | 0.8 (0.8) | 0.5 (0.5) | 9.4 (6.4) | 6.7 (4.7) | 4.6 (4.0) | 9.4 (5.8) |
| A1, divided | 0.7 (0.7) | 0.3 (0.3) | 3.4 (2.9) | 4.5 (3.7) | 5.2 (4.9) | 7.7 (6.2) |
| A1 with A8 | 2.1 (1.9) | 1.3 (1.1) | 9.1 (5.7) | 11.2 (6.4) | 12.7 (8.4) | 13.8 (9.7) |
| A2, `sign` | 3.2 (3.1) | 1.8 (1.7) | 10.0 (6.4) | 11.8 (5.5) | 6.9 (5.9) | 7.8 (6.6) |
| A2, `inverse` | 3.3 (3.1) | 1.9 (1.9) | 10.4 (6.8) | 13.7 (5.9) | 12.6 (10.5) | 8.5 (7.0) |
| A2, `normalized` | 3.1 (3.0) | 1.6 (1.6) | 9.9 (6.4) | 11.7 (5.5) | 6.7 (5.9) | 7.9 (7.1) |
| A3, consistent | 0.7 (0.7) | 1.0 (1.0) | 10.1 (6.7) | 11.5 (5.5) | 6.9 (6.5) | 11.1 (8.1) |
| A4, class of rank 3 | 2.5 (2.5) | 1.4 (1.4) | 10.6 (6.9) | 4.3 (3.4) | 12.1 (6.7) | 15.7 (7.9) |
| A5, two `lambda` | 2.5 (2.4) | 1.1 (1.0) | 9.0 (6.2) | 5.4 (4.1) | 10.4 (10.1) | 10.2 (8.8) |
| A5 with A8 | 0.7 (0.7) | 0.8 (0.8) | 6.5 (4.3) | 9.3 (4.4) | 10.4 (5.5) | 13.3 (6.3) |
| A6, damped | 1.1 (1.1) | 0.3 (0.3) | 10.3 (7.0) | 11.1 (5.5) | 7.4 (6.5) | 12.4 (8.8) |
| A7, stationary | 1.5 (1.5) | - | - | - | - | 7.7 (6.9) |
| best closure, rank 1 | 0.3 | 0.2 | 2.8 | 1.9 | 1.6 | 0.6 |
| best closure, rank 2 | 0.0 | 0.0 | 0.1 | - | - | - |

**Criteria.** `reduces` is the number of the four cases with 8 to 16 nucleons with an error below the rank 2 with `lambda` at 10 MeV, and whether the error for 4 nucleons is not larger by more than 1 percent. Criterion 3 is the error for (16, 8) with the approximate state divided by that with the exact state (at most 2). Criterion 4 is whether the error does not increase from 8 to 12 to 16 nucleons on 8 sites. Criterion 5 is the largest ratio of the error at the time of the rule to the smallest error (at most 1.5), or no growing modes.

| technique | reduces | criterion 3 | criterion 4 | criterion 5 | growth rate (MeV) |
|---|---|---|---|---|---|
| rank 2, `lambda` | 0 of 4, yes | 1.58 | yes | 1.69 | 3.5 to 26.1 |
| A8, corrected | 3 of 4, yes | 1.39 | yes | 2.10 | 3.5 to 26.1 |
| A1, divided | 3 of 4, no | 1.53 | no | 1.61 | 3.5 to 26.1 |
| A1 with A8 | 1 of 4, no | - | no | 1.41 | 3.5 to 26.1 |
| A2, `sign` | 1 of 4, no | 1.14 | yes | 1.78 | 2.1 to 14.2 |
| A2, `inverse` | 2 of 4, no | - | yes | 1.92 | 2.0 to 29.5 |
| A2, `normalized` | 1 of 4, no | - | yes | 1.79 | 1.7 to 13.2 |
| A3, consistent | 3 of 4, no | 1.70 | yes | 1.81 | 2.5 to 25.7 |
| A4, class of rank 3 | 2 of 4, no | 0.80 | yes | 2.55 | 11.8 to 29.2 |
| A5, two `lambda` | 2 of 4, no | 0.82 | yes | 1.78 | 2.2 to 26.1 |
| A5 with A8 | 2 of 4, yes | 1.14 | no | 2.46 | 2.2 to 26.1 |
| A6, damped | 1 of 4, yes | 1.33 | yes | 1.69 | 2.2 to 26.1 |
| A7, stationary | 1 of 1, - | 1.22 | - | 1.51 | 5.8 to 24.8 |

- Criterion 1 (cost). A8, A3, A6, and A7 have the coefficients and the cost of the rank 2. A1 has the same coefficients and requires the overlap from sampled positions. A2 and A5 cost `N^6` with the general contractions, and A4 has `N^4/2` further coefficients and was run only with the general contractions.
- Criterion 2 (densities). A1 requires the density of four nucleons through sampled positions, and A4 the density of three nucleons with two diagonal indices. All others require the densities of one and two nucleons.
- For 16 nucleons most techniques are below the baseline at the time of the rule. The rule selects 0.43 MeV^-1 for the baseline, where its error is 34.2 percent, and the smallest error for all times is 20.5 percent. The smallest errors of the techniques are 16 to 25 percent, so that this is a consequence of the last time.

### Techniques

- **A8, corrected correlator.** `C(0) - i int <Theta(s) J> ds`, with the estimate and the last time of the uncorrected correlator. The earlier values (3.5 to 2.4 percent for (4, 8), no gain for 8 nucleons on 8 sites) are reproduced (3.5 to 2.5, and 21.5 to 26.0). It reduces the error for (8, 12) from 25.9 to 15.7 percent and at 20 MeV in all cases with 8 to 16 nucleons. For the rank 1 and for the rank 2 without `lambda` it increases the error for more than 4 nucleons.
- **Higher orders of the corrected correlator** (asked for by Anthony during the session, 2026-12-28, not part of the plan). The order `n` uses the exact derivatives of `C` at the time zero up to `n - 1` and the `n`-fold integral of `(-i)^n <Theta(s) J_n>` with `J_n |Psi> = (H - E)^n Theta^dag |Psi>` (`higher_order` in `rlm3d/probe_truncation.py`, techniques `2:pairs+order2` and `2:pairs+order3`, with the vectors from the exact state). The orders 0 and 1 are the plain and the corrected correlator. Errors at 10 MeV (20 MeV)
  for the orders 0, 1, 2, and 3: 3.5, 2.5, 9.0, and 270 (1.1, 0.8, 1.4, and 23) for (4, 8), 21.5, 26.0, 23.0, and 80 (10.3, 9.4, 4.9, and 37) for (8, 8), and 10.4, 10.1, 16.9, and 27 (7.0, 4.6, 5.6, and 11) for (12, 8). The order 2 is better only for (8, 8) at 20 MeV, and the order 3 is worse in all cases. Two effects were measured for (4, 8) and (8, 8). The error of `<Theta(s) J_n>` relative to its largest exact value at `s = 0.05 MeV^-1` increases with `n` (0.007, 0.019, 0.105, and 0.58 for 4 nucleons and 0.073, 0.051, 0.157, and 0.87 for 8), since `J_n` weights
  each level with the power `n` of its energy and the strength reaches levels up to 166 and 188 MeV, where the mean energy is 14 and 20 MeV. The `n`-fold integral of this error increases with a power of the time (error of the correlator divided by `C(0)` at 0.8 MeV^-1: 0.9, 0.5, 6.0, and 194 for 4 nucleons). For a large nucleus the order `n` requires the density of `2 + n` nucleons. These two measurements were made with a script outside the repository.
- **A1, divided evolution.** Tests: for two nucleons all divisions of the time give the exact correlator to `1e-5`, and in the periodic box the overlap with the vector at the time zero is the correlator from the expectation values to `1e-10`. The earlier value for (8, 8) is reproduced (21.5 to 10.3 percent at the time of the rule, 6.9 at the best time). The new estimate is the largest difference of the overlaps for all divisions of the time. No gain for 12 nucleons, and 1.2 percent worse for (4, 8).
- **A1 with A8.** `C(0) - i int <a(s/2)| H - E |a(-s/2)> ds`. Less accurate than both (12.7, 23.2, and 28.2 percent for 4, 8, and 12 nucleons on 8 sites).
- **A2, cumulant of three nucleons.** `lambda_3 = -A sum lambda_2 sigma lambda_2` with the sign of `2 n - 1` in the natural orbitals. Test: for 4 nucleons on 3 sites and the interaction multiplied by 0.01 the product agrees with the exact cumulant to 0.2 percent for the operators with one or two particles above the occupied orbital in both `c^dag` and `c`, and it vanishes for a determinant. The elements with three particles and three holes are of the same order and are not contained. The term that is added is `N z - C N z`, where `N z` is the
  operator of rank 2 that remains if one of the two `lambda` is not contracted, and the change of `sigma` is neglected. It corresponds to an evolution of the densities in which the cumulant of three nucleons follows `lambda`, and it is not part of the rule of contractions. The forms `inverse` (`1/(2 n - 1)`) and `normalized` (Tohyama and Schuck) give the same conclusion.
- **A3, consistent replacement.** `z -> (A - 2) y' + R(z - T y')` with `y' = (S T)^-1 S z`. Tests: for `V[k, x] = (v_k + v_x)/2` the replacement is `(A - 2) y` to `1e-14`, and for a determinant the correction does not change the operator at the left of the state. No gain, and worse for 4 nucleons, where the violation is largest.
- **A4, operators `c^dag_k c_k' n_l n_x`.** Tests: the expectation value against the Fock space, the power 4 in place of 3 of the time in the error without the field, and the exact derivative of the correlator for a determinant with random coefficients (`test_derivative_for_a_determinant`). The last test found an error in the hopping of the nucleons at fixed sites in the first version, and the rows of that version were removed from the data file before they were used. The response is less accurate than the baseline for 4 nucleons (12.1 and 6.6 percent in place of 3.5 and 2.0), for (8, 8), and for (12, 8) (37.6 in place of 10.4), and more accurate for (8, 12) (12.8 in place of 25.9) and (16, 8). The growth rate is 12 to 29 MeV on 8 sites.
- **A5, products of two `lambda`.** Tests: the general contractions with four components against those with one component for spin orbitals, and against a sum for antisymmetric tensors. The comparison with the exact `<: z : X>` for a weak interaction shows that the term is canceled by the cumulant of four nucleons for `X = c^dag_h c_p` (exact value smaller than the term by a factor of 4 at the interaction multiplied by 0.01), and that the terms with the cumulant of three nucleons are of the same order for other `X`. The term is therefore not the
  leading part of the omitted contribution.
- **A6, damping.** Rates of 0.5, 1, and 2 times the largest growth rate and the extrapolation with a polynomial of degree 2. The extrapolation returns the undamped error for 4 and 8 nucleons within 0.2 percent. No gain.
- **A7, stationary densities.** Newton steps of the smallest norm for the densities that are invariant under the symmetries of the box. Converged in 4 steps for (4, 8) and (16, 8), with the largest rate of change of an expectation value from 4.8 to 81 MeV at the start to below `1e-12` MeV, and changes of `rho` and `G` of 3 to 4 and 4 to 10 percent (`data/explore_truncation_stationary.csv`). With these densities in the field, the error at 10 MeV for (16, 8) decreases from 34.2 to 25.6 percent with the exact state and from 53.8 to 31.3 percent with the approximate state. For (4, 8) it increases from 3.5 to 5.0 and from 3.1 to 4.6 percent. The sensitivity to the state decreases, and the error is not below that of the other techniques.

### Part B. Best closure

Response from the diagonalization of `H` in the space of the operators of rank 1 or 2 on the exact state (`python scripts/measure_closure.py`), in percent at 5, 10, and 20 MeV. The earlier values are reproduced (0.7, 7.0, 1.6, and 4.9 percent at rank 1 and 0.6 percent at rank 2 for (8, 8), all at 10 MeV).

| case | rank 1 | rank 2 |
|---|---|---|
| (4, 8) | 1.2, 0.7, 0.3 | 0.0, 0.0, 0.0 |
| (4, 12) | 4.7, 1.0, 0.2 | 0.0, 0.0, 0.0 |
| (8, 8) | 14.7, 7.0, 2.8 | 1.7, 0.6, 0.1 |
| (8, 12) | 15.3, 5.6, 1.9 | - |
| (12, 8) | 14.7, 4.9, 1.6 | - |
| (16, 8) | 3.2, 1.6, 0.6 | - |

### Benchmark 2. Approximate state

Errors at 10 MeV with the determinant multiplied by pair functions (overlap 0.9995 for (4, 8) and 0.991 for (16, 8)).

| technique | (4, 8) exact | (4, 8) approximate | (16, 8) exact | (16, 8) approximate |
|---|---|---|---|---|
| rank 1, field | 24.1 (21.6) | 24.3 (21.8) | 23.9 (23.0) | 24.7 (23.8) |
| rank 2, field | 14.6 (14.2) | 14.2 (13.8) | 30.9 (23.2) | 31.1 (21.4) |
| rank 2, `lambda` | 3.5 (3.5) | 3.1 (3.1) | 34.2 (20.5) | 53.8 (21.9) |
| A8, corrected | 2.5 (2.5) | 2.0 (2.0) | 32.2 (15.4) | 44.7 (18.1) |
| A1, divided | 4.7 (4.7) | 4.0 (3.9) | 24.7 (16.9) | 37.7 (19.6) |
| A2, `sign` | 9.2 (8.9) | 8.6 (8.5) | 22.4 (21.3) | 25.7 (21.2) |
| A3, consistent | 4.8 (4.2) | 5.7 (4.7) | 32.1 (20.5) | 54.5 (21.7) |
| A4, class of rank 3 | 12.1 (10.5) | 12.0 (10.7) | 29.9 (20.4) | 24.0 (23.4) |
| A5, two `lambda` | 6.4 (6.0) | 5.9 (5.6) | 27.5 (16.0) | 22.5 (16.6) |
| A5 with A8 | 3.2 (3.1) | 2.6 (2.6) | 25.8 (19.9) | 29.3 (20.7) |
| A6, damped | 3.7 (3.6) | 3.3 (3.3) | 26.9 (21.6) | 35.7 (22.5) |
| A7, stationary | 5.0 (5.0) | 4.6 (4.6) | 25.6 (17.0) | 31.3 (18.2) |
| best closure, rank 1 | 0.7 | 1.5 | 1.6 | 7.1 |

- The earlier value for (16, 8) with the approximate state and `lambda` is reproduced (53.8 percent, 54 before). For 4 nucleons the errors are those of the exact state within 1 percent.
- The ratio of the errors for (16, 8) is at most 1.70 for all techniques, so that criterion 3 is met by all of them. The forms without `lambda` have ratios of 1.01 and 1.03.
- The best closure for the operators of rank 1 has 7.1 percent with the approximate state in place of 1.6 percent (earlier values 7.1 and 1.6).

### Benchmark 3. Helium-4 at `L = 4`

Errors in percent at 10 and 20 MeV for the three momenta, with the product of pair functions for the densities and the expectation values (`python scripts/measure_truncation.py helium` and `helium-divided`). The values with the expectation values of the exact state differ by less than 1 percent.

| technique | 0.79 fm^-1, 10 MeV | 0.79, 20 MeV | 1.11, 10 MeV | 1.11, 20 MeV | 1.36, 10 MeV | 1.36, 20 MeV |
|---|---|---|---|---|---|---|
| rank 1, field | 6.7 (5.8) | 2.5 (1.2) | 27.5 (27.5) | 9.2 (9.0) | 41.9 (33.6) | 15.6 (12.0) |
| rank 1, field, corrected | 2.5 (2.4) | 1.0 (1.0) | 19.1 (18.1) | 6.5 (6.5) | 32.8 (28.7) | 13.7 (13.3) |
| rank 2, field | 4.4 (3.9) | 1.9 (1.7) | 8.4 (8.4) | 2.3 (2.3) | 9.3 (8.3) | 3.3 (3.2) |
| rank 2, field, corrected | 2.0 (1.6) | 0.5 (0.5) | 7.1 (6.7) | 2.8 (2.4) | 14.5 (14.0) | 5.6 (5.0) |
| rank 2, `lambda` | 8.9 (8.7) | 3.0 (2.8) | 5.9 (5.3) | 2.0 (1.8) | 6.8 (6.4) | 2.0 (1.8) |
| A8, corrected | 4.0 (2.7) | 0.6 (0.6) | 7.6 (6.1) | 2.2 (2.0) | 8.2 (7.0) | 2.3 (2.2) |
| A1, divided | 5.6 (4.9) | 1.8 (1.5) | 3.2 (2.9) | 1.0 (1.0) | 9.3 (9.0) | 2.4 (2.4) |

- The rank 2 with `lambda`, which had not been applied to this model, reduces the error at 10 MeV for the two larger momenta (8.4 to 5.9 and 9.3 to 6.8 percent) and increases it for the smallest one (4.4 to 8.9 percent).
- The corrected correlator reduces the error for the smallest momentum for all forms (to 2.5, 2.0, and 4.0 percent) and increases it for the rank 2 at the larger momenta, except for the rank 2 with the field at 1.11 fm^-1.
- The divided evolution gives 5.6, 3.2, and 9.3 percent at 10 MeV, so that it reduces the error for the two smaller momenta and increases it for the largest one. No technique is the most accurate for all three momenta.
- Statistical error of the sampled overlap of the divided evolution: the mean difference of the response from that with all positions, in percent of the largest exact value at 10 MeV, is 1.8, 3.7, and 6.8 for 1000 positions (100 batches), 0.7, 1.0, and 2.5 for 10,000 (10 batches), and 0.2, 0.2, and 0.6 for 100,000 (one batch) for the three momenta. The largest value for a batch of 1000 is 20 percent. The positions are independent samples from the exact probability `Psi_0 Psi` of the product state.
- The growth rate at `L = 4` was not computed.

### Second interaction (check)

Errors at 10 MeV for `g = (0, -9.978) MeV`, for which the nucleons form clusters.

| technique | (4, 8) | (8, 8) |
|---|---|---|
| rank 1, field | 9.1 (7.6) | 7.3 (7.1) |
| rank 2, field | 2.9 (2.9) | 1.9 (1.8) |
| rank 2, `lambda` | 1.4 (1.4) | 4.5 (3.0) |
| A8, corrected | 1.4 (1.4) | 2.0 (1.2) |
| A1, divided | 1.1 (1.1) | 2.3 (2.0) |
| A2, `sign` | 1.5 (1.5) | 6.0 (5.5) |
| A3, consistent | 1.4 (1.4) | 4.6 (3.1) |
| A5, two `lambda` | 1.6 (1.5) | 8.9 (2.9) |
| A5 with A8 | 2.3 (2.3) | 10.5 (3.8) |
| A6, damped | 1.4 (1.4) | 5.0 (3.0) |
| best closure, rank 1 | 0.4 | 1.2 |

- The rank 2 with `lambda` reproduces the earlier values (1.4 and 4.5 percent). The corrected correlator and the divided evolution reduce the error for 8 nucleons to 2.0 and 2.3 percent. As before, these errors are not evidence for the accuracy in a nucleus.

### Part C. Separate operators

- **C0, scaling of the error.** The error of the correlator of three nucleons at one site (`a = 4 fm`, `L = 2`, weight 3, field `separate`) was measured in the sparse engine with the Trotter circuit and `dt = 0.002 MeV^-1`, against the state with the same circuit, with the couplings multiplied by `f_V` and the hopping by `f_h` for 25 pairs of factors between 0.5 and 2
  (`python scripts/measure_separate_scaling.py`, `data/explore_separate_scaling.csv`). The fit to the 1006 errors between `1e-7` and `1e-2` is `error = c f_V^2.10 f_h^3.51 t^5.46`, with a deviation of 0.5 in the logarithm. The earlier value `(V t)^2 (t_h t)^3.8` from one agent in continuous time is reproduced within this deviation. The error increases with a higher power of the hopping than of the interaction.
- **C1, transition field.** The fields `transition` (`rho_tr = Phi (E^T Phi)^-1 E^T`) and `source` (the fixed density of the modes of the source) are values of the field of `SparseOperators` (`_density` in `rlm3d/separate_sparse.py`). The threshold for the smallest singular value of `E^T Phi` was fixed as 0.05 before the runs, below which the density of the orbitals is used. Tests (`test_transition_field` in `tests/test_cubic.py`): the transition density is a projector that does not
  change the orbitals and vanishes outside the modes of the sink, and the error of three nucleons at one site decreases from `separate` to `source` to `transition`. The exact test of the plan (vanishing matrix element of the removed terms for a determinant as the bra and as the ket) was not written, since the engine has no function for the matrix element of the removed terms. Largest time in MeV^-1 with an error below 0.01 (`a = 4 fm`, `dt = 0.01 MeV^-1`, `python scripts/measure_cubic.py sparse L A --a 4 --rank R --field FIELD`, rows
  appended to `data/explore_cubic_sparse.csv`):

  | `L` | `A` | nucleons | weight | `separate` | `source` | `transition` | ratio `transition`/`separate` |
  |---|---|---|---|---|---|---|---|
  | 2 | 3 | one site | 3 | 0.085 | 0.113 | 0.133 | 1.58 |
  | 2 | 4 | one site | 3 | 0.067 | 0.085 | 0.095 | 1.43 |
  | 3 | 3 | one site | 3 | 0.107 | 0.143 | 0.165 | 1.54 |
  | 3 | 4 | one site | 3 | 0.084 | 0.108 | 0.118 | 1.40 |
  | 2 | 4 | one site | 5 | 0.100 | 0.159 | 0.191 | 1.90 |
  | 3 | 4 | one site | 5 | 0.130 | 0.173 | 0.195 | 1.49 |
  | 2 | 3 | separated | 3 | 0.441 | 0.349 | 0.351 | 0.80 |
  | 2 | 4 | separated | 3 | 0.364 | 0.303 | 0.305 | 0.84 |
  | 3 | 3 and 4 | separated | 3 | above 0.6 | above 0.6 | above 0.6 | |

  - For nucleons at one site the time increases by a factor of 1.4 to 1.6 at weight 3 and of 1.5 to 1.9 at weight 5, and the fixed density of the source gives about 60 to 70 percent of the gain. The earlier values in continuous time (0.088 to 0.136 for `A = 3` and 0.067 to 0.097 for `A = 4`) are reproduced with the Trotter circuit (0.085 to 0.133 and 0.067 to 0.095).
  - For separated nucleons at `L = 2` the time decreases by a factor of 0.8. The overlap `E^T Phi` has a smallest singular value of 0.04 to 0.05 at 0.42 to 0.47 MeV^-1, and the regularization was used in 4 evaluations at the end of the run with `A = 3`. At `L = 3` the error of all three fields remains below 0.01 up to 0.6 MeV^-1.
  - The weight 5 for separated nucleons was not run (more than 1200 s for each run in the recorded data), and the runs of the weight 5 with `transition` and `source` at `L = 3` ended at the limit of 900 s after the error of 0.01 was reached. For three nucleons the weight 5 is exact.
  - The conclusion on the separate operators is not changed. A factor of 1.5 in the time is the gain that the power of the time in C0 allows for a prefactor that is smaller by a factor of 10, and the times remain below those that the estimator requires.
- **C2, `Lambda` in the pair operators.** Not tested. C1 shows a gain for nucleons at one site, so that the condition of the plan for C2 is met, and it was not done in this session for lack of time.

### Tests and limits

- `tests/test_probe_truncation.py` contains 16 tests. The general contractions agree with the functions of `Probe`, with the same contractions for spin orbitals, and with the exact cumulant of three nucleons.
- The boxes with more than four nucleons have 8 or 12 sites, one momentum was used in them, and the response consists of a small number of levels. No case with more than 16 nucleons, no open shell with an approximate state, and no box of normal size were computed. The sampled overlap of the divided evolution was measured only for helium-4, with independent positions from the exact probability and not with the sampler of `rlm3d/sampled_cubic.py`.
- Not done: the growth rate at `L = 4`, the growth rate of A4 on 12 sites, C2, and the weight 5 for separated nucleons in C1. A7 was run only for the cases of Benchmark 2, as the plan states.

### Larger lattices and convergence between ranks (asked for by Anthony, 2026-12-28)

Anthony asked for tests on a larger lattice, since the small boxes may not represent the performance, and proposed checks of the convergence with the rank where no exact reference exists. The exact reference limits the size. With the vectors stored by their elements with sorted indices (`ground_state_symmetric`, `response_symmetric`, and `apply_operator_reduced` in `rlm3d/exact_box.py`, tested against the ordinary functions), 8 nucleons on 16 sites are possible (2.1e8 elements, 30 minutes for the ground state and 30 minutes for the response, 10 GB).
12 or 16 nucleons on more than 8 sites and helium-4 at `L = 5` with the rank 2 are not possible in the memory of the session.

**4 nucleons on 8 to 27 sites.** Errors at 10 MeV in percent at the time of the rule, with the smallest error in parentheses, and the largest growth rate in MeV. A2 and A5 use the general contractions and were run up to 16 sites.

| technique | 8 sites | 12 sites | 16 sites | 18 sites | 27 sites |
|---|---|---|---|---|---|
| rank 1, field | 24.1 (21.6) | 16.7 (15.1) | 14.7 (13.5) | 12.6 (12.6) | 12.3 (12.3) |
| rank 2, field | 14.6 (14.2) | 14.1 (12.4) | 13.2 (11.8) | 10.0 (8.1) | 6.7 (5.8) |
| rank 2, `lambda` | 3.5 (3.5) | 2.0 (2.0) | 2.2 (2.1) | 2.4 (2.2) | 2.3 (2.1) |
| A8, corrected | 2.5 (2.5) | 1.3 (1.3) | 1.5 (1.5) | 0.9 (0.8) | 1.1 (0.9) |
| A1, divided | 4.7 (4.7) | 2.1 (2.0) | 1.2 (1.2) | 2.8 (2.5) | 2.4 (2.1) |
| A2, `sign` | 9.2 (8.9) | 5.1 (5.1) | 4.0 (4.0) | 3.9 (3.9) | - |
| A3, consistent | 4.8 (4.2) | 6.3 (5.9) | 6.5 (6.2) | 3.5 (3.3) | 2.5 (2.5) |
| A4, class of rank 3 | 12.1 (10.5) | 6.6 (6.1) | 5.4 (5.1) | - | - |
| A5, two `lambda` | 6.4 (6.0) | 2.6 (2.6) | 0.9 (0.9) | 2.1 (1.9) | - |
| A6, damped | 3.7 (3.6) | 2.0 (2.0) | 2.2 (2.1) | 2.4 (2.2) | 2.3 (2.1) |
| best closure, rank 1 | 0.7 | 1.0 | 0.8 | 0.8 | 0.6 |
| growth rate, rank 2 with `lambda` | 5.963 | 4.943 | 3.187 | 2.883 | 2.02 |

- The rank 2 with `lambda` has 2.0 to 2.4 percent from 12 to 27 sites, and the corrected correlator 0.9 to 1.5 percent. The divided evolution gives no systematic gain for 4 nucleons. The growth rate decreases from 6.0 MeV on 8 sites to 2.0 MeV on 27 sites.
- The error of A3 decreases to that of the baseline on 27 sites, and that of A2 and A5 decreases with the number of sites. None of them is below the corrected correlator, except A5 on 16 sites (0.9 percent).

**8 nucleons on 8, 12, and 16 sites.** Errors at 10 MeV (20 MeV in the second line of each technique).

| technique | 8 sites | 12 sites | 16 sites |
|---|---|---|---|
| rank 1, field | 20.7 (18.8) | 20.2 (16.9) | 12.6 (10.5) |
| | 12.0 (9.7) | 12.1 (10.6) | 6.4 (6.0) |
| rank 2, field | 21.3 (21.2) | 30.9 (18.9) | 12.5 (12.5) |
| | 13.6 (10.7) | 15.3 (8.2) | 6.4 (6.2) |
| rank 2, `lambda` | 21.5 (18.2) | 25.9 (15.3) | 15.7 (10.8) |
| | 10.3 (7.0) | 11.1 (5.5) | 6.0 (4.5) |
| A8, corrected | 26.0 (18.8) | 15.7 (14.7) | 10.0 (9.7) |
| | 9.4 (6.4) | 6.7 (4.7) | 3.3 (3.0) |
| A1, divided | 10.3 (6.9) | 16.4 (10.2) | 7.0 (6.3) |
| | 3.4 (2.9) | 4.5 (3.7) | 2.4 (2.2) |
| growth rate, rank 2 with `lambda` | 4.734 | 3.454 | 4.128 |

- The errors decrease from 8 and 12 sites to 16 sites for all forms. For the rank 2 with `lambda` the error at 10 MeV is 21.5, 25.9, and 15.7 percent, and for the corrected correlator 26.0, 15.7, and 10.0 percent. At 20 MeV the corrected correlator has 3.3 percent on 16 sites.
- The divided evolution has 10.3, 16.4, and 7.0 percent at 10 MeV and 3.4, 4.5, and 2.4 percent at 20 MeV, so that its gain of a factor of 1.6 to 2.2 for 8 nucleons remains on 16 sites. On 16 sites it was run with the vectors at every second step (time grid of 0.01 MeV^-1) and up to 0.6 MeV^-1, since each of the 62 vectors requires about one minute, and the rule selects the last time. For (8, 8) and (4, 16) the coarser grid changes the error by at most 0.3 percent, and the shorter time by at most 2.4 percent at 10 MeV.
- The rank 1 with the field is as accurate as the rank 2 at 10 MeV on 16 sites (12.6 and 12.5 to 15.7 percent). The growth rate does not decrease for 8 nucleons (4.7, 3.5, and 4.1 MeV).
- A2 to A7 were not run on 16 sites for 8 nucleons (cost of the general contractions and of the setup of this case, which requires 20 minutes for each run).

**Convergence between ranks as an estimate of the error** (`python scripts/measure_truncation.py convergence`, `data/explore_truncation_convergence.csv`). `change` is the largest difference of the response between two consecutive members of the sequence rank 1 with the field, rank 2 with `lambda`, and rank 2 with the operators of A4, at the time of the rule of the higher one, in percent of the largest value of the higher one. It does not use the exact response. `error` is the true error of the higher member. Values at 10 MeV.

| `A` | sites | step | change | error | error of the lower member | error/change |
|---|---|---|---|---|---|---|
| 4 | 8 | rank 1 to rank 2 | 21.2 | 3.5 | 24.1 | 0.17 |
| 4 | 8 | rank 2 to rank 2 with A4 | 12.9 | 12.1 | 4.0 | 0.94 |
| 4 | 12 | rank 1 to rank 2 | 16.8 | 2.0 | 16.7 | 0.12 |
| 4 | 16 | rank 1 to rank 2 | 16.2 | 2.2 | 14.7 | 0.13 |
| 4 | 18 | rank 1 to rank 2 | 13.1 | 2.4 | 12.6 | 0.18 |
| 8 | 8 | rank 1 to rank 2 | 8.8 | 21.5 | 27.0 | 2.43 |
| 8 | 8 | rank 2 to rank 2 with A4 | 8.5 | 23.7 | 21.9 | 2.80 |
| 8 | 12 | rank 1 to rank 2 | 16.2 | 25.9 | 30.0 | 1.59 |
| 8 | 16 | rank 1 to rank 2 | 7.6 | 15.7 | 11.1 | 2.07 |
| 12 | 8 | rank 1 to rank 2 | 28.4 | 10.4 | 34.6 | 0.36 |
| 12 | 8 | rank 2 to rank 2 with A4 | 30.1 | 37.6 | 10.8 | 1.25 |
| 16 | 8 | rank 1 to rank 2 | 24.5 | 34.2 | 59.8 | 1.40 |
| 16 | 8 | rank 2 to rank 2 with A4 | 24.0 | 29.9 | 32.3 | 1.25 |

- For 4 nucleons the change from the rank 1 to the rank 2 is the error of the rank 1, and the error of the rank 2 is smaller by a factor of 5 to 8. For 8 and 16 nucleons the change is smaller than the error of the rank 2 by a factor of 1.4 to 2.4, since the errors of both ranks are of the same size and have a common part. For 12 nucleons it is larger by a factor of 2.7.
- The ratio of the error to the change is between 0.12 and 2.4 for the step from the rank 1 to the rank 2 and up to 2.8 for the step to the operators of A4. Therefore, the change between two ranks is not an estimate of the error within a factor of 2, and it underestimates the error in the cases with the largest errors. The step to the operators of A4 increases the error in three of the four cases, so that the sequence does not converge at this order.
- A check of the convergence on a lattice without an exact reference would require a third member that is a full rank 3 (`N^6` coefficients, 6 GB on 27 sites, implemented later, "Full rank 3"), densities of more than 4 nucleons from sampled positions of an approximate state (`rlm3d/sampled_cubic.py` contains only 4 nucleons), and the memory of the rank 2 (`L = 4` or about 30 sites without the engines of `SPEED_PLAN.md`).

**Consequence.** The errors for 8 nucleons decrease with the number of sites, so that the boxes with 8 sites overestimate the error of the method for a nucleus of this size. The order of the techniques is not changed by the larger lattices. The corrected correlator gives the smallest error at the time of the rule for 4 nucleons on 12 to 27 sites, and the divided evolution gives the smallest error for 8 nucleons on 8 and 16 sites (7.0 percent at 10 MeV on 16 sites, where the corrected correlator has 10.0 and the rank 2 with `lambda` 15.7 percent). Whether the error for 8 to 16 nucleons continues to decrease in a box of normal size cannot be decided with an exact reference in this session, and the change between the ranks does not replace it.

### Full rank 3 (asked for by Anthony, 2026-12-28)

Anthony asked for the full rank 3 as the third member of the sequence of ranks. The probe is `Theta = theta c^dag c + (1/2) Y c^dag c^dag c c + (1/6) Z c^dag c^dag c^dag c c c` with `N^6` coefficients in `Z` (`TripleProbe` in `rlm3d/probe_rank3.py`). The terms of rank 4 of `i[V, Theta]` are deleted (`3:none`) or replaced by the contractions with the density (`3:field`), with the density and `lambda` (`3:pairs`), or with the density, `lambda`, and the cumulant of three nucleons (`3:triples`).
The replacement is the rule of the rank 2 at one rank higher. With `C`, `Lambda`, and `Lambda_3` the single contraction with the density, the contraction with `lambda`, and that with the cumulant of three nucleons, the term `z` of rank 4 gives `C z` to the rank 3, `Lambda z - C^2 z/2` to the rank 2, and `C^3 z/6 - C Lambda z + Lambda_3 z` to the rank 1. The cost of one derivative is `N^7`.

- **Expectation value.** The correlator requires `<c^dag c^dag c^dag c c c>` between the state and the right state (`N^6` elements, `expectation_three` in `rlm3d/exact_box.py`). The routine sums over the configurations of the other nucleons of each component and forms no array that is larger than the state. It requires 0.4 s for 8 nucleons on 8 sites and 16 s on 12 sites, where the first routine from `N^2` expectation values of two nucleons (`expectation_three_from_two`, kept as a check) requires 7.2 s on 8 sites.
  For 8 nucleons on 16 sites the real and the imaginary part of the right state are formed one at a time (`three_body` in `rlm3d/probe_truncation.py`), and the run requires 7 GB.
- **Checks.** `tests/test_probe_rank3.py` contains 11 tests. The derivative agrees with the general contractions of `rlm3d/probe_contraction.py` to 1e-12, the evolution of three nucleons without a replacement is exact (errors of 3e-6 and 7e-6 at `dt = 0.0025 MeV^-1`), the densities of three nucleons agree with the Fock space, and the two routines for the expectation value agree to 1e-15 in five cases with up to 16 nucleons on 6 sites.
  For 4 nucleons on 8 sites the error at `t = 0.01 MeV^-1` is 1e-5, where the rank 2 with `lambda` has 7.6e-5.
- **Cost.** One derivative requires 0.04, 0.2, and 0.6 s on 8 sites and 0.5, 2.2, and 5.8 s on 12 sites for the field, `lambda`, and the cumulant of three nucleons. The run of `3:pairs` for 4 nucleons on 16 sites required 3.5 hours on one core. `3:pairs` and `3:triples` were not run for 8 nucleons on 16 sites. These times are for the form with numpy, and those with the kernels are in "Truncation techniques with the fast engines".

**Errors.** Errors at the time of the rule in percent, with the smallest error in parentheses, for `(A, sites)`. The rows of the rank 2 are those of the tables above.

At `epsilon = 10 MeV`.

| technique | (4, 8) | (4, 12) | (4, 16) | (8, 8) | (8, 12) | (8, 16) | (12, 8) | (16, 8) |
|---|---|---|---|---|---|---|---|---|
| rank 2, `lambda` | 3.5 (3.5) | 2.0 (2.0) | 2.2 (2.1) | 21.5 (18.2) | 25.9 (15.3) | 15.7 (10.8) | 10.4 (10.0) | 34.2 (20.5) |
| A8, corrected | 2.5 (2.5) | 1.3 (1.3) | 1.5 (1.5) | 26.0 (18.8) | 15.7 (14.7) | 10.0 (9.7) | 10.1 (9.6) | 32.2 (15.4) |
| `3:none` | 10.8 (8.9) | - | - | - | - | - | - | - |
| `3:field` | 15.6 (12.8) | 11.2 (9.4) | 6.7 (6.5) | 19.9 (13.0) | 12.4 (10.4) | 3.8 (3.6) | 27.6 (20.6) | 31.4 (26.5) |
| `3:pairs` | 12.6 (12.6) | 6.2 (4.7) | 4.4 (4.1) | 12.1 (11.3) | 8.3 (7.9) | - | 20.8 (18.7) | 28.7 (24.9) |
| `3:pairs+corrected` | 9.5 (8.9) | 4.7 (4.6) | 4.0 (4.0) | 18.5 (15.6) | 8.0 (7.1) | - | 22.6 (21.5) | 29.9 (29.5) |
| `3:triples` | 8.2 (7.6) | 5.4 (4.3) | - | 9.8 (9.3) | 5.9 (5.6) | - | 20.0 (14.9) | 29.4 (20.0) |
| `3:triples+corrected` | 6.3 (6.2) | 4.0 (4.0) | - | 18.6 (16.3) | 9.2 (8.9) | - | 22.5 (20.5) | 26.5 (22.6) |

At `epsilon = 20 MeV`.

| technique | (4, 8) | (4, 12) | (4, 16) | (8, 8) | (8, 12) | (8, 16) | (12, 8) | (16, 8) |
|---|---|---|---|---|---|---|---|---|
| rank 2, `lambda` | 1.1 (1.1) | 0.3 (0.3) | 0.8 (0.8) | 10.3 (7.0) | 11.1 (5.5) | 6.0 (4.5) | 7.0 (6.6) | 11.5 (8.3) |
| `3:field` | 3.3 (3.3) | 2.1 (2.1) | 1.6 (1.6) | 6.2 (6.0) | 4.1 (3.1) | 1.6 (1.5) | 12.8 (7.9) | 17.2 (9.6) |
| `3:pairs` | 2.6 (2.5) | 1.4 (1.4) | 0.8 (0.8) | 4.5 (3.2) | 2.0 (2.0) | - | 8.0 (6.7) | 13.4 (9.2) |
| `3:triples` | 1.5 (1.3) | 0.9 (0.9) | - | 4.2 (3.8) | 2.5 (2.5) | - | 9.8 (5.3) | 15.7 (7.5) |

Last time of the rule in MeV^-1 and largest growth rate in MeV (estimate from the norm of a random operator, 8 sites only for the rank 3).

| | (4, 8) | (4, 12) | (4, 16) | (8, 8) | (8, 12) | (8, 16) | (12, 8) | (16, 8) |
|---|---|---|---|---|---|---|---|---|
| `T`, rank 2 with `lambda` | 0.91 | 0.99 | 1.0 | 0.18 | 0.265 | 0.29 | 0.72 | 0.43 |
| `T`, `3:field` | 0.425 | 0.795 | 0.89 | 0.41 | 0.25 | 0.395 | 0.15 | 0.1 |
| `T`, `3:pairs` | 0.38 | 0.465 | 0.505 | 0.295 | 0.505 | - | 0.165 | 0.13 |
| growth, rank 2 with `lambda` | 6.0 | 4.9 | 3.2 | 4.7 | 3.5 | 4.1 | 15.6 | 26.1 |
| growth, `3:none` | 0.004 | - | - | 0.004 | - | - | - | - |
| growth, `3:field` | 18.4 | - | - | 14.4 | - | - | 36.4 | 57.3 |
| growth, `3:pairs` | 18.8 | - | - | 15.4 | - | - | 35.6 | 56.9 |

- For 4 nucleons the rank 3 is less accurate than the rank 2 with `lambda` in all boxes (4.4 against 2.2 percent at 10 MeV on 16 sites). The error of the rank 3 decreases with the number of sites.
- For 8 nucleons the rank 3 is more accurate than the rank 2. With `lambda` the error at 10 MeV is 12.1 and 8.3 percent on 8 and 12 sites, where the rank 2 has 21.5 and 25.9 percent. On 16 sites `3:field` has 3.8 percent at 10 MeV and 1.6 percent at 20 MeV, where the rank 2 with `lambda` has 15.7 and 6.0 percent and the divided evolution 7.0 and 2.4 percent. This is the smallest error for 8 nucleons of all techniques.
- For 12 and 16 nucleons on 8 sites the rank 3 is not more accurate than the rank 2 (20.8 and 28.7 percent against 10.4 and 34.2 percent at 10 MeV), and the rule selects times of 0.1 to 0.18 MeV^-1.
- The cumulant of three nucleons reduces the error at 10 MeV in 5 of 6 cases, by at most a factor of 1.5. The corrected correlator of the rank 3 has no common sign of the change.
- The deletion without a replacement has no growing mode, since it is the exact evolution of three nucleons. With the replacement the growth rates are 2 to 3 times those of the rank 2 with `lambda` in the four cases on 8 sites, and `lambda` and the cumulant of three nucleons change them by less than 1 MeV.

**Origin of the growing modes** (4 and 8 nucleons on 8 sites, scratch scripts of the session that are not in the repository, so that these numbers have no data file). With the density multiplied by 0.5 and 0.25 the growth rate of `3:field` for 4 nucleons is 4.1 and 1.2 MeV in place of 18.4 MeV, i.e. it increases about as the square of the density.
The term `C z` consists of the terms in which one index of `Z` is replaced through the density, the terms in which both indices of one nucleon of `Z` are contracted, and a term with the occupations that vanishes for a uniform density. Without the first group the growth rate is 4.2 and 3.5 MeV for 4 and 8 nucleons, and the error of `3:pairs` at 10 MeV changes from 12.6 to 7.5 percent for 4 nucleons and from 12.1 to 35.1 percent for 8 nucleons.
Without `C z` and with the terms of the ranks 2 and 1 the growth rate is 23.1 and 54.8 MeV and the error 28.8 and 84.9 percent. Therefore, no part of the replacement that was tested can be removed without a loss of accuracy in one of the two cases. The peak density of the cases is 0.06 to 0.25 fm^-3 (0.5 to 2 nucleons per site of 8 fm^3), and it does not decrease with the number of sites for 8 nucleons (0.125 and 0.132 fm^-3 on 8 and 12 sites).

**Convergence with the rank 3** (`data/explore_truncation_convergence.csv`, step `2:pairs to 3:pairs`, 8 sites, 10 MeV). The change of the response is 10.2, 30.4, 16.4, and 22.7 percent for 4, 8, 12, and 16 nucleons, and the true error of the rank 3 is 12.6, 12.1, 20.8, and 28.7 percent. The ratio of the error to the change is between 0.4 and 1.3, which is a narrower range than that of the step from the rank 1 to the rank 2 (0.12 to 2.4). The step was not computed on 12 and 16 sites.

**Consequence.** The full rank 3 gives the smallest error for 8 nucleons, and its gain increases with the number of sites, where it is less accurate than the rank 2 for 4 nucleons and for 12 and 16 nucleons on 8 sites. The cases with 12 and 16 nucleons exist only on 8 sites, where the density is 0.19 and 0.25 fm^-3, so that the result for these nuclei in a larger box is not known. The number of coefficients is `N^6` (0.27 GB for one copy of `Z` on 16 sites and 6 GB on 27 sites), which limits the rank 3 in the present form to about 30 sites.

### Decisions for Anthony

- Whether the corrected correlator (A8) is used in the evolution of the probe. It costs nothing, and it does not meet the criteria on the growing modes and on the last time.
- Whether the divided evolution (A1) is pursued for a large nucleus, with the overlap from sampled positions. It fails the criterion on the dependence on `A`.
- Whether a check of the convergence with the rank on a larger lattice is pursued. The full rank 3 exists ("Full rank 3"). The check requires in addition the densities of three nucleons from a sampler of an approximate state for more than 4 nucleons and a form of the rank 3 with less than `N^6` coefficients for more than about 30 sites. On 8 sites the ratio of the error to the change from the rank 2 to the rank 3 is 0.4 to 1.3.
- Whether the full rank 3 is pursued for nuclei with 8 or more nucleons. It gives 3.8 percent at 10 MeV for 8 nucleons on 16 sites with the field alone, it is less accurate than the rank 2 for 4 nucleons, and its growth rates are 2 to 3 times those of the rank 2.
- Whether the work on the closure continues. The best closure for the operators of rank 1 has an error of 0.7 to 7 percent, where no technique of this section is below 9 percent for 8 to 16 nucleons in all cases.

## Speed and memory of the engines on the cubic lattice (2026-12-27)

The items A1 to A5 and B1 to B4 of `SPEED_PLAN.md` were implemented in its order. Every new form was added as an option. The timings were measured in a cloud session with 4 cores and 15 GB with 2 threads. They are
in `data/explore_speed_probe.csv`, `data/explore_speed_sparse.csv`, and `data/explore_speed_sparse_rank2.csv` (`scripts/benchmark_probe.py` and `scripts/benchmark_sparse.py`). `fastmath` is not used, since its gain was below 20 percent for every kernel of the probe (no change of the complete derivative, and 5 to 8 percent for the hopping and `one_from_three`).

### Evolution of the probe

`Probe` has the arguments `engine`, `picture`, `scheme`, and `dtype`, which `NucleusResponse` receives as `options`. The kernels are in `rlm3d/probe_kernels.py`. The following table is for the rank 2 with the field without the correlations of two nucleons.
The memory is the largest one of the evolution without the input, in units of one array of `N^4` elements in `complex128` (0.27 GB at `L = 4` and 3.9 GB at `L = 5`).

| engine, picture, integrator, type | derivative, `L = 4` (s) | step, `L = 4` (s) | arrays | step, `L = 5` (s) |
|---|---|---|---|---|
| numpy, interaction, rk4, complex128 (default) | 2.38 | 12.3 | 13.7 | |
| numba, interaction, rk4, complex128 | 0.42 | 3.9 | 4.3 | |
| numba, direct, rk4, complex128 | 0.55 | 2.4 | 4.2 | |
| numba, direct, ck45, complex128 | 0.54 | 3.0 | 3.2 | |
| numba, interaction, rk4, complex64 | 0.22 | 2.0 | 2.2 | 37 |
| numba, direct, rk4, complex64 | 0.29 | 1.3 | 2.1 | 20 |
| numba, direct, ck45, complex64 | 0.29 | 1.6 | 1.6 | 25 |

With the correlations of two nucleons (`pairs`) the results at `L = 4` are as follows. The kernel of `one_from_three` requires 0.68 s, and the two stored arrays of the numpy form are not required.

| engine, picture, integrator, type | derivative (s) | step (s) | arrays |
|---|---|---|---|
| numpy, interaction, rk4, complex128 (default) | 5.28 | 25.5 | 13.7 |
| numba, interaction, rk4, complex128 | 1.15 | 6.9 | 4.3 |
| numba, direct, rk4, complex128 | 1.25 | 5.0 | 4.2 |
| numba, direct, rk4, complex64 | 0.74 | 3.0 | 2.1 |

The two numpy arrays that are no longer stored are a part of the input and are not contained in the column with the memory. In an earlier run the numpy form required 4.1 s for the derivative and 19.3 s for the step, so that the timings have an uncertainty of up to 30 percent.

**Differences to the present path.**

| test | difference |
|---|---|
| derivative with and without the field, random input, boxes 3x3x3, 2x2x3, and 2x2x2 | below `1e-13` (relative) |
| derivative with the hopping and with `pairs` | below `1e-12` (relative) |
| evolution with 60 steps, 8 sites and the exact state | below `1e-12` |
| correlator of helium-4 at `L = 4`, `q = (0, 1, 1)`, interaction picture, against the stored one | `2.5e-13` of `C(0)` |
| the same in `complex64` | `6.7e-5` of `C(0)` |
| the same, direct form, rk4, at `t` = 0.1, 0.2, 0.3, and 0.4 MeV^-1 | `3.9e-4`, `7.8e-4`, `4.1e-3`, and `1.6e-2` of `C(0)` |
| the same, direct form, ck45 | `3.1e-4`, `8.9e-4`, `3.9e-3`, and `1.6e-2` of `C(0)` |
| direct form, rk4, `complex64` against `complex128` | `1.4e-5` of `C(0)` |

The difference between the direct form and the interaction picture is the error of the step `dt = 0.01` of both forms. At 0.6 MeV^-1 it is `1.4e-2`, and the largest value for all times is `4.6e-2`. The errors of the response of helium-4 at
`T = 0.3 MeV^-1` are 31.7, 12.5, and 2.4 percent for `epsilon` = 5, 10, and 20 MeV for all forms. The complete run with 60 steps requires 260 s for the interaction picture, 173 s for the direct form, and 91 s for the direct form in `complex64`, in comparison with the recorded 772 s for
the default (`data/explore_response_options.csv`).

**Limit of the step.** The direct form raises an error if `dt` is above 2.83 (rk4) or 3.34 (ck45) divided by the largest frequency. The frequency is estimated by twice the bandwidth of `h` plus the largest differences of `V` and of the field, without the exchange terms, so that it is not a strict bound. For
helium-4 at `L = 4` and `a = 2 fm` it is 232 MeV, and the largest step is 0.0122 MeV^-1 for rk4 and 0.0144 for ck45.

**Sizes.** A run with 60 steps at `L = 5` requires about 20 minutes and 8 GB for the direct form in `complex64`, and 2 GB for each expectation value (estimated from the time of one step). In `complex128` four arrays do not fit into 15 GB. The accuracy of `complex64` at `L = 5` was not measured.
For the boxes with 8 or 12 sites the engine numba is not required.

### Separate operators

`SparseOperators` has the arguments `links` and `threads`. The table is for `A` nucleons at one site with weight 5, `a = 4 fm`, `dt = 0.01 MeV^-1`, `delta = 1e-4`, and `floor = 0.1`, for the last of 10 steps (9 steps for `A = 8`).

| `L`, `A` | hash, 1 thread (s) | hash, 4 threads (s) | block, 1 thread (s) | block, 4 threads (s) |
|---|---|---|---|---|
| 2, 4 | 1.95 | 1.16 | 0.42 | 0.38 |
| 3, 4 | 5.2 | 2.9 | 0.91 | 0.68 |
| 2, 8 | 4.7 | 1.65 | 1.20 | 0.49 |

- The links require 83 to 91 percent of the step with the hash table for `A = 4`. The block form decreases their time by a factor of 17 at `L = 2` and of 10 at `L = 3`. The derivative is then the largest part at `L = 2`.
- The two forms agree to `1e-13` for `floor = 0` for every group of links at `L` = 2, 3, and 4, also for products with two legs at both sites of one link.
- The results with 1 and 4 threads are identical. For `A = 4` only one operator is truncated and has most of the products, so that more than 2 threads give no gain.
- With `2 n` in place of `4 n` slots the largest table has half the size, and the time of a step is 0 to 9 percent smaller. The change is kept. The correlator agrees with that of the previous code to `1e-15`.

**Error of the correlator for the two forms of `floor`.** The reference is the state with the same Trotter circuit (`L = 2`, `A = 4`, `a = 4 fm`, `dt = 0.01 MeV^-1`, `delta = 1e-4`, `data/explore_cubic_sparse_links.csv`). The error contains the cutoff `delta` and the removal of the rank 4. The time is that of the complete run.

| source | `floor` | form | error at 0.02 | 0.04 | 0.06 | 0.08 | 0.10 MeV^-1 | time (s) |
|---|---|---|---|---|---|---|---|---|
| one site | 0.3 | hash | 2.9e-03 | 4.9e-03 | 7.7e-03 | 8.5e-03 | 2.0e-03 | 9 |
| one site | 0.3 | block | 8.6e-05 | 1.8e-04 | 6.1e-05 | 1.4e-03 | 1.3e-02 | 2 |
| one site | 0.1 | hash | 6.5e-04 | 1.3e-03 | 1.8e-03 | 3.5e-04 | 9.5e-03 | 16 |
| one site | 0.1 | block | 8.3e-05 | 1.7e-04 | 1.5e-04 | 2.2e-03 | 1.3e-02 | 4 |
| one site | 0.03 | hash | 2.4e-04 | 4.0e-04 | 3.6e-04 | 1.8e-03 | 1.1e-02 | 28 |
| one site | 0.03 | block | 8.3e-05 | 1.5e-04 | 2.7e-04 | 2.3e-03 | 1.2e-02 | 7 |
| one site | 0.01 | hash | 8.8e-05 | 1.7e-04 | 2.8e-04 | 2.1e-03 | 1.2e-02 | 40 |
| one site | 0.01 | block | 8.3e-05 | 1.5e-04 | 2.9e-04 | 2.2e-03 | 1.2e-02 | 10 |
| four sites | 0.3 | hash | 1.2e-05 | 1.4e-04 | 4.0e-04 | 3.4e-04 | 1.6e-03 | 54 |
| four sites | 0.3 | block | 1.4e-06 | 4.7e-05 | 7.6e-05 | 5.7e-04 | 1.4e-03 | 14 |
| four sites | 0.1 | hash | 1.0e-05 | 7.2e-05 | 4.8e-05 | 6.4e-04 | 1.0e-03 | 93 |
| four sites | 0.1 | block | 1.3e-06 | 5.7e-05 | 6.6e-05 | 5.9e-04 | 6.5e-04 | 24 |
| four sites | 0.03 | hash | 2.7e-06 | 5.8e-05 | 5.3e-05 | 6.0e-04 | 7.6e-04 | 142 |
| four sites | 0.03 | block | 1.4e-06 | 5.7e-05 | 7.3e-05 | 6.0e-04 | 6.7e-04 | 41 |
| four sites | 0.01 | hash | 1.4e-06 | 5.7e-05 | 7.5e-05 | 6.3e-04 | 7.1e-04 | 181 |
| four sites | 0.01 | block | 1.4e-06 | 5.7e-05 | 7.3e-05 | 6.0e-04 | 6.7e-04 | 57 |

For nucleons at one site the error of the hash form at early times decreases with `floor` and approaches that of the block form at `floor = 0.01`, where the hash form requires 11 times the time of the block form with `floor = 0.1`. For nucleons at four sites this ratio is 7.5, and the errors of both forms are below 0.005. The block form depends weakly on `floor` for `floor <= 0.1`. Therefore, the
removal of the contributions before the sum was the largest error at early times for the hash form with `floor = 0.1`. The time at which the error is 0.01 or 0.05 is determined by the removed rank and does not improve (0.096 to 0.100 and 0.122 to 0.123 MeV^-1 at `floor = 0.1`). The runs with `floor = 0`
did not end within 250 s.

**Weight 3 at larger `L`** (`A = 4`, block form, up to 0.12 MeV^-1). The difference is that to the dense arrays, and it contains the errors of the Trotter step and of the cutoff.

| `L` | `delta` | `dt` | products | sparse (MB) | dense, one copy (MB) | sparse step (s) | dense step (s) | difference |
|---|---|---|---|---|---|---|---|---|
| 3 | 1e-05 | 0.01 | 46578 | 1.12 | 5 | 0.24 | 0.07 | 1.90e-03 |
| 3 | 1e-05 | 0.005 | 31992 | 0.77 | 5 | 0.16 | 0.07 | 8.97e-04 |
| 3 | 1e-06 | 0.01 | 116171 | 2.79 | 5 | 0.66 | 0.07 | 1.60e-03 |
| 3 | 1e-06 | 0.005 | 95824 | 2.3 | 5 | 0.50 | 0.07 | 5.16e-04 |
| 4 | 1e-05 | 0.01 | 64462 | 1.55 | 63 | 0.29 | 0.65 | 1.86e-03 |
| 4 | 1e-05 | 0.005 | 43877 | 1.05 | 63 | 0.19 | 0.65 | 9.69e-04 |
| 5 | 1e-05 | 0.01 | 70899 | 1.7 | 469 | 0.36 |  |  |
| 5 | 1e-05 | 0.005 | 44822 | 1.08 | 469 | 0.24 |  |  |
| 5 | 1e-06 | 0.01 | 270871 | 6.5 | 469 | 1.36 | 5.77 | 1.55e-03 |
| 5 | 1e-06 | 0.005 | 206465 | 4.96 | 469 | 0.95 | 5.77 | 5.22e-04 |
| 6 | 1e-05 | 0.01 | 72146 | 1.73 | 2419 | 0.36 |  |  |
| 6 | 1e-05 | 0.005 | 45203 | 1.08 | 2419 | 0.24 |  |  |

At `L = 5` the sparse form requires 1.4 s for a step, in comparison with 5.8 s, and 6.5 MB in place of 469 MB for each copy, for `delta = 1e-6`. At `L = 3` the dense arrays are faster. The number of products for `delta = 1e-5` is larger than the 2e4 of the prototype and depends weakly on `L` for `L >= 4`.

### Deviations from `SPEED_PLAN.md`

- The results for the two forms of the links are in a new file with the column `links`, and not in a new column of `data/explore_cubic_sparse.csv`, since this would change the existing file.
- With other options than the defaults `scripts/measure_response.py` appends to files with the additional name `_options`.
- The sum over the first index in `Expectation` is performed in double precision, which changes the default by errors of rounding only. With the defaults, 42 rows of `data/explore_nucleon_number.csv` (`2 x 2 x 2`, 4 nucleons) are reproduced in all digits. The run of helium-4 with `scripts/measure_response.py` and the defaults reproduces the recorded errors in all digits and the stored correlator to `1.7e-13` of `C(0)`.
- Two-register storage for ck45 was not written, since the memory for `L = 5` in `complex64` does not require it.

**Tests.** All 601 tests pass in the cloud session.

### Decisions on the options (Anthony, 2026-12-27)

The defaults in the tables above are those before these decisions.

- The engine numba is the default of `Probe` for 27 or more sites (`engine="auto"`), and numpy is used for smaller systems. The two agree to errors of rounding.
- The block form of the links is the default of `SparseOperators`. The results in `data/explore_cubic_sparse.csv` were computed with the hash form and are reproduced to all digits only with `links="hash"`. New rows are written to `data/explore_cubic_sparse_links.csv`.
- The direct form remains an option at `a = 2 fm`, and the interaction picture is the default.
- `complex64` remains an option and is not used for results at `L >= 5` until its accuracy is measured at this size. The comparison with `complex128` requires more than 15 GB of memory and was not done.

## Truncation techniques with the fast engines (2026-12-29)

The work on speed and memory and the tests of the truncation methods were developed on two branches, and both are merged into `main`. The techniques were written for the form of `Probe` with numpy. They were changed such that they use the kernels, and the equations are the same.

- **Rank 2.** `ClosureProbe` accepts the arguments `engine`, `picture`, `scheme`, and `dtype` of `Probe`, and its additional terms are added to the output of the kernels. `ClassProbe` accepts `engine`. The function `technique` has the argument `options` for them, and `growth_rate` and `generator_matrix` can be used for all forms. The kernels are the default for
  27 or more sites, so that the parts `helium` and `helium-divided` of `scripts/measure_truncation.py` use them. The general contractions of `rlm3d/probe_contraction.py` are not changed, and they limit the options `consistent`, `sign`, `inverse`, `class`, and `crossed` to small boxes.
- **Separate operators.** The fields `transition` and `source` can be used with the block form of the links and with several threads. The densities are computed before the operators are distributed over the threads.
- **Rank 3.** `TripleProbe` has the argument `engine`. The kernels in `rlm3d/probe_kernels.py` compute all terms except for those with `lambda` and with the cumulant of three nucleons, and the evolution requires four arrays of `N^6` elements. They are the default for 8 or more sites (`RANK_3_SITES`).

The times of the rank 3 were measured on Anthony's computer with 4 threads and random densities (`data/explore_speed_rank3.csv`, `python scripts/benchmark_probe.py --rank3`). Each time is the smallest of one or two derivatives or that of one step, so that they are approximate.

| form | sites | derivative, numpy (s) | derivative, numba (s) | step, numpy (s) | step, numba (s) |
|---|---|---|---|---|---|
| `3:none` | 8 | 0.015 | 0.001 | 0.15 | 0.03 |
| `3:none` | 12 | 0.17 | 0.007 | 1.6 | 0.55 |
| `3:field` | 8 | 0.13 | 0.009 | 0.75 | 0.09 |
| `3:field` | 12 | 0.86 | 0.086 | 4.4 | 0.83 |
| `3:field` | 16 | 6.7 | 0.80 | 42.6 | 4.6 |
| `3:pairs` | 8 | 0.62 | 0.45 | 2.7 | 2.0 |
| `3:pairs` | 12 | 4.4 | 3.1 | 13.5 | 9.7 |

The time of a step with the field decreases by a factor of 5 to 9. With `lambda` it decreases only by a factor of 1.3 to 1.4, since the general contractions require most of the time.

**Checks.**

- The derivatives of both engines agree to `1e-12` for the rank 3 with every set of densities, for `ClosureProbe` with every additional term, and for `ClassProbe`. The rank 3 with the kernels was also compared with the general contractions and with the exact evolution of three nucleons.
- For 4 and 8 nucleons on 8 sites the rows of `data/explore_truncation.csv` are reproduced in all digits with the kernels. These are `2:pairs`, `2:pairs+divided`, and `3:field` for both, and `3:pairs`, `2:pairs+consistent`, and `2:pairs+sign` for 4 nucleons.
- For helium-4 at `L = 4` the correlators of `2:pairs` and `2:pairs+divided` up to 0.2 MeV^-1 agree with the stored ones to `2e-6` and `3e-6` of `C(0)`. The difference is present at the time zero and is caused by the state of the nucleus, which was computed again on another computer. For the same state the two engines agree to errors of rounding.

**Rows of the damping that are not reproduced.** The rows of `2:pairs+damped` are not reproduced by the present code, and the code of the branch before the merge gives the same values as the present one. The damping is proportional to the growth rate. The recorded rows contain the rate from the Arnoldi vectors (5.96 and 4.73 MeV for 4 and 8 nucleons on 8 sites),
and the present code uses the estimate from the norm of a random operator (5.09 and 4.11 MeV). For the damping with twice the rate the error at 10 MeV is 7.5 in place of 8.0 percent for 4 nucleons and 24.6 in place of 25.1 percent for 8 nucleons. The recorded rows are kept.

## Inelastic scattering of two deuterons (2026-12-29)

Anthony asked for inelastic amplitudes of two deuterons from the operator propagation with every truncation of the weight that was developed, including the separately evolved operators `c(t)`, with RESOS and with packets. The plan is `DD_SCATTERING_PLAN.md`. The branch `dd-inelastic-scattering` contains the interfaces (`rlm3d/dd_channels.py`, `dd_exact.py`, `dd_truncated.py`, and `dd_amplitudes.py`), the tests, and three
checks of the formulas in `reports/dd_inelastic/`. The work is done in a cloud session.

**Decisions (Anthony).** The breakup for `S = 2` is computed first and the rearrangement into a triton and a proton for `S = 0` second. The packets give `S_fi(E)`, and the probability of the channel is a check. Local pairs and full deuterons are both tested as sources. All stages are carried out, and no result of a diagnostic ends the work.

**Results of the checks.**

- The triton on the lattice has the energy -8.48 MeV for `D/a^6` = 7.0, 17.1, 27.8, and 49.4 MeV at `a` = 4, 3, 2.5, and 2 fm (`L = 5`, with the deuteron at -2.2246 MeV on the infinite lattice). The Hamiltonian agrees with that of `rlm3d/cubic.py` to `1e-8` MeV. The kinetic mass of the triton is 9.2, 5.0, 3.4, and 1.9 times `3m`, which is an artifact of the lattice.
- The formula for `S_fi(E)` from packets agrees with a known S matrix of two channels within `4e-4`.
- For two deuterons without an interaction the packets give `S = 1` only after a time of 2.5 to 4 times `r_0/v`, which is 0.5 to 6 MeV^-1 for the cases that were computed, and only in boxes of about 48 fm. For `L = 6` the values are 1.1 to 1.6. The truncations are accurate up to 0.1 to 0.4 MeV^-1. Therefore, the packets are not expected to be accurate with them, and a calibration without an interaction is a part of the plan.
- With a three-body coupling `rlm3d/separate_sparse.py` drops the terms of rank `R + 2` without a record. The stored results do not contain this coupling. The correction is in the plan.

### Choices where the plan gives no rule

- **Three-body coupling.** In the boxes (`a = 3 fm`, `L = 2`), (`a = 2 fm`, `L = 2`), and (`a = 2 fm`, `L = 3`) the triton stays below -8.48 MeV for every repulsive `D`. The `D` of the next larger box is used there.
- **Interpolation of RESOS.** The degree 0, which uses the nearest shell alone, is added to the degrees 1 to 3. Shells that are closer than 0.3 of the mean spacing to a used shell are not used.
- **Dispersion of the clusters.** The average over the angles is used. Above its first maximum (3.9, 8.0, 12.4, and 21.0 MeV for two deuterons at `a` = 4, 3, 2.5, and 2 fm) no density of states is defined, and the tables contain no amplitude or the entry `closed`.
- **Local pairs.** They contain unbound states of a pair, which give an overlap with `dpn` without an interaction. The known part of this overlap without an exchange of nucleons is subtracted. The remaining part is a systematic error of this source.
- **Engines.** The pairs for `S = 0` use the Trotter circuit (`rlm3d/pair_sparse.py`), and those for `S = 2` are evolved in continuous time. With the source of two deuterons, the sets of positions of the separate operators are reduced with the cube group and the exchange of equal nucleons,
  and sets with a total weight below `1e-3` of the norm are omitted if there are more than 150 sets. The omitted weight is in the column `omitted`. It causes a relative error of the
  correlators of 0.3 to 0.6 percent at `t = 0` for `S = 2` at `L = 3` and 4, and of 0.04 percent for `S = 0` at `L = 3`. The errors of the separate operators with this source are not smaller than these values.
- **Replacement of Majorana monomials.** The readout is computed from the relative positions of the nucleons (`RelativeReadout` in `rlm3d/dd_truncated.py`). The table of all final states that was used before required most of the time for `L = 3`. The names `majorana-RULE` are therefore also run for `L = 4`, which is not required by the plan.
- **Form `+half` for `S = 0`.** With the source of two deuterons the product of the two bras of the separate operators is averaged over the flips of all spins and all isospins, since the sets of positions are reduced with them on both sides.
- **Late times.** The factor `exp(-epsilon t)` is 0.04 at 0.8 MeV^-1 for `epsilon = 4 MeV`, so that the inelastic probability at a large `T` depends mostly on the correlators at short times. For `S = 2`, `a = 4 fm`, `L = 4`, and the source with two deuterons in the lowest shell, the correlators with `dpn` of `pair:3:second`
  have an error of 6, 33, and 127 percent at 0.2, 0.4, and 0.8 MeV^-1, while the median error of the probability for `epsilon = 4 MeV` is 0.8 and 4.8 percent at 0.2 and 0.4 MeV^-1 and 8.2 percent at the end of the run (0.76 MeV^-1). A small error of the probability at a large `T` does not show that the correlators are accurate up to this time, and `t10` is always given next to it.
- **Time limits.** Each truncation has a limit between 1 and 15 minutes, and the correlators are stored up to the last complete step. The column `stopped` contains the limit that was reached. The pair operators for `S = 2` and `L = 4` were first run with 150 seconds, in which `pair:3` completes no stored step.
  They are run with 900 seconds, which is the limit of the separate operators, and `pair:3:second` at `a = 4 fm` with 2 hours, since one step requires about 8 seconds for each of the 9 initial states. This exception has to be considered in the comparison of the costs.
  For `S = 0` and `L = 4` with two deuterons, the limit is divided among the sets of positions, and 900 seconds were not sufficient for the first stored step of any separate operator. The weight 1 is run with 1 hour and `separate:3:separate` at `a = 4 fm` with 2 hours.
  In the same box the replaced Majorana monomials end at the memory limit of 5 GB before the first stored step.
- **Memory limit.** Each run is limited to 5 GB (`--memory`), with the same effect as the limit of the time.
- **Form `+half`.** It is not available for the Majorana propagation, and for the pair operators only the final states of two deuterons are available.
- **Shells for `S = 0`, `L = 6`.** The exact correlators contain 14 of the 20 shells of each channel (files with the ending `_n14`). The omitted part of the norm of the packets is at most 2 percent at 1 MeV and 4 percent at 3 MeV.

### Diagnostic 1, `S = 2` with the exact correlators

The exact correlators were computed for `a` = 2, 2.5, 3, and 4 fm and `L` = 3 to 6 (`data/explore_dd_inelastic_exact_S2_*`), and both estimators are in `data/explore_dd_inelastic_window.csv`. The breakup begins at 2.22 MeV, so that `|S| = 1` is required at `E = 1 MeV`.

`|S|` from packets with the complete window and without the division by `S_free`. The last column is `|S_free|` for `L = 6`, which is 1 for packets that are localized within the box.

| `a` (fm) | `E` (MeV) | `L = 5` | `L = 6` | `L = 6`, `T = 0.4` | `L = 6`, `T = 1` | `S_free` |
|---|---|---|---|---|---|---|
| 4 | 1 | 0.99 | 0.76 | 0.08 | 0.25 | 0.98 |
| 4 | 3 | 0.51 | 0.45 | 0.05 | 0.20 | 0.63 |
| 3 | 1 | 0.82 | 0.88 | 0.11 | 0.36 | 1.00 |
| 3 | 3 | 1.44 | 0.61 | 0.24 | 0.57 | 0.96 |
| 3 | 5 | 0.54 | 0.71 | 0.21 | 0.60 | 0.97 |
| 2.5 | 1 | 0.52 | 0.74 | 0.16 | 0.44 | 0.82 |
| 2.5 | 3 | 1.95 | 0.93 | 0.47 | 0.93 | 1.02 |
| 2.5 | 5 | 0.57 | 0.62 | 0.43 | | 1.01 |
| 2 | 1 | 0.17 | 0.49 | 0.15 | 0.33 | 0.64 |
| 2 | 3 | 0.71 | 0.76 | 0.43 | 0.77 | 1.02 |
| 2 | 5 | 0.87 | 0.76 | 0.67 | | 0.96 |

`|S|` from RESOS with the degree 0 at `epsilon = 2 MeV`, `L = 6`, and the complete correlator, with the probability of the breakup from the sum over the states `dpn`.

| `a` (fm) | `E = 1` | `E = 3` | `E = 5` | breakup, `E = 3` |
|---|---|---|---|---|
| 4 | 2.75 | 1.26 | 0.58 | 0.43 |
| 3 | 2.87 | 2.39 | 1.20 | 0.60 |
| 2.5 | 10.4 | 2.99 | 2.12 | 0.77 |
| 2 | 9.00 | 1.78 | 2.36 | 0.50 |

- For `L = 6` and `a` = 3, 2.5, and 2 fm the values were first computed with 10 of the 20 shells and then with all of them (files with the ending `_n20`), since the packets omitted up to 16 percent of their norm at 3 and 5 MeV. The change of `|S|` with the complete window is at most 0.02 up to 5 MeV. The older files are kept.
- **Neither estimator gives an inelasticity with a controlled error in these boxes.** Below the breakup the packets give 0.49 to 0.88 for `L = 6` in place of 1. The value 0.99 at `a = 4 fm` and `L = 5` changes to 0.76 at `L = 6` and is not a converged result. At `a` = 3, 2.5, and 2 fm the values at 1 MeV approach 1 as `L` is increased.
- With RESOS `|S|` is above 1 in most cases, so that `1 - |S|^2` is negative. The value of `|S|` and that of the sum over `dpn` do not satisfy the unitarity relation. At `E = 3 MeV` and `epsilon = 2 MeV` the breakup changes from 0.43 to 3.7 at `a = 4 fm` between the degrees 0 and 3 of the interpolation. A part of this violation is caused by the evaluation of the amplitude and not by the box (corrected on 2026-12-31, "Larger boxes for two deuterons").
- If the correlators are cut at 0.4 MeV^-1, the packets have not completed the scattering and `|S|` is between 0.05 and 0.67 in all cases of the table. The change of RESOS due to the cut is smaller for larger `epsilon`.
- Therefore, the truncations are compared with the exact amplitudes in the same box and at the same time, and these amplitudes are not physical probabilities of the breakup.

### Diagnostic 2, `S = 0` with the exact correlators

The exact correlators were computed for the same values of `a` and `L` (`data/explore_dd_inelastic_exact_S0_*`). Below the breakup at 2.22 MeV the channels `dd` and `tp` are the only open channels, so that `|S_dd,i|^2 + |S_tp,i|^2 = 1` is required for `i = dd` and `i = tp`.

`|S|^2` from packets at `E = 1 MeV` with the complete window and without the division by `S_free`. The last column is the smallest and the largest `|S_free|` of the three elements.

| `a` (fm) | `L` | `dd -> dd` | `dd -> tp` | `tp -> tp` | sum for `dd` | sum for `tp` | `S_free` |
|---|---|---|---|---|---|---|---|
| 4 | 5 | 0.48 | 0.06 | 0.45 | 0.54 | 0.52 | |
| 4 | 6 | 0.15 | 0.25 | 1.29 | 0.40 | 1.54 | 0.98, 1.01 |
| 3 | 5 | 0.42 | 0.49 | 0.66 | 0.91 | 1.14 | |
| 3 | 6 | 0.45 | 0.09 | 0.47 | 0.55 | 0.56 | 1.00, 1.20 |
| 2.5 | 5 | 0.13 | 0.27 | 0.65 | 0.39 | 0.92 | |
| 2.5 | 6 | 0.48 | 0.11 | 0.41 | 0.59 | 0.51 | 0.82, 1.00 |
| 2 | 5 | 0.04 | 0.05 | 0.01 | 0.09 | 0.06 | |
| 2 | 6 | 0.05 | 0.35 | 0.48 | 0.41 | 0.84 | 0.45, 0.94 |

RESOS with the degree 0 at `E = 1 MeV`, `epsilon = 2 MeV`, and `L = 6`.

| `a` (fm) | `S_dd,dd` | `S_dd,tp` | `S_tp,dd` | `S_tp,tp` |
|---|---|---|---|---|
| 4 | 5.07 | 2.27 | 2.29 | 4.03 |
| 3 | 3.90 | 1.57 | 1.55 | 2.94 |
| 2.5 | 6.30 | 1.52 | 1.33 | 3.34 |
| 2 | 8.47 | 0.12 | 2.07 | 3.57 |

- **Neither estimator satisfies the unitarity below the breakup.** With the packets the sums for `L = 6` are 0.40 to 0.59 for `dd` and 0.51 to 1.54 for `tp`. With RESOS every element of the table except one is above 1.
- **The probability of `dd -> tp` is not converged in `L`.** Between `L = 5` and `L = 6` it changes from 0.06 to 0.25 at `a = 4 fm`, from 0.49 to 0.09 at 3 fm, from 0.27 to 0.11 at 2.5 fm, and from 0.05 to 0.35 at 2 fm. The sums 0.91 and 1.14 at `a = 3 fm` and `L = 5` are not a converged result, since they decrease to 0.55 and 0.56 for `L = 6`.
- Without an interaction the packets for `L = 6` give 0.82 to 1.20 at `a` = 4, 3, and 2.5 fm. Therefore, the violation of the unitarity at these values of `a` is caused mostly by the interaction in the box and not by the packets. At `a = 2 fm` the packets are not accurate (0.45 to 0.94).
- **Symmetry.** The packets give the same `|S|` for `dd -> tp` and `tp -> dd` within 0.001. This tests the correlators and not the estimator. With RESOS and the degree 0 the two elements at `E = 1 MeV` agree within 2 percent at `a` = 4 and 3 fm and within 15 percent at 2.5 fm, and they differ by a factor of 17 at 2 fm. For the other energies and degrees they differ by factors of up to 34.
- As for `S = 2`, the truncations are compared with the exact amplitudes in the same box and at the same time, and these amplitudes are not physical probabilities of the rearrangement.

### Truncations for `S = 2` and `S = 0` (stages 2, 4, and 5)

All names of `TRUNCATIONS` and `HALF` were run for both sources and both spins at `a` = 4, 3, and 2 fm and `L` = 2 and 3, and all names without `+half` at `L = 4`. The tables are `data/explore_dd_inelastic_error.csv`, `_amplitudes.csv`, `_summary.csv`, `_comparison.csv`, and `_conclusion.csv`, and the note is `writeup/dd_inelastic_note.tex`.
Each entry of the following tables contains the smallest `epsilon` in MeV and the largest time in MeV^-1 for this `epsilon` at which the inelastic probability from RESOS has an error below 20 percent relative to the exact one in the same box. The criterion is satisfied for all energies and at all shorter times of the table (0.1, 0.2, and 0.4 MeV^-1), and the form `zero` has an error of at least 20 percent.
A star denotes the last time of the run, which is a limit of the cost. The word none denotes that there is no such time, and an empty entry denotes a run that is too short for the estimator (fewer than three stored times after `t = 0`). `majorana:6` and `majorana:8` have no run that is long enough. The values for each `epsilon` with `t10` and the error of the form `zero` are in `data/explore_dd_inelastic_conclusion.csv`.

`S = 2`, breakup, source `local`.

| truncation | 4 fm, `L = 3` | 4 fm, `L = 4` | 3 fm, `L = 3` | 3 fm, `L = 4` | 2 fm, `L = 3` | 2 fm, `L = 4` |
|---|---|---|---|---|---|---|
| `majorana-first:4` | 2: 0.1 | 2: 0.2 | none | none | none | none |
| `majorana-first:6` | 2: 0.12* |  | 2: 0.06* |  | 2: 0.025* |  |
| `majorana-mean:4` | 2: 0.1 | 2: 0.2 | none | none | none | none |
| `majorana-mean:6` | 2: 0.1 | 4: 0.12* | 20: 0.09* |  | none |  |
| `majorana-merge:4` | 2: 0.16* |  | 2: 0.08* |  | 2: 0.035* |  |
| `majorana-merge:6` | 2: 0.1* |  | 2: 0.05* |  | 2: 0.02* |  |
| `majorana-rotated:4` | 2: 0.1 | 2: 0.2 | none | none | none | none |
| `majorana-rotated:6` | 2: 0.1 | 4: 0.12* | 20: 0.09* |  | none |  |
| `majorana:4` | none |  | none |  | none |  |
| `pair:2:both` | 2: 0.4 | 2: 1* | 2: 0.2 | 2: 0.2 | 2: 0.1 | 2: 0.1 |
| `pair:2:none` | 2: 0.2 | 2: 1* | 10: 0.2 | 2: 0.2 | none | 10: 0.1 |
| `pair:2:second` | 2: 0.2 | 2: 1* | 2: 0.2 | 2: 0.2 | 20: 0.1 | 2: 0.1 |
| `pair:3:both` | 2: 1* |  | 2: 0.4 |  | 2: 0.2 |  |
| `pair:3:none` | 2: 1* | 2: 0.2* | 2: 0.4 | 2: 0.1* | 2: 0.1 | 2: 0.05* |
| `pair:3:second` | 2: 1* | 2: 0.84* | 2: 0.4 |  | 2: 0.2 |  |
| `separate:1:separate` | 2: 0.1 | 2: 0.2 | none | none | none | none |
| `separate:1:source` | none | 4: 0.1 | none | none | none | none |
| `separate:1:transition` | none | 4: 0.1 | none | none | none | none |
| `separate:1:vacuum` | none | none | none | none | none | none |
| `separate:3:separate` | 2: 0.3* | 4: 0.12* | 2: 0.14* | 2: 0.06* | 2: 0.07* | 2: 0.03* |
| `separate:3:separate+half` | 2: 0.18* |  | 2: 0.08* |  | 2: 0.035* |  |
| `separate:3:source` | 2: 0.2 | 4: 0.12* | 2: 0.15* | 2: 0.08* | 2: 0.07* | 2: 0.03* |
| `separate:3:transition` | 2: 0.32* | 4: 0.12* | 2: 0.15* | 2: 0.08* | 2: 0.07* | 2: 0.03* |
| `separate:3:vacuum` | 2: 0.44* | 2: 0.16* | 2: 0.21* | 2: 0.1* | 2: 0.1* | 2: 0.04* |
| `separate:5:separate` | 2: 0.1* |  | 2: 0.05* |  | 2: 0.025* |  |
| `separate:5:separate+half` | 2: 0.08* |  | 2: 0.04* |  | 2: 0.015* |  |
| `separate:5:source` | 2: 0.1* |  | 2: 0.05* |  | 2: 0.02* |  |
| `separate:5:transition` | 2: 0.08* |  | 2: 0.05* |  | 2: 0.02* |  |
| `separate:5:transition+half` | 2: 0.08* |  | 2: 0.04* |  | 2: 0.015* |  |
| `separate:5:vacuum` | 2: 0.1* |  | 2: 0.05* |  | 2: 0.025* |  |

`S = 2`, breakup, source `deuteron`.

| truncation | 4 fm, `L = 3` | 4 fm, `L = 4` | 3 fm, `L = 3` | 3 fm, `L = 4` | 2 fm, `L = 3` | 2 fm, `L = 4` |
|---|---|---|---|---|---|---|
| `majorana-first:4` | 2: 0.08* |  |  |  |  |  |
| `majorana-mean:4` | 2: 0.08* |  |  |  |  |  |
| `majorana-rotated:4` | 2: 0.08* |  |  |  |  |  |
| `pair:2:both` | 2: 0.4 | 2: 0.2 | 2: 0.2 | 2: 0.2 | none | 2: 0.1 |
| `pair:2:none` | 2: 0.2 | 2: 0.2 | 2: 0.2 | 2: 0.2 | none | 4: 0.1 |
| `pair:2:second` | 2: 0.4 | 2: 0.4 | 2: 0.2 | 2: 0.4 | 4: 0.1 | 2: 0.1 |
| `pair:3:both` | 2: 0.2 |  | 2: 0.2 |  | 4: 0.1 |  |
| `pair:3:none` | 2: 0.2 | 2: 0.2* | 2: 0.2 | 2: 0.08* | 4: 0.1 | 4: 0.04* |
| `pair:3:second` | 2: 1* | 2: 0.76* | 2: 0.2 |  | 4: 0.1 |  |
| `separate:1:separate` | 2: 0.1 | 2: 0.1 | 2: 0.1 |  | none |  |
| `separate:1:source` | 2: 0.2 | 2: 0.1 | 2: 0.1 |  | none |  |
| `separate:1:transition` | 2: 0.2 | 2: 0.1 | 2: 0.1 |  | none |  |
| `separate:1:vacuum` | none | none | none |  | none |  |
| `separate:3:separate` | 2: 0.14* |  | 2: 0.06* |  | 10: 0.025* |  |
| `separate:3:separate+half` | 2: 0.18* |  | 2: 0.08* |  | 4: 0.035* |  |
| `separate:3:source` | 2: 0.14* |  | 2: 0.06* |  | 10: 0.025* |  |
| `separate:3:transition` | 2: 0.14* |  | 2: 0.06* |  | 10: 0.025* |  |
| `separate:3:vacuum` | 2: 0.2* |  | 2: 0.08* |  | 4: 0.035* |  |
| `separate:5:separate` | 2: 0.06* |  |  |  |  |  |
| `separate:5:separate+half` | 2: 0.08* |  | 4: 0.04* |  | 10: 0.02* |  |
| `separate:5:transition` | 2: 0.06* |  |  |  |  |  |
| `separate:5:transition+half` | 2: 0.08* |  | 4: 0.04* |  | 10: 0.02* |  |
| `separate:5:vacuum` | 2: 0.06* |  | 4: 0.03* |  |  |  |

`S = 0`, `dd -> tp`, source `local`.

| truncation | 4 fm, `L = 3` | 4 fm, `L = 4` | 3 fm, `L = 3` | 3 fm, `L = 4` | 2 fm, `L = 3` | 2 fm, `L = 4` |
|---|---|---|---|---|---|---|
| `majorana-first:4` | 2: 0.32* | 2: 0.1 | none | 2: 0.06* | none | 4: 0.03* |
| `majorana-first:6` | 2: 0.1* |  | 4: 0.05* |  | 4: 0.025* |  |
| `majorana-mean:4` | 2: 0.32* | 2: 0.1 | none | 2: 0.06* | none | 4: 0.03* |
| `majorana-mean:6` | 2: 0.2* |  | none | 2: 0.06* | 4: 0.03* |  |
| `majorana-merge:4` | 2: 0.12* |  | 2: 0.06* |  | 4: 0.03* |  |
| `majorana-merge:6` | 2: 0.08* |  | 4: 0.05* |  | 10: 0.02* |  |
| `majorana-rotated:4` | 2: 0.32* | 2: 0.1 | none | 2: 0.06* | none | 4: 0.03* |
| `majorana-rotated:6` | 2: 0.18* |  | none |  | 4: 0.03* |  |
| `majorana:4` | 2: 0.06* |  |  |  |  |  |
| `pair:2:both` | 2: 0.1 | 2: 0.96* | none | none | none | none |
| `pair:2:none` | 2: 0.1 | 2: 0.1 | 2: 0.1 | 2: 0.1 | none | none |
| `pair:2:second` | 2: 0.1 | 2: 0.1 | 2: 0.1 | 2: 0.1 | none | none |
| `pair:3:both` | 2: 0.12* | 2: 0.12* | 2: 0.06* | 2: 0.06* | 4: 0.03* | 4: 0.03* |
| `pair:3:none` | 2: 0.1 | 2: 0.1 | none | none | none | none |
| `pair:3:second` | 2: 0.14* | 2: 0.12* | 2: 0.07* | 2: 0.08* | 2: 0.035* | 4: 0.04* |
| `separate:1:separate` | 2: 0.2 | 2: 0.1 | 2: 0.1 | 2: 0.1 | none | none |
| `separate:1:source` | 2: 0.4 | 2: 0.1 | 2: 0.1 | 2: 0.1 | none | none |
| `separate:1:transition` | 2: 0.4 | 2: 0.1 | 2: 0.1 | 2: 0.1 | none | none |
| `separate:1:vacuum` | none | 2: 0.1 | none | none | none | none |
| `separate:3:separate` | 2: 0.12* |  | 2: 0.06* |  | 4: 0.025* |  |
| `separate:3:separate+half` | 2: 0.12* |  | 4: 0.05* |  | 10: 0.02* |  |
| `separate:3:source` | 2: 0.12* |  | 2: 0.06* |  | 4: 0.025* |  |
| `separate:3:transition` | 2: 0.12* |  | 2: 0.06* |  | 4: 0.025* |  |
| `separate:3:vacuum` | none |  | none |  | none |  |
| `separate:5:separate` | 2: 0.06* |  |  |  |  |  |
| `separate:5:separate+half` | 2: 0.06* |  |  |  |  |  |
| `separate:5:source` | 2: 0.06* |  |  |  |  |  |
| `separate:5:transition` |  |  | 4: 0.03* |  |  |  |
| `separate:5:transition+half` | 2: 0.06* |  |  |  |  |  |
| `separate:5:vacuum` | 2: 0.06* |  | 4: 0.03* |  |  |  |

`S = 0`, `dd -> tp`, source `deuteron`.

| truncation | 4 fm, `L = 3` | 4 fm, `L = 4` | 3 fm, `L = 3` | 3 fm, `L = 4` | 2 fm, `L = 3` | 2 fm, `L = 4` |
|---|---|---|---|---|---|---|
| `pair:2:both` | 2: 0.1 | 2: 0.1 | 2: 0.1 | 2: 0.1 | 2: 0.1 | none |
| `pair:2:none` | 2: 0.1 | 2: 0.1 | none | 2: 0.1 | none | none |
| `pair:2:second` | 2: 0.1 | 2: 0.1 | 2: 0.1 | 2: 0.1 | none | none |
| `pair:3:both` | 2: 0.06* |  | 4: 0.03* |  | 10: 0.015* |  |
| `pair:3:none` | 2: 0.12* | 2: 0.12* | 2: 0.06* | 2: 0.06* | 4: 0.025* |  |
| `pair:3:second` | 2: 0.08* |  | 4: 0.04* |  | 10: 0.015* |  |
| `separate:1:separate` | 2: 0.1 | 2: 0.12* | 2: 0.1 |  | none | 4: 0.03* |
| `separate:1:source` | 2: 0.1 | 2: 0.1 | 2: 0.1 |  | none |  |
| `separate:1:transition` | 2: 0.1 | 2: 0.12* | 2: 0.1 |  | none | 4: 0.03* |
| `separate:1:vacuum` | none | 2: 0.1 | none |  | none |  |
| `separate:3:separate` | 2: 0.08* |  | 4: 0.03* |  | 10: 0.015* |  |
| `separate:3:separate+half` | 2: 0.12* |  | 4: 0.04* |  | 10: 0.02* |  |
| `separate:3:source` | 2: 0.08* |  | 4: 0.03* |  | 10: 0.015* |  |
| `separate:3:transition` | 2: 0.08* |  | 4: 0.03* |  |  |  |
| `separate:3:vacuum` | 2: 0.1* |  | none |  | none |  |
| `separate:5:transition+half` | 2: 0.06* |  |  |  |  |  |

- **Required time.** For `L = 4` and `T = 0.4` MeV^-1 the exact probability differs from that without a cut by 3 to 7 percent at `epsilon = 10 MeV` and by 15 to 37 percent at 4 MeV (median over the energies). Therefore, a time of about 0.4 MeV^-1 is required at 10 MeV. A small `epsilon` in the tables with a short time does not give the probability of the box.
- **Breakup.** The most accurate truncation is `pair:3:second`. At `a = 4 fm` its error is below 20 percent for `epsilon` = 2, 4, 10, and 20 MeV up to the end of the runs (0.76 to 1 MeV^-1), for `L` = 3 and 4 and both sources. The correlators have an error of 10 percent at 0.22 to 0.24 MeV^-1. For `L = 4` it requires 2 hours for each source, and `pair:2:second` requires 4 minutes.
- **Dependence on `a`.** For `pair:3:second`, `L = 3`, the source `local`, and `epsilon = 4 MeV` the times are 1, 0.6, and 0.2 MeV^-1 at `a` = 4, 3, and 2 fm. At `a = 2 fm` no truncation reaches 0.4 MeV^-1 at 10 MeV. For `L = 4` and `a` = 3 and 2 fm the runs with this truncation end after two stored steps, and its accuracy at later times is not known.
- **Rearrangement.** At `a` = 3 and 2 fm no truncation has an error below 20 percent beyond 0.1 MeV^-1. At `a = 4 fm` and 10 MeV the separate operators with weight 1 and a field have times of 0.64 to 0.68 MeV^-1 for `L = 4` and the source `local`. Their correlators have an error of 10 percent at 0.04 to 0.08 MeV^-1 and the time for `L = 3` is 0.1 to 0.2 MeV^-1, so that this is likely a cancellation.
- **Separate operators.** With weight 3 and a field the transform errors for `S = 2` and `epsilon = 10 MeV` are 0.1 to 2 percent, and the runs end at 0.025 to 0.32 MeV^-1. The weight 5 ends earlier. The weight 1 is not accurate at `a` = 3 and 2 fm.
- **Majorana monomials.** `majorana:4` is not accurate for `S = 2`. The rules `mean`, `first`, and `rotated` have a time of 0.1 to 0.32 MeV^-1 at `a = 4 fm` with the source `local`. With the source `deuteron` almost no run is long enough for the estimator.
- **Packets.** For `S = 2`, `a = 4 fm`, `L = 4`, and the source `deuteron` the elastic element of `pair:3:second` has an error of 1, 3, and 8 percent at 0.2, 0.4, and 0.76 MeV^-1, where the exact `|S|` is 0.05, 0.11, and 0.21. The scattering of the packets is not completed at these times. For `S = 0` the element `dd -> tp` of `pair:2:second` has an error of 36 to 110 percent in this box.
- **Cutoff.** The runs with the source `local` at `a = 4 fm` were repeated with `delta = 1e-6`. At equal times the correlators change by at most 0.1 percent of the largest one for the separate operators and 0.05 percent for the pairs. For `mean`, `first`, and `rotated` with the length 4 the change is up to 20 percent, so that the results of these rules at `1e-5` contain an error of the cutoff. The runs with `1e-6` end at 0.4 MeV^-1 or earlier.
- **Trotter error.** The exact evolution with the same circuit (`L` = 2 and 3) changes the inelastic probability by at most 1 percent.
- **Corrected memory of the runs.** `Evolution` in `rlm3d/dd_truncated.py` reserved the bras at all times before the first step, which are 4.8 GB for `a = 2 fm`, `L = 4`, and `S = 0`. 43 runs ended at the memory limit without a correlator for this reason. They were repeated after the correction (2026-12-31), which stores only the overlaps with the final states and agrees with the stored correlators within `1e-7`.
- **Longer runs.** The pair operators for `S = 0` and `L = 4` were first run with 105 to 150 seconds. `pair:3` was repeated with 900 seconds at `a` = 4 and 3 fm (files with `T0.8` and `T0.4`), and all pair operators at `a = 2 fm` were run with 900 seconds. They reach 0.01 to 0.2 MeV^-1. The table contains the longest run.
- **Conclusion.** At `a = 4 fm` the breakup probability of the box is obtained with a truncated evolution. This is a test of the truncation and not a physical result, since the exact correlators do not give a physical probability in boxes with `L <= 6` (Diagnostics 1 and 2). Anthony chose larger boxes as the next step (2026-12-31, next section). A faster implementation of the pairs with rank 3 and the cause of the larger errors for `S = 0` are open.

## Larger boxes for two deuterons (2026-12-31 and 2027-01-01)

Anthony asked for larger boxes, in order to determine whether the estimators give a physical probability with exact correlators. The states of the shells have the full symmetry of the cube for `S = 2`. Therefore, `rlm3d/dd_wedge.py` stores only the elements whose second nucleon is in one
of the sets of sites related by this symmetry, which reduces the number of elements by a factor of 15 for `L = 8` and 21 for `L = 12`. It agrees with `rlm3d/dd_exact.py` in small boxes (`tests/test_dd_wedge.py`). One initial state for `L = 12` requires about 12 minutes and 4 GB. The script is `scripts/measure_dd_large.py`, and
the results are in `data/explore_dd_large_*`. The statement that exact correlators are limited to `L <= 6` is not correct.

**RESOS.** With `t(z)` the amplitude at `z = E + i epsilon`, the function `kappa(z) = 1/t(z) - i pi rho(z)` is analytic at the elastic threshold, and it is real for real `z` below the breakup. `S` is computed at the real energy from `S = 1 - 2 pi i rho(E)/(kappa + i pi rho(E))`. In the earlier tables `S` was evaluated with the phase space at the complex energy, where `|S| = 1` is not required.
The momentum of a shell is real and that of `z` is complex. With the nearest shell alone (degree 0) this difference gives `|S|` between 1.09 and 1.35 for `a = 4 fm`. At `E = 0.25 MeV` the values are 1.15, 1.22, and 1.17 for `L` = 8, 10, and 12, so that they do not approach 1. Therefore, the amplitudes are interpolated to the complex momentum of `z`.

`|S|` for `epsilon = 0.5 MeV` and energies below 2.1 MeV, where 1 is required. The ranges contain all energies of `data/explore_dd_large_momentum.csv` up to the energy of the last of the six shells.

| `L a` (fm) | `a` (fm) | `L` | `E` up to (MeV) | degree 1 | degree 2 |
|---|---|---|---|---|---|
| 48 | 4 | 12 | 0.5 | 1.03 to 1.04 | 0.98 to 1.24 |
| 40 | 4 | 10 | 1 | 0.99 to 1.07 | 0.84 to 1.19 |
| 32 | 4 | 8 | 1.25 | 0.75 to 1.14 | 0.91 to 1.73 |
| 30 | 3 | 10 | 2 | 0.93 to 1.09 | 0.94 to 1.20 |
| 30 | 2.5 | 12 | 2 | 0.95 to 1.10 | 0.95 to 1.14 |
| 25 | 2.5 | 10 | 2 | 0.89 to 1.16 | 0.88 to 1.19 |
| 24 | 3 | 8 | 2 | 0.95 to 1.29 | 0.90 to 1.36 |
| 20 | 2.5 | 8 | 2 | 0.97 to 1.47 | 0.86 to 1.26 |
| 20 | 2 | 10 | 2 | 0.86 to 1.44 | 0.86 to 1.27 |
| 16 | 2 | 8 | 2 | 0.97 to 2.42 | 0.89 to 2.16 |

- **The violation of the unitarity depends on the size of the box in fm.** At 20 fm the degree 1 gives 1.33, 1.47, and 1.35 for `a = 2.5 fm` and 1.29, 1.44, and 1.37 for `a = 2 fm` at `E` = 0.25, 0.5, and 0.75 MeV. At 30 fm the spacings 3 and 2.5 fm have the same accuracy, and at 25 fm the largest error is 16 percent.
- The box with 32 fm is an exception. It has an error of 14 and 25 percent at 1 and 1.25 MeV, which are close to the last shells, and its packet gives 1.11 and 1.16 at 0.9 MeV.
- The degree 1 was selected after the comparison with `|S| = 1`, so that the difference from the degree 2 has to be included in the error. The values at the last shell of a set are less accurate. For `epsilon` of 1 and 2 MeV the violation is larger with both degrees, and the extrapolation in `epsilon` from two values does not reduce it.
- `epsilon = 0.5 MeV` requires correlators up to 5 to 10 MeV^-1. All truncated evolutions of the previous section end at 1 MeV^-1 or earlier.

**Packets.** The earlier selection of the packets with `|S_free - 1|` alone also accepts packets that overlap with the outgoing packet at `t = 0`. The part `separated` of the script requires in addition a small integral before `t = 0` and a small dependence on the window. `|S|` for `L = 12`, where the two values are those for the windows 1 and 1.25, is given for the energies with `|S_free - 1| < 0.08`.

| `a` (fm) | packet (MeV) | `E` (MeV) | `\|S\|` |
|---|---|---|---|
| 4 | 2 | 1.2, 1.4, 1.6 | 0.98/0.98, 1.00/0.98, 1.03/1.01 |
| 3 | 3 | 1.8, 2.1, 2.4, 3.0, 3.6 | 0.91/0.92, 0.92/0.92, 0.92/0.91, 0.95/0.93, 0.97/0.98 |
| 3 | 5 | 3.0, 3.5 | 0.99/0.98, 1.05/1.01 |
| 2.5 | 3 | 3.6, 3.9, 4.2 | 1.00/0.97, 1.00/0.97, 0.99/0.98 |
| 2.5 | 5 | 3, 4, 5, 6 | 0.89/0.91, 0.91/0.90, 0.94/0.92, 0.97/0.98 |
| 2 | 5 | 6.5, 7 | 1.00/0.97, 0.99/0.97 |
| 2 | 10 | 6, 7, 8, 9, 10, 11 | 0.87/0.89, 0.89/0.88, 0.91/0.88, 0.94/0.91, 0.95/0.95, 0.95/0.97 |

- Below the breakup `|S|` is 0.91 to 1.03 in place of 1, where the earlier boxes gave 0.49 to 0.88. At `a = 3 fm` the value 0.92 at 2.1 MeV corresponds to a loss of 0.16 of the probability at an energy without an open inelastic channel.
- Two packets in the same box differ by up to about 0.1 in `|S|` at the same energy. `L = 10` and `L = 12` agree within about 0.05 for the same packet.
- For most packets with `a` of 3, 2.5, and 2 fm `|S|` increases with the energy, and it has no visible change at the breakup (`figures/dd_large_packets.pdf`). Therefore, a part of the difference from 1 is likely an error of the packets and not a probability of the breakup.
- At `a = 4 fm` `|S|` decreases to 0.53 to 0.56 at 2.8 MeV, but `|S_free|` decreases to about 0.6 at this energy. Therefore, this is not evidence for the breakup.

**`S = 0`.** The states of the shells of `dd` and `tp` have the full symmetry of the cube also for `S = 0`. The components with equal spins are given by the component `A` with the spins up, down, up, and down, since `B = C = -(A - P A)/2` with `P` the exchange of the protons. Therefore, `rlm3d/dd_wedge_singlet.py` stores only `A`
(`tests/test_dd_wedge_singlet.py`). For `L = 10` one initial state requires 9 to 12 minutes with 3 threads. With the two channels `dd` and `tp` the function `kappa(z) = t(z)^-1 - i pi rho(z)` is a matrix, and the sum of `|S_fi|^2` over the final channels `f` has to be 1 below the breakup for both initial channels (`scripts/measure_dd_singlet.py`, `data/explore_dd_singlet_*`).

RESOS with `epsilon = 0.5 MeV` and the degree 1. The sums are those for the initial states `dd` and `tp`, and the last columns are the probability of `dd -> tp`.

| `L a` (fm) | `a` (fm) | `L` | sum `dd`, 0.25 to 1 MeV | sum `tp`, 0.25 to 1 MeV | 0.25 | 0.5 | 0.75 | 1 MeV |
|---|---|---|---|---|---|---|---|---|
| 32 | 4 | 8 | 1.45 to 4.31 | 1.83 to 3.03 | 0.20 | 0.68 | 1.87 | 2.21 |
| 30 | 3 | 10 | 1.08 to 1.32 | 0.89 to 1.13 | 0.46 | 0.50 | 0.73 | 0.87 |
| 25 | 2.5 | 10 | 1.15 to 1.44 | 1.77 to 2.52 | 0.36 | 0.57 | 0.69 | 0.87 |
| 24 | 3 | 8 | 1.23 to 1.88 | 1.34 to 2.20 | 0.36 | 0.52 | 0.78 | 1.33 |
| 24 | 4 | 6 | 1.49 to 2.25 | 1.29 to 1.54 | 0.18 | 0.28 | 0.51 | 0.52 |

Packets, for the energies from 1.8 to 2.1 MeV and the windows 1 and 1.25. `early` is the part of the integral at `t < 0` without an interaction, for `dd` and `tp`.

| `a` (fm) | `L` | packet (MeV) | sum `dd` | sum `tp` | probability of `dd -> tp` | `early` |
|---|---|---|---|---|---|---|
| 3 | 8 | 1.5 | 1.00 to 1.77 | 0.68 to 0.84 | 0.56 to 0.58 | 0.11, 0.27 |
| 3 | 8 | 3 | 0.79 to 1.18 | 1.44 to 1.63 | 0.55 to 0.59 | 0.34, 0.10 |
| 3 | 10 | 1.5 | 0.90 to 1.38 | 1.13 to 1.50 | 0.80 to 0.95 | 0.25, 0.12 |
| 3 | 10 | 3 | 0.86 to 0.88 | 1.40 to 1.54 | 0.79 to 0.86 | 0.13, 0.06 |
| 2.5 | 10 | 1.5 | 1.13 to 1.72 | 0.69 to 0.93 | 0.39 to 0.46 | 0.10, 0.34 |
| 2.5 | 10 | 3 | 0.85 to 1.32 | 1.10 to 1.41 | 0.29 to 0.40 | 0.32, 0.14 |

- **The unitarity is not satisfied for `S = 0` within 10 percent in any box.** The smallest violation is that of RESOS at 30 fm up to 1 MeV, with at most 32 percent. Above 1.25 MeV the sums of RESOS are 0.7 to 7.6 in all boxes. `epsilon` of 1 and 2 MeV is less accurate in most cases. For the same size of 24 fm or 30 to 32 fm the violation is different for 4 and 3 fm, in contrast to `S = 2`.
- RESOS gives the same probability of `dd -> tp` at 3 and 2.5 fm within about 0.1 for 0.25 to 0.75 MeV. This is not confirmed by the packets. At 2.5 fm the packets give 0.37 to 0.41 at 0.9 and 1.05 MeV, where RESOS gives 0.87 at 1 MeV.
- The packets give 0.79 to 0.95 at 3 fm and `L = 10` and 0.29 to 0.46 at 2.5 fm and `L = 10` for 1.8 to 2.1 MeV, so that no value of the probability is determined. In each packet run `early` is between 0.1 and 0.34 for at least one channel. Therefore, the initial packets are not completely separated, and boxes larger than 30 fm are required for them.
- **The kinetic energy of the triton depends strongly on the spacing.** The energy `E_t(K) - E_t(0)` is smaller than that of the stencil for the mass `3 m` by a factor of about 8.3, 4.7, and 3.5 at `a` = 4, 3, and 2.5 fm, and it does not depend on the box (from the energies of the shells of `tp`). Therefore, the relative momentum and the density of states of `tp` at a given energy are not those of the continuum, and a physical probability of `dd -> tp` cannot be
  obtained at these spacings also if the unitarity is satisfied. This also applies to the results for `dd -> tp` of the previous section at 4 and 3 fm.

**Truncation in larger boxes.** The pair operators with the rank 2 were compared with the exact correlators for `L` of 4, 6, and 8 (`rlm3d/pair_large.py` and `scripts/measure_dd_pair_large.py`, `data/explore_dd_pair_large.csv`). One step requires `N^2` operations for each distance of the pairs, and the rank 3 was not run in these boxes.
The table contains the largest relative error in percent of the inelastic probability of the box and of the elastic amplitude up to the time `T`, for `pair:2:second` and the second and third shells as the initial states.

| `a` (fm) | `T` (MeV^-1) | `epsilon` (MeV) | probability, `L` = 4, 6, 8 | elastic amplitude, `L` = 4, 6, 8 |
|---|---|---|---|---|
| 4 | 0.6 | 1 to 4 | 21, 23, 28 | 35, 25, 28 |
| 4 | 0.6 | 10 | 39, 54, 59 | 27, 25, 29 |
| 3 | 0.6 | 1 to 4 | 46, 16, 12 | 54, 32, 37 |
| 3 | 0.6 | 10 | 30, 40, 46 | 38, 30, 36 |
| 2 | 0.4 | 1 to 4 | 40, 29, 20 | 113, 51, 54 |
| 2 | 0.4 | 10 | 39, 41, 43 | 42, 37, 45 |

- The error of the probability decreases with the size of the box for `epsilon` of 1 to 4 MeV at `a` of 3 and 2 fm, and it increases for 10 MeV. The error of the elastic amplitude does not decrease between `L = 6` and `L = 8`. Therefore, the smaller error of the probability is not evidence that the correlators are more accurate.
- The mean field of both pairs and the evolution without a field have errors of up to several 100 percent and about 100 percent.
- The times of this comparison are 0.4 to 2 MeV^-1. The estimator that satisfies the unitarity requires `epsilon = 0.5 MeV` and 5 to 10 MeV^-1. Therefore, the truncation with the rank 2 does not give a physical amplitude in the larger boxes.

**Conclusion.** Both estimators approach the unitarity below the breakup as the box is increased, which was not observed for `L <= 6`. The probability of the breakup is at most about 0.25 up to 9 MeV according to the packets. The error of this number, about 0.1 to 0.2, is as large as the number, so that it is an upper limit and not a measurement.
For `S = 0` no probability of `dd -> tp` is determined, and the kinetic energy of the triton has to be corrected by a smaller spacing or another form of the three-body interaction before larger boxes are useful.
RESOS gives no result above the breakup for `S = 2` in these boxes, since the energies of the shells are more widely separated than `epsilon = 0.5 MeV`. The truncations of the previous section were compared with the probability in boxes of at most 16 fm, which is well defined but is not the physical probability.

## Closures with the metric of the nucleus (2026-12-29)

Anthony decided on 2026-12-29 that the projection with the metric of the nucleus is tested as a truncated evolution of the operator. This replaces the decision of 2026-12-27, which set it aside for another project. The directions are in `CLOSURE_PLAN.md`, and the work was done in a cloud session on the branch `metric-projection-closure`. The code is `rlm3d/probe_projection.py` and `rlm3d/projected_alpha.py` (helium-4 with operators of momentum `q`), the tests are
`tests/test_probe_projection.py` and `tests/test_closure_relations.py`, the scripts are `scripts/measure_projection.py` and `scripts/plot_closure.py`, and the note is `writeup/closure_note.tex`. The data are `data/explore_closure.csv`, `data/explore_closure_noise.csv`, `data/explore_closure_helium.csv`, and `data/explore_closure_helium_*.npz`.

### Part 1. Projection as an evolution of the operator

**Result.** The projection reduces the error in all cases. For the exact state of 8 to 16 nucleons the error at 10 MeV is 1.7 to 7.0 percent for `P1` and 0.7 to 3.5 percent for `P2n`, where the rank 2 with `lambda` has 10.4 to 34.2 percent. For an approximate state the state limits the error and not the set of operators. Criterion 3 of `TRUNCATION_PLAN.md` is not met by any set, and the other criteria are met in the small boxes. The selection of a method is a decision for Anthony.

Errors at 10 MeV in percent, with the generator `hamiltonian` and the last time 1.5 MeV^-1 (`python scripts/measure_projection.py criteria`).

| set | (4, 8) | (4, 12) | (8, 8) | (8, 12) | (12, 8) | (16, 8) | (16, 8), approximate state |
|---|---|---|---|---|---|---|---|
| rank 2, `lambda` | 3.5 | 2.0 | 21.5 | 25.9 | 10.4 | 34.2 | 53.8 |
| `P1` | 0.7 | 0.9 | 7.0 | 5.6 | 4.9 | 1.7 | 7.1 |
| `P2n` | 0.1 | 0.1 | 3.5 | 2.1 | 2.6 | 0.7 | 6.5 |
| `P2` | complete | complete | 4.3 | 1.4 | 2.0 | 0.9 | 7.0 |
| `P3` | - | - | 0.8 | - | - | - | - |
| all operators | 0 | 0 | 0 | 0 | 0 | 0 | 8.6 |

- **Step 1.** The six recorded values of `P1` are reproduced (0.7, 1.0, 7.0, 5.6, 4.9, and 1.6 percent at infinite time).
- **Step 2.** `P2` contains all states that are coupled to the probe for (4, 8) and (4, 12), so that these cases are no test of the closure. `P2` is less accurate than `P2n` for (8, 8) and (16, 8).
- **Step 3.** The generator `commutator` has growing modes for the approximate state (11 to 271 MeV for (4, 8), 23 to 27 MeV for (16, 8), and 19 to 22 MeV for helium-4 with `P2n`), so that `hamiltonian` was used for the steps 4 and 5. For (16, 8) `P2` is not more accurate than `P1` by more than 0.1 percent. The error of the exact evolution of `Theta^dag |Psi>` with the approximate state (part `limit`) is 8.6 percent for (16, 8) and 1.9 percent for (4, 8).
- **Step 4.** With 1e5 independent positions the mean error for (16, 8) with the approximate state is 1.02, 1.02, and 1.05 times that without noise for `P1`, `P2n`, and `P2` (criterion 6 is met). With 1e4 positions these factors are 0.94, 1.21, and 1.52. The eigenvalues of `S` are kept if they are larger than 10 times their statistical error. The form of `K` that is not symmetric has a smaller error for `P2n` and `P2` with 1e4 positions, and it diverges for some seeds with 1e3 positions.
- **Step 5.** Helium-4 at `L = 4` for the three momenta at 10 MeV.

  | state | `P1` | `P2n` | `P2` | all operators | rank 2, field | rank 2, `lambda` |
  |---|---|---|---|---|---|---|
  | exact | 0.2, 2.8, 9.6 | 0.1, 0.3, 1.0 | 0.0, 0.1, 0.2 | 0 | - | - |
  | product | 0.4, 3.5, 11.9 | 1.1, 0.8, 1.1 | 1.4, 1.4, 0.9 | 1.4, 1.5, 1.2 | 4.4, 8.4, 9.3 | 8.9, 5.9, 6.8 |

- **Estimates of the error.** The bound from the residual is 13 to 108 percent at 10 MeV in the small boxes with the exact state and is too large to be useful. The change from `P1` to `P2n` is larger than the error of `P2n` for the exact state in all cases (ratio of the error to the change between 0.1 and 0.7). For the approximate state of (16, 8) it is smaller than the error (4.3 and 6.5 percent), since it does not contain the error of the state.
- **Relation to other methods.** The generator of the rank 1 with the field is the transpose of that of the linearized time-dependent Hartree-Fock equation and contains the frequencies of the random phase approximation. The replacement of the rank 2 with `lambda` is the transpose of the linearized equations for the densities of one and two nucleons with a vanishing cumulant of three nucleons. Both statements were tested with independent matrices on 8 sites.

**Deviations from the plan.**

- The cutoff of `S` is `1e-13` and not `1e-12`, since the smallest physical eigenvalue for (4, 8) with the approximate state is `1.3e-12` of the largest one. The rounding errors are at most `2.4e-14`.
- The vectors of `P2` are not stored. `n_x` is diagonal in the positions, so that they are formed in double precision from those of `P1`. No single precision was used.
- The set `all` and the part `limit` were added, since they separate the error of the state from that of the set.
- (8, 16) was not run. The vectors of `P1` alone require 19 GB. Instead, `P1` and `P2n` were run for 4 nucleons on 16, 18, and 27 sites (0.6 to 0.8 and 0.1 percent).

**Not tested.** More than one momentum in the boxes with more than 4 nucleons, an approximate state for 8 and 12 nucleons, positions from a Markov chain, and a sampler for more than 4 nucleons.

### Part 2. Sampled spectators

The code is `rlm3d/probe_spectator.py`, the tests are `tests/test_probe_spectator.py`, and the runs are `python scripts/measure_projection.py spectators`. The potential of the moving nucleon depends only on the numbers of the other nucleons at the sites, so that all positions are summed. The error of `C(t)` for (4, 8) starts with `t^3` for one moving nucleon and `t^5` for two (measured powers 3.0 and 5.0).

Errors at 10 and 20 MeV in percent, for the exact state.

| form | (4, 8) | (4, 12) | (8, 8) | (12, 8) |
|---|---|---|---|---|
| one nucleon | 18.6, 5.6 | 19.3, 5.9 | 21.4, 8.4 | 21.8, 7.2 |
| two nucleons | 16.0, 3.8 | 11.0, 3.1 | 24.9, 6.9 | 17.4, 7.4 |
| rank 2, `lambda` | 3.5, 1.1 | 2.0, 0.3 | 21.5, 10.3 | 10.4, 7.0 |

**End.** The condition of `CLOSURE_PLAN.md` is not met literally. The error of the first order is larger than that of the rank 2 with `lambda` for (12, 8) at both values, and it is smaller for (8, 8) by 0.1 and 1.9 percent. The second condition is met, since the pair order for (8, 8) is not below half of the error of the rank 2. The part was not continued with sampled positions, since both orders are less accurate than `P1` by a factor of 3 or more at 10 MeV.

### Part 3. Generator of the rank 2 that is Hermitian in the metric

The functions are `rank_two_vectors` and `hermitian_part` in `rlm3d/probe_projection.py`, and the runs are `python scripts/measure_projection.py metric`. The order of the elements and the relation of `O` and `O^dag` were tested with the first step of the evolution, in which no term is removed. The error at 10 MeV is 19.6 percent for (4, 8), 32.5 percent for (4, 8) with the approximate state, and 86.5 percent for (8, 8). The projection for the same operators and the same metric has 0.0, 1.9, and 0.6 percent. The part is ended, since the condition is an error below 10.8 percent for (8, 8). An approximate `S` was not considered.

### Part 4. Rank 3 without its own interaction

`TripleProbe` has the argument `separate`, and the runs are `python scripts/measure_projection.py rank3`. The errors of `3:field+separate` at 10 MeV are 30.9, 95.3, and 31.1 percent for (4, 8), (8, 8), and (12, 8), where `3:field` has 15.6, 19.9, and 27.6 percent, and the growth rates are 22, 39, and 52 MeV. With `lambda` the errors are 32.1 and 33.4 percent for (4, 8) and (8, 8). The part is ended, since the error is above that of `3:field` in all three cases.

### Decisions for Anthony

- Whether the projection is used as the method for the response, and with which set. `P2n` has `8 N` operators for each momentum in a periodic box, and it is as accurate as `P2` or nearly so in all cases.
- Whether a sampler of an approximate state for more than 4 nucleons is built, which the projection requires for a large nucleus.
- Whether the state is improved. For (16, 8) the product of pair functions gives 6.5 percent with `P2n` and 8.6 percent for a complete set, where the exact state gives 0.7 percent with `P2n`.
- Whether criterion 3 is kept in its present form. It compares two errors, and it is not met since the error for the exact state is small.

## Sampler for 4 to 16 nucleons (2026-12-30)

Anthony asked for the sampler that the projection with the metric of the nucleus requires for a large nucleus. The code is `rlm3d/nucleus_sampler.py`, the tests are `tests/test_nucleus_sampler.py`, and the runs are made with `scripts/measure_sampler.py` (`data/explore_sampler.csv`, `data/explore_sampler_nucleus.csv`, and `data/explore_sampler_nucleus_*.npz`).

**State.** The state is `|Psi> = exp(W) sum_r c_r prod_{s,a} d^dag_ras |0>` with `W = (1/2) sum_{x,y} u(x, y) (n_x n_y - delta_xy n_x)`, `d^dag_ras = sum_x phi_ra(x) c^dag_xs`, and `n_x = sum_s c^dag_xs c_xs`. The function `u` has one value for each distance. The sum over `r` contains the translations of the orbitals for total momentum zero in a periodic box, and the
directions of the orbitals of a p shell that is not filled for 8 and 12 nucleons. `u` and the weights of the groups of terms are obtained from the samples with the linear method.

**Samples.** The samples are occupation states `|x> = prod c^dag_xs |0>`. They are drawn with the Metropolis algorithm from `|<x|Psi>|^2 + alpha sum_{s,k,k'} |<x|c^dag_k's c_ks|Psi>|^2`, since `<x|O^dag|Psi>` does not vanish for all states with `<x|Psi> = 0`. `<x|H O^dag|Psi>` is computed without an approximation for each of them. These amplitudes agree with those of the
stored states for 4 to 16 nucleons on 8 sites, including states with `<x|Psi> = 0`, and the sampled matrices agree with the sums over all occupation states within their statistical errors.

**Comparison with the exact response** for `P2n` and 1e5 samples at 10 MeV, in percent (means of 3 or 4 seeds). The error without noise is that of the sum over all occupation states with the same `|Psi>`. The overlap is that of `|Psi>` with the exact ground state.

| case | error | error without noise | noise | overlap |
|---|---|---|---|---|
| (4, 8) | 1.7 | 1.6 | 0.3 | 0.998 |
| (4, 12) | 2.6 | 2.2 | 1.0 | 0.999 |
| (8, 8) | 9.1 | 9.1 | 0.8 | 0.987 |
| (12, 8) | 6.1 | 6.0 | 0.4 | 0.988 |
| (16, 8) | 6.7 | 6.5 (recorded in Part 1) | - | - |
| helium-4, `L = 4`, three momenta | 1.3, 0.9, 1.1 | 1.2, 0.9, 1.0 | 0.3, 0.3, 0.3 | 0.999 |

- The noise is at most 1.0 percent on average with 1e5 samples, which take 2 to 10 s with 4 cores. With 1e4 samples it is 1.5 to 14 percent and is not sufficient.
- For 8 and 12 nucleons the sum over the directions of the p orbitals increases the overlap with the exact state from 0.56 for one term to 0.987. The remaining error of the state limits the response, as for 16 nucleons.
- For (8, 8) `P1` has an error of 18.0 percent with this state, where it has 7.0 percent with the exact state.

**16 nucleons in the periodic box** with `a = 2 fm`, `g = (20, -15.654) MeV`, `q = (0, 1, 1)` in units of `2 pi/(L a)`, and `P2n`. There is no exact response. The orbitals are those of Hartree-Fock with the interaction multiplied by the factor `field`. The energies are in MeV, and the spread and the change from `P1` to `P2n` are in percent at 10 MeV.

| `L` | `field` | samples | seed | energy | strength/`A` | elastic peak (strength/`A`) | recoil energy | spread | change |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 1.0 | 100,000 | 0 | -182.6 +- 0.2 | 3.71 | -1.0 (3.33) | 1.6 | 0.2 | 9.7 |
| 4 | 0.6 | 100,000 | 0 | -186.2 +- 0.1 | 3.66 | -0.6 (3.35) | 1.6 | 0.3 | 7.2 |
| 4 | 0.6 | 100,000 | 1 | -186.2 +- 0.1 | 3.66 | -0.6 (3.33) | 1.6 | 0.3 | 7.0 |
| 5 | 0.7 | 40,000 | 0 | -184.3 +- 0.2 | 6.35 | -0.7 (6.07) | 1.0 | 0.4 | 5.9 |
| 5 | 0.6 | 40,000 | 0 | -172.5 +- 0.9 | 6.71 | -6.9 (5.72) | 1.0 | 1.6 | 36.7 |

- The largest part of the strength is the elastic peak, i.e. the motion of the nucleus as a whole. Its frequency has to be the recoil energy `q^2/(2 A m)` for the exact state. The energies of the projection are upper bounds for the momentum `q`, so that a lower frequency shows that the energy of `|Psi>` is too high by at least the difference, up to the statistical
  errors and the dispersion of the lattice. This is a test of the state that does not require an exact reference. It gives at least 2.2 MeV for the best state at `L = 4`.
- At `L = 4` the factor 0.6 decreases the energy by about 4 MeV. It is the best one of 0.4, 0.6, 0.8, 1.0, and 1.2 from short runs that were not recorded (-162.3, -186.8, -186.1, -182.9, and -178.9 MeV).
- At `L = 5` the energy depends strongly on the factor. The state with 0.6 cannot be used, since its elastic peak is 7.9 MeV below the recoil energy. For 0.8 and 1.0 Hartree-Fock has another solution with a smaller radius, for which short runs give -139.4 MeV. Therefore, the orbitals have to be optimized before larger boxes are used.
- The spread between the chains is the statistical error only. It does not contain the error of the state, which is not known for these cases and is expected to be the largest one.

**Limits.** The periodic nucleus is implemented for 16 nucleons only. The orbitals are not optimized beyond the factor `field`. For (16, 8) the error without noise was not computed again with the state of the sampler.

**Decision** (Anthony, 2026-12-30). The state is not improved further, since the project applies techniques of quantum information science to nuclear dynamics and does not refine traditional methods. An optimization of the orbitals from the samples and terms `n_x n_y n_z` in `W` were proposed and are not pursued.

## Growth of the evolved probe in the space of operators (exploratory, 2026-12-30)

Anthony asked for measurements of the evolved density probe `Theta(t)` with quantities of quantum information science, followed by tests of the division of the time, of moving operators, and of several layers. The code is `rlm3d/operator_growth.py`, `rlm3d/operator_split.py`, and `rlm3d/operator_layers.py`, with a test file for each of them. The scripts are
`scripts/measure_operator_growth.py`, `measure_operator_split.py`, `measure_operator_frames.py`, and `measure_operator_layers.py`, and the data are `data/explore_operator_*.csv`. The boxes have walls, `a = 2 fm`, and `g = (20, -15.654) MeV`. `C` is the number of components, 4 for nucleons and 2 for neutrons.

**Method.** `Theta(t)` is computed exactly for all numbers of nucleons and expanded in the strings of `{1, c, c^dag, n - f}`, which are orthonormal for `Tr(rho_f A^dag B)`, where `rho_f` is the product state with the filling `f = A/(C N)`. The number of strings and the number of terms of the Schmidt decomposition at a cut into two halves of the sites (bond dimension) are those
for an omitted weight of 1 percent. All truncations are the best ones for the exact `Theta(t)`. In an evolution the errors of the steps are added, so that these results are not the accuracy of a method.

**Growth** for `f = 0.25`.

| box, `C` | strings at 0.05, 0.1, 0.2 MeV^-1 | bond dimension at 0.05, 0.1, 0.2 MeV^-1 |
|---|---|---|
| 4x1x1, 2 | 86, 818, 2652 | 6, 15, 47 |
| 6x1x1, 2 | 174, 3096, 109,960 | 6, 14, 54 |
| 3x2x1, 2 | 305, 28,611, 372,561 | 10, 51, 523 |
| 4x1x1, 4 | 4491, 408,151, 4,071,035 | 10, 80, 539 |
| 2x2x1 (`1x2x2`), 4 | 20,738, 2,453,887, 9,437,182 | 20, 565, 4402 |

- In a chain the bond dimension depends weakly on the length, and the number of strings does not. For 3x2x1 sites the bond dimension is 10 times that of the chain with the same number of sites.
- Without the interaction the bond dimension is at most 18 for `1x2x2` and `C = 4`. A quarter of the interaction gives 1270 at 0.2 MeV^-1. Therefore, the growth is caused by the interaction.

**Division of the time.** For an eigenstate `|Psi>` of `H`, `C(t) = <Psi|Theta(t/2) Theta^dag(-t/2)|Psi>`, and one operator at `t/2` gives both factors since `H` is real. Errors of the response at 10 MeV in percent for the same number of terms in each operator.

| box, `C`, `A` | terms | direct | divided |
|---|---|---|---|
| 6x1x1, 2, 4 | bond 32, 100 | 3.2, 0.7 | 1.0, 0.2 |
| 3x2x1, 2, 6 | bond 32, 100 | 7.9, 5.1 | 2.0, 1.1 |
| 3x1x1, 4, 8 | bond 32, 100 | 10.1, 5.2 | 4.3, 2.3 |
| 1x2x2, 4, 8 | bond 32, 100, 1000 | 18.4, 14.0, 20.0 | 19.7, 14.4, 18.2 |

- The division reduces the error in the three smaller spaces. For 8 nucleons on `1x2x2` sites it does not up to 1000 terms.
- The identity requires an eigenstate. If `|Psi>` is the ground state for 0.9 times the interaction (overlap 0.998 to 0.999), the errors without a truncation are 11.2, 10.0, and 6.7 percent for the direct form and 15.2, 17.1, and 15.5 percent for the divided form (6x1x1 with 4 neutrons, and `1x2x2` with 4 and 8 nucleons).
- The removal of the hopping, or of the hopping and the mean field, from `Theta(t)` increases the error for the bond dimension in most cases and has no consistent effect for strings. For `1x2x2` the mean field was not completed, and 4 nucleons were not computed.

**Moving operators.** The strings are those of `Q c_x Q^dag`, where `Q` consists of layers with a rotation of the operators and with the phases `exp(i tau V_n)` of the interaction, followed by a last rotation. The parameters minimize the sum of the magnitudes of the coefficients for the exact `Theta(t)`. The reference is the symmetric Trotter formula with the same number of layers.
Number of strings for 8 nucleons on 3x1x1 sites (160,000 strings in total).

| layers | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 MeV^-1 |
|---|---|---|---|---|---|
| none | 1964 | 23,604 | 46,022 | 59,138 | 72,192 |
| 1, Trotter | 2417 | 54,971 | 95,869 | 112,352 | 127,422 |
| 1, optimized | 12 | 5035 | 25,391 | 47,198 | 70,185 |
| 2, Trotter | 12 | 28,075 | 82,499 | 102,728 | 121,727 |
| 2, optimized | 12 | 559 | 12,024 | 34,182 | 70,145 |
| 3, Trotter | 12 | 205 | 51,872 | 94,853 | 112,697 |
| 3, optimized | 12 | 19 | 2822 | 19,955 | 60,679 |

- A rotation alone reduces the number of strings by 25 to 40 percent, and one layer of phases has a larger effect up to 0.075 MeV^-1. Both together are better than each of them (`data/explore_operator_frames.csv`).
- The time at which 5000 strings are required is 0.06, 0.10, 0.14, and 0.16 MeV^-1 for zero to three layers (interpolated in the logarithm). Each optimized layer therefore adds about 0.03 to 0.04 MeV^-1.
- The optimized circuit is better than the Trotter formula with the same number of layers in all cases with more than 12 strings, and it is comparable to that with one more layer or better for 3x1x1 sites.
- The error of the correlator `C(2 t)` with the divided time and 1000 strings does not decrease in all cases with the number of layers for 0.15 MeV^-1 or more. The minimum of the sum of the magnitudes is not the minimum of this error.

- For 6 neutrons on 3x2x1 sites and 0.2 MeV^-1 the numbers of strings are 474,139 without layers, 433,058 for three Trotter layers, and 7173 for three optimized layers, and the bond dimensions are 960, 1107, and 29.

**Evolution with moving operators.** In `LayeredEvolution` each step consists of a Trotter step of the truncated operator (`dt = 0.01 MeV^-1`), a change of the layers from their previous values, and a truncation to a fixed number of strings. The exact `Theta(t)` is not used. The form `fixed` uses Trotter layers of up to 0.03 MeV^-1 each that are not
optimized, i.e. the first steps are applied as a circuit and the later ones to the strings. The last time is 0.3 MeV^-1, and 0.6 MeV^-1 for the divided time. The table gives the error of the response at 10 MeV in percent, direct / divided (`data/explore_operator_evolution.csv`). The error of the Trotter step without a truncation is 0.6 / 0.4 percent (4x1x1).

| box, `C`, `A` | strings | none | fixed, 1 | fixed, 2 | fixed, 3 | optimized, 1 | optimized, 2 | optimized, 3 |
|---|---|---|---|---|---|---|---|---|
| 4x1x1, 2, 4 | 100 | 29.1 / 29.7 | 27.1 / 15.3 | 23.3 / 5.4 | 12.9 / 5.1 | 26.6 / 10.9 | 22.4 / 6.8 | 10.4 / 4.3 |
|  | 1000 | 16.7 / 10.3 | 11.9 / 3.9 | 5.8 / 2.7 | 4.0 / 1.5 | 8.6 / 6.4 | 3.2 / 3.4 | 2.4 / 2.2 |
| 3x1x1, 4, 8 | 100 | 40.2 / 23.6 | 16.4 / 16.1 | 15.0 / 18.3 | 9.0 / 8.2 | 23.4 / 10.6 | 16.1 / 4.8 | 8.9 / 4.7 |
|  | 1000 | 23.1 / 12.7 | 21.9 / 11.1 | 11.2 / 3.0 | 3.2 / 5.8 | 17.3 / 4.7 | 12.5 / 4.5 | 5.8 / 3.6 |
|  | 10,000 | 14.7 / 8.7 | 11.9 / 5.3 | 9.8 / 3.9 | 9.4 / 5.7 | 6.4 / 5.6 | 6.8 / 3.2 | 3.9 / 2.6 |
| 3x2x1, 2, 6 | 1000 | 6.4 / 6.7 | 7.4 / 4.7 | 4.3 / 3.1 | 4.0 / 1.8 | - | - | - |

- With three layers and the divided time the error is 1.5 to 8.2 percent, where it is 6.7 to 29.7 percent without layers. The errors of the steps do not prevent the gain.
- The optimized layers are more accurate than the fixed ones in 9 of 15 cases for the divided time, and the difference is smaller than for the exact `Theta(t)`. They were better in 7 of 9 cases for nucleons and in 2 of 6 for neutrons.
- The errors do not decrease in all cases with the number of strings or of layers, so that a single small value is not evidence for the accuracy. The lost weight is 2 to 60 percent and is not an estimate of the error of the response.

**Limits.** The minimum of the sum of the magnitudes depends on the start. The change of the layers and the Trotter step are applied to all strings of the box, and the cost of these operations for a sparse set of strings was not measured. The correlators use the exact ground state. The boxes have at most 6 sites, and the largest one for nucleons in the evolution has 3 sites. The response at 10 MeV requires the correlator up to a few tenths of MeV^-1. The growth on `2x2x2` sites was computed only up to 0.02 MeV^-1, the chain with 8 sites was not computed, and the evolution with optimized layers on 3x2x1 sites was stopped without a result, since these runs required too much time.

### Sparse strings with a circuit

The code is `rlm3d/sparse_strings.py`, the tests are `tests/test_sparse_strings.py`, and the runs are made with `scripts/measure_hybrid.py` (`data/explore_hybrid.csv`). Only the kept strings are stored, with 2 bits for each of up to 32 modes.

**Form of the correlator.** The evolutions with `H` for different times commute. Therefore, fixed layers do not have to be applied to the strings, and for an eigenstate

    C(t_1 + s + t_2) = <Psi|Theta(t_1) exp(-i (H - E) s) Theta^dag(-t_2)|Psi>,

where a circuit with Trotter steps evolves a state for the time `s` and the strings are evolved for `t_1 = t_2`. The gain of about 0.03 MeV^-1 for each fixed layer that is described above is the time of this layer.

**Reference without strings.** The same circuit gives the correlator up to `t = S`, and the later part is set to zero. This reference was not included in the previous comparisons of the layers. The table gives the error of the response at 10 MeV in percent for Trotter steps of 0.02 MeV^-1, without strings / with 10,000 strings, for the correlator up to 0.6 MeV^-1.

| box, `C`, `A` | `S = 0` | 0.08 (4 steps) | 0.16 (8) | 0.24 (12) | 0.32 (16) | 0.4 (20) | 0.6 (30, no strings required) |
|---|---|---|---|---|---|---|---|
| 3x2x1, 2, 6 | 87.8 / 7.3 | 32.0 / 2.2 | 12.5 / 1.9 | 5.9 / 1.5 | 3.2 / 1.7 | 2.1 / 1.9 | 1.9 |
| 1x2x2, 4, 8 | 85.9 / 30.9 | 23.2 / 20.2 | 11.1 / 11.2 | 9.4 / 6.5 | 6.6 / 4.6 | 5.6 / 4.4 | 4.3 |
| 2x2x2, 2, 8 | 81.1 / 29.8 | 21.3 / 8.1 | 14.4 / 6.5 | 9.4 / 3.9 | 4.7 / 3.6 | 3.2 / 3.6 | 3.8 |
| 2x2x2, 4, 4 | 84.4 / 14.8 | 27.8 / 6.8 | 15.7 / 6.7 | 9.7 / 4.5 | 5.3 / 4.8 | 4.0 / 4.9 | 5.0 |
| 2x2x2, 4, 8 | 81.9 / 35.9 | 25.5 / 6.9 | 14.9 / 9.6 | 10.1 / 7.9 | 6.8 / 7.8 | 6.9 / 7.8 | 7.8 |

- The strings reduce the error for short circuits, and the reduction is small for 8 nucleons on `1x2x2` sites. An error of 5 percent requires 4, 16, 12, and 12 steps with strings and 16, 30, 16, and 20 steps without strings in the first four cases. For 8 nucleons on `2x2x2` sites the error of the Trotter formula is larger than 5 percent.
- The error at large `S` is that of the Trotter formula. For `1x2x2` it decreases from 4.3 to 1.1 percent for steps of 0.01 MeV^-1.
- 10,000 strings are not consistently more accurate than 1000. The strings lose 28 to 55 percent of the weight for `S = 0.08` to 0.24 on the cube.
- **Number of gates.** On `2x2x2` sites and for `C = 4` a Trotter step has 240 gates `exp(i tau n_m n_m')` and 112 rotations of two modes, and for `C = 2` it has 56 and 56. The gates that a mapping to qubits adds are not contained.
- **Number of measurements.** The sum of the magnitudes of the strings determines the statistical error if the terms are measured independently. For an error of 0.05 `C(0)` at one time, the bound is 2e5 to 3e7 measurements for the circuit alone, 1e9 to 5e10 with 1000 strings, and 5e11 to 4e14 with 10,000 strings. A simultaneous measurement of
  commuting terms was not considered and would decrease these numbers.

**Conclusion.** The strings decrease the number of Trotter steps by a factor of 1.3 to 4 and increase the number of measurements by a factor of 1e3 or more. With independent measurements this is not an advantage over the circuit alone.

### Dressed strings as a classical method

Anthony decided that the dressed strings and the propagation are studied as a classical method, without a quantum computer. The last factors then have to be applied classically to the state of the nucleus. A product of the phases `exp(i tau n_m n_m')` is diagonal in the occupation states, so that a dressed string still maps an occupation state to one other state. A rotation
of all modes and several layers do not have this property. Three forms were tested in evolutions with accumulated truncation errors and the divided time.

- **Phases alone.** With `D(eta t)` for `eta` from 0.25 to 1 there is no consistent decrease of the error in chains with 3 and 4 sites and for 3x2x1 sites.
- **Strings with the same `c^dag` and `c`.** `Theta = sum_{J,K} c^dag_J c_K F_JK(n)` requires 116 and 422 pairs `(J, K)` for 99 percent of the norm at 0.1 and 0.2 MeV^-1 for 8 nucleons on 3 sites, where 23,604 and 59,138 strings are required. However, the functions `F_JK` are not compact. As tensor trains with an omitted weight of 1 percent in total they require about 1 number for
  each string that they replace at 0.05 MeV^-1 for `C = 4`, 4 to 6 for `C = 2`, and 3 to 8 at 0.1 and 0.2 MeV^-1, without an improvement for larger boxes. This form is not pursued.
- **Phases outside of a rotation.** `Theta(t) = D(s/2) R(s) [D(s/2) Theta(t - s) D^dag(s/2)] R^dag(s) D^dag(s/2)` is the Trotter formula in the order interaction, hopping, interaction, and only the bracket is truncated (`dressed` in `rlm3d/sparse_strings.py`, `scripts/measure_dressed_strings.py`, `data/explore_dressed_strings.csv`). The rotation acts on the strings. It increases the sum of
  the magnitudes by the factor `cost`, which grows with the rank of the strings and with `s`.

Errors of the response at 10 MeV in percent for the last form, with `cost` for `s = 0.02` in the last column.

| box, `C`, `A` | strings | `s = 0` | 0.02 | 0.03 | 0.04 | 0.06 MeV^-1 | cost |
|---|---|---|---|---|---|---|---|
| 3x2x1, 2, 6 | 1000 | 7.0 | 7.3 | 7.4 | 8.7 | 12.3 | 6 |
|  | 10,000 | 7.3 | 4.8 | 4.0 | 5.3 | 13.6 | 18 |
| 2x2x2, 2, 8 | 1000 | 32.9 | 17.3 | 18.3 | 20.9 | 35.5 | 4 |
|  | 10,000 | 29.8 | 19.7 | 19.0 | 22.2 | 32.7 | 12 |
| 1x2x2, 4, 4 | 1000 | 35.6 | 31.7 | 30.0 | 29.4 | 34.9 | 2 |
|  | 10,000 | 35.0 | 26.0 | 27.5 | 29.8 | 31.7 | 4 |
| 1x2x2, 4, 8 | 1000 | 78.0 | 57.4 | 68.0 | 55.4 | 119.2 | 3 |
|  | 10,000 | 30.9 | 22.1 | 27.4 | 33.2 | 88.0 | 6 |
| 2x2x2, 4, 4 | 1000 | 13.7 | 19.3 | 21.1 | 20.6 | 15.3 | 3 |

- The dressing for 0.02 MeV^-1 decreases the error in 7 of 9 cases, by a factor of 1.1 to 1.9. A longer dressing is limited by the error of the Trotter formula and by the cost.
- The errors for nucleons remain at 19 to 57 percent. Therefore, the dressed strings with a truncation by the magnitude are not an accurate classical method for nucleons at 10 MeV with 10,000 strings.
- Without a dressing, ten times more strings decrease the error by more than 10 percent of its value in only one of four cases. The fixed set `P2n` with 320 operators and the metric of the exact state has 0.1 to 3.5 percent on 8 sites ("Closures with the metric of the nucleus"). The treatment of the removed strings is therefore more important than the dressing and the number of strings.

**Not tested.** The evaluation with sampled occupation states, 8 nucleons on `2x2x2` sites, and dressed strings for which the removed strings are projected onto the kept ones with the metric of the nucleus. The last item was proposed, and Anthony decided on 2026-12-30 that it is not pursued now.

## TDHF and time-dependent coupled cluster as references for collisions (planned, 2027-01-02)

The long-term goal is the evolution in real time of collisions of larger nuclei. Anthony decided that TDHF and time-dependent coupled cluster with singles and doubles are tested as references for this purpose, only on the three-dimensional lattice and not on a chain. The plan is `TDHF_TDCC_PLAN.md` for a cloud session on the branch `tdhf-tdcc-collisions`. Two deuterons with `S = 2` are the main test.

The checks in `reports/tdhf_tdcc/` show that the mean field does not bind the deuteron at `a <= 3 fm`. For `L = 4` the largest weight of one determinant in the exact state of two deuterons decreases from 0.51 to 0.21 in 1.2 MeV^-1 at 4 fm and from 0.19 to 0.05 in 1.0 MeV^-1 at 3 fm. The tests of the plan have not been started.

## After the milestone (not planned in detail)

Three nucleons with one pion exchange were not started. Of the variants of the propagation that were listed here before Stage 3, the exact orthogonal rotation for `H_1` and stochastic
rounding at the cutoff are not pursued ("Analysis of the propagation results and plan of improvements"). The reference for `A > 2` is the fast engine of Stage 4. The weighted length was not tested.

## Order of the stages

The stages were done in the order `0 -> 1 -> 2 -> 3 -> 5 -> 4 -> 6 -> 7 -> 8 -> 9 -> 10 -> 12 -> 13 -> 11 -> 14 -> 15`. If a session ends with a decision by
Anthony, the next one is started after the branch is merged and the decision is recorded.

## Verification

- Each session. `pytest` passes on its branch in a fresh cloud session with only
  `pip install -r requirements.txt`.
- Stage 1. The counts of Table I are reproduced, and `python writeup/check_matrix_elements.py`
  still runs.
- Stages 2 to 5. Every evolution routine agrees with an independent exact result at a small size
  (dense Fock space, then the two-body reference) to `1e-11` without truncation.
- Stage 6. `p cot(delta)` from the propagated correlators is compared with the value from the exact
  two-body correlator in the same basis, and the unitarity relation is evaluated for both.
