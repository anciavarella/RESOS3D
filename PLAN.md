# Plan for the simulation code of RLM3DBasis

## Context

The repository contains the project instructions (`CLAUDE.md`), the note on the propagation engine
(`PROPAGATION_OPTIMIZATIONS.md`), and the note that fixes the formulas
(`writeup/hamiltonian_basis_note.tex`, with the check script `writeup/check_matrix_elements.py`).
No simulation code exists. This plan divides the code for the first milestone (the NN two-body
problem with the leading-order contact interaction, compared with an exact two-body calculation)
into stages. Each stage is the work of one cloud session, which sees only the GitHub repository
`anciavarella/RESOS3D`. Therefore, everything a session needs has to be committed before the first
cloud session starts (Stage 0).

Decisions made on 2026-12-22 with Anthony.

- Language. Python with Numba kernels for the fast engine.
- Engine structure. A dictionary engine without optimization is written first and validated. The
  row statistics measured with it are used to settle the structure of the fast engine and the
  representation of a monomial with Anthony.
- Skills. Copies of the `mimic` and `plotstyle` skills are committed under `.claude/skills/`.
- Delivery. Each cloud session pushes one branch `stage-N-<name>`. It does not open a pull request
  and does not write to `main`. Anthony reviews and merges.

Open decisions that remain are assigned to the stage that produces the numbers for them (numerical
parameters in Stage 2, engine structure in Stage 3). A session stops at such a point, reports the
numbers, and does not choose for Anthony.

## Status

Each session updates the line of its stage on its branch.

- Stage 0 (preparation of the repository). Files prepared on 2026-12-22.
- Stage 1 (basis, Hamiltonian, and Majorana form). Code and tests completed on 2026-12-22 on the
  branch `stage-1-hamiltonian`. Anthony chose the grouped form of the Trotter factors with the counts
  below.
- Stage 2 (exact two-body reference, sources, and estimator). Code, tests, and scans completed on
  2026-12-22 on the branch `stage-2-reference`. Anthony settled the coupling `C(r)`, the tuning
  targets, and the numerical parameters (section "Results of Stage 2").
- Stage 3 (dictionary engine and measurement). Not started.
- Stage 4 (fast engine). Not started.
- Stage 5 (second operator basis). Not started.
- Stage 6 (first milestone). Not started.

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
  records.py      truncation record, row budget exception
  prop_dict.py    dictionary engine in the Majorana basis
  prop_opbasis.py dictionary engine in the basis {1, c, c^dag, n}
  prop_numba/     fast engine (Stage 4)
  io.py           data file names, results files that are written after every finished item
tests/            pytest, one file per module
scripts/          one script per scan or figure
data/  figures/   outputs (never deleted, looked at before overwriting)
requirements.txt  numpy, scipy, numba, matplotlib, pytest
PLAN.md           this plan, with a status line per stage
```

Data files are named `<quantity>_<channel>_a<a>_l<l_max>_Nr<N_r>_om<omega>_dt<dt>_T<T>_<method>[_del<delta>_k<k_max>].npz`
and store all parameters, the correlator, and the truncation record.

## Rules for every cloud session

1. Read `CLAUDE.md`, `PLAN.md`, `PROPAGATION_OPTIMIZATIONS.md`, and
   `writeup/hamiltonian_basis_note.tex` with its notation file before writing code.
2. Load the `mimic` skill before writing any comment, docstring, or note, and `plotstyle` before
   any figure.
3. Work on one stage only, on the branch `stage-N-<name>` created from the current `main`.
4. Install only `requirements.txt`. Ask before adding a package.
5. Every propagation routine is tested against an exact result before it is used at a larger size,
   and every result is stored with its truncation record (hard rule 2).
6. Run `pytest` before the push. Report failures with their output.
7. Update the status line of the stage in `PLAN.md` and the commands in `CLAUDE.md` on the branch.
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
depend on `eps`. The settled estimator `-(4 pi/m) Re T^-1` differs from the real part by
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

## Stage 4. Fast engine (branch `stage-4-numba-engine`, after Stage 3 is settled)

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

## Stage 5. Second operator basis (branch `stage-5-opbasis`, parallel to Stage 4)

- The action of one particle-number-conserving Trotter factor on a product of
  `{1, c, c^dag, c^dag c}` is derived and added to the note as an appendix before it is coded.
- `prop_opbasis.py` as a dictionary engine with the cutoff `delta` and a maximum number of modes
  that carry an operator other than the identity, with the same records.
- Tests. Agreement with the exact reference without truncation, and agreement with the Majorana
  engine after the change of basis of Eq. (secondbasis) at a small size.
- Comparison of the two bases at an equal number of stored terms.

## Stage 6. First milestone (branch `stage-6-milestone`)

- Scans of `delta`, `k_max`, and `dt` together, with the row budget, for both channels.
- `omega = 0` with the analytic center-of-mass factor against the penalty, and the dependence of
  `p cot(delta)` on `omega`.
- Removal of the center-of-mass energy by `3 omega/2` and by a separate correlator.
- Off-diagonal correlators between the `0s` and `1s` sources.
- Dependence on `l_max`.
- Every figure shows the exact reference, and every data file carries the truncation record. A
  results note is written in `writeup/`.

## After the milestone (not planned in detail)

One pion exchange (the matrix elements are already checked in the script), the exact orthogonal
rotation for `H_1`, the sparse Fock-space reference for `A > 2`, the weighted length, and
stochastic rounding at the cutoff.

## Order of the stages

`0 -> 1 -> 2 -> 3 -> (4 and 5 in parallel) -> 6`. Stages 1, 2, and 3 each end with a decision by
Anthony, so the next session is started after the branch is merged and the decision is recorded.

## Verification

- Each stage. `pytest` passes on the stage branch in a fresh cloud session with only
  `pip install -r requirements.txt`.
- Stage 1. The counts of Table I are reproduced, and `python writeup/check_matrix_elements.py`
  still runs.
- Stages 2 to 5. Every evolution routine agrees with an independent exact result at a small size
  (dense Fock space, then the two-body reference) to `1e-11` without truncation.
- Stage 6. `p cot(delta)` from the propagated correlators is compared with the value from the exact
  two-body correlator in the same basis, and the unitarity relation is evaluated for both.
