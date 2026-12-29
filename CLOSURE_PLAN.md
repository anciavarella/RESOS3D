# Plan for the tests of closures with the metric of the nucleus

This plan is for a cloud session on the branch `metric-projection-closure`. It tests closures of the evolution of the probe that do not consist of contractions with the densities of one and two nucleons. The rule `C z - C^2 z/2 + Lambda z` of the rank 2 is the complete rule of contractions, and the changes A2 to A7 of `TRUNCATION_PLAN.md` did not reduce the error. The best closure for the same operators has a much smaller error
(7.0 percent at the rank 1 for 8 nucleons on 8 sites at `epsilon = 10 MeV`, where the rank 2 with `lambda` has 21.5 percent). The goal is a note in `writeup/` that states whether this closure can be used as a truncated evolution of the operator, and with which error for an approximate state and for sampled positions.

## Decisions (Anthony, 2026-12-29)

- The projection with the metric of the nucleus is tested as a method of this project, in the form of a truncated evolution of the operator. This replaces the decision of 2026-12-27, which set it aside for another project.
- The projection (Part 1) is completed first. Parts 2 to 4 follow in this order only if time remains, each with a condition that ends it.
- Part 1 consists of the small boxes, the noise of sampled positions, and helium-4 at `L = 4`. A sampler for more than 4 nucleons is not built.
- The selection of a method for the project is left to Anthony.

## Before the work

1. Follow `PLAN.md`, "Rules for every cloud session". The branch exists, so that no new branch is created. Work on this branch, push it, and do not open a pull request.
2. Read in `PLAN.md` the sections "Proposals for the mean field truncation on the cubic lattice" and "Tests of the proposed truncation methods" with its subsections ("Full rank 3" is one of them), and the criteria in `TRUNCATION_PLAN.md`. Read the docstrings of `rlm3d/probe_cubic.py`, `rlm3d/exact_box.py`, `rlm3d/probe_truncation.py`, `scripts/measure_truncation.py`, and `scripts/measure_closure.py`.
3. The earlier scripts are in `reports/mean_field_truncation/scripts/`. They diagonalize the projected Hamiltonian and do not evolve an operator. They are a starting point and not a part of the package.

   | file | content |
   |---|---|
   | `review/proj.py` | projection at rank 1 with an independent code |
   | `review/noise.py`, `probe_formulations/exp5.py` | noise of a sampled metric, with a guiding density in `exp5.py`, and the approximate state |
   | `probe_formulations/exp3.py` | rank 1 for 12 and 16 nucleons with the state in blocks |
   | `probe_formulations/exp4.py` | helium-4 at `L = 4` with `N` or `8 N` operators |
   | `probe_formulations/exp6.py` | operators `c^dag_k c_k' n_x` for 8 nucleons on 8 sites |

## Part 1. Projection as an evolution of the operator

### Equations

The operator is `Theta(t) = sum_j theta_j(t) O_j` with real operators `O_j` that conserve the number of nucleons and do not depend on the component (`c^dag_k c_k'` is summed over the components). With the state `Psi` of energy `E` and `|b_j> = O_j^dag |Psi>` without the component along `|Psi>`,

    S_ij = <b_i|b_j>,        K_ij = <b_i|(H - E)|b_j>,
    d theta/dt = -i S^-1 K theta,
    C(t) = sum_ij theta_i(t) S_ij theta_j(0)^*.

`S` and `K` are real, since `Psi` and the `O_j` are real. The sign follows from `Theta(t)^dag |Psi> = exp(i (H - E) t) Theta^dag |Psi>` for an eigenstate, i.e. from `C(t) = sum_n |<n|Theta^dag|Psi>|^2 exp(-i (E_n - E) t)`, which is the convention of `Case` in `scripts/measure_truncation.py`.

**Relation to a truncation.** In each step `i [H, Theta]` is formed. The terms inside the set of kept operators are exact. A term `z` outside the set is replaced by

    z -> sum_ij O_i (S^-1)_ij <b_j|z^dag Psi>,

which is the operator of the set whose vector `O^dag |Psi>` is closest to `z^dag |Psi>`. This replaces the rule `C z - C^2 z/2 + Lambda z`. The remainder is orthogonal to all kept operators, where the remainder of the present rule is not.

**Two generators.** Both are implemented and compared.

- `commutator`. The replacement above, i.e. `K` is replaced by `<b_i|[H, O_j^dag] Psi>` without the component along `Psi`. This is the literal truncation of the evolution.
- `hamiltonian`. `K` as defined above. It is Hermitian with respect to `S`, so that the frequencies are real, the norm `theta S theta^*` is conserved, and the response is positive.

They are equal for an eigenstate. For an approximate state they differ by `<b_i|O_j^dag (H - E) Psi>`, and the first one has growing modes (below). If this is confirmed on both benchmarks with the approximate state, `hamiltonian` is used for steps 4 and 5.

### Sets of operators

| name | operators | number |
|---|---|---|
| `P1` | `c^dag_k c_k'` | `N^2` |
| `P2n` | `P1` and `c^dag_k c_k' n_x` with `x` equal to `k'` or a neighbor of `k'` | at most `8 N^2` |
| `P2` | `P1` and `c^dag_k c_k' n_x` for all `x` | `N^2 + N^3` |
| `P3` | `P2` and `c^dag_k c_k' n_x n_y` | about `N^4/2`, only for (8, 8) |

The order of `c^dag_k c_k'` and `n_x` is fixed once and stated in the docstring. `|b_j>` contains `O_j^dag = n_x c^dag_k' c_k`, so that `n_x` acts after the hop. The site `k'` is the new site of the nucleon that is moved in `|b_j>`, so that `P2n` contains the density near this site, as in `exp4.py`.

### Preliminary check (2026-12-29)

The equations were tested with a script outside the repository for 4 and 8 nucleons on 8 sites, with the box and the interaction of Benchmark 1. The numbers have to be reproduced by the code of the package before they are used.

| state | (A, sites) | set | independent operators | error at 5, 10, 20 MeV (percent) | growth rate of `commutator` (MeV) |
|---|---|---|---|---|---|
| exact | (4, 8) | `P1` | 63 | 1.2, 0.7, 0.3 | 0 |
| exact | (4, 8) | `P2` | 328 | 0, 0, 0 | 0 |
| exact | (8, 8) | `P1` | 63 | 14.7, 7.0, 2.8 | 0 |
| exact | (8, 8) | `P2` | 482 | 10.6, 4.4, 1.0 | 0 |
| approximate | (4, 8) | `P1` | 63 | 3.0, 1.5, 0.8 | 11 |
| approximate | (4, 8) | `P2` | 327 | 3.5, 1.9, 0.8 | 106 |

- The errors are those of the generator `hamiltonian` at infinite time. The values for the exact state agree with `closure:1` in `data/explore_truncation.csv` and with the 4.4 percent recorded in `PLAN.md` for `P2`.
- With the exact state the moments `m_0` to `m_3` are exact for `P1` and `m_0` to `m_5` for `P2`, and the two generators agree.
- For (4, 8) the set `P2` contains all states of the box that are coupled to the probe, so that its error of zero is not a test of the closure. It is an exact test of the code.
- With the approximate state `P2` is not more accurate than `P1`, so that the state limits the error. Whether this holds for (16, 8) is one of the main questions of step 3.
- The error of `C(t)` at late times is large (0.9 of `C(0)` for (8, 8) with `P1`), although the error of the response is 7 percent. `t05` alone is therefore not a measure of this method.

### Numerical points

- **Redundant operators.** The sum of `n_x` over all sites is `A`, so that `P1` is contained in `P2`, and `S` is singular. The eigenvalues of `S` at the level of the rounding errors are removed, and no others. In the check these are at `1e-16` of the largest eigenvalue, and the smallest physical ones are at `3e-9` for (4, 8), so that a relative cutoff of `1e-12` is used in double precision and the gap in the spectrum is reported for every case.
  A larger cutoff increases the error (19 to 56 percent for 16 nucleons at `1e-3`, `PLAN.md`). In single precision the gap can vanish, and `S` and `K` are therefore accumulated in double precision from blocks of the vectors.
- **Integration.** The largest frequency is 110 to 220 MeV on 8 sites. The Runge-Kutta method of fourth order is stable for a product of the step and the frequency below 2.83, and its error has to be measured at smaller steps. The evolution is compared with the exact exponential in the coordinates `S^(1/2) theta`, which is also provided as an option and used for the scans.
- **The present estimate of the error vanishes.** For an eigenstate `J |Psi> = (H - E) Theta^dag |Psi>` is in the space of `P1`. Then `dC/dt = -i <Theta(t) J>` holds for every time, and `error_estimate` gives zero up to the error of the integral (`1e-5` in the check, where the true error is 0.9). It is not reported as an estimate of the error, and the rule `stopping_time` and the correction A8 are not used with it.
- **Estimates that are tested in its place.** (1) The residual `r(t) = |(1 - P) (H - E) Theta(t)^dag Psi|` with the projector `P` on the space of the `|b_j>`. For an eigenstate its integral from zero to `t` bounds the error of the vector, and its product with the norm of `Theta^dag |Psi>` bounds the error of `C(t)`. For an approximate state this is not a bound. (2) The change of the response from `P1` to `P2`. Both are compared with the true error for every case.
- **Last time.** There are no growing modes for `hamiltonian`, and the last time is `t_max = 1.5 MeV^-1`, where `exp(-epsilon T)` is `6e-4` at 5 MeV. The response at 1.0 MeV^-1 and at infinite time (from the eigenvalues) is reported in addition.
- **Densities.** `S` for `P1` requires the density of two nucleons. `K` requires that of three nucleons for `commutator` and of four for `hamiltonian`. `P2` requires densities of more nucleons, which are obtained only from sampled positions. In the small boxes all of them are obtained from the vectors `|b_j>`.

### Implementation

- `rlm3d/probe_projection.py` with the class `ProjectedProbe`. It contains the set of operators, `S`, `K` for both generators, `evolve(theta, dt, n_steps, every)` as in `Probe`, the correlator, and the residual. The vectors are formed with `act` and `apply` of `ExactNucleus` and stored by `symmetric_part`.
- `scripts/measure_projection.py` with the parts `run`, `noise`, `helium`, and `summary`. It imports `Case`, `transform`, and the grids of `measure_truncation.py`. The states are stored with `--cache`.
- The defaults and the results of the present modules do not change.

### Exact tests (`tests/test_probe_projection.py`)

1. `S` and both forms of `K` against matrices in the Fock space for 4 nucleons on 3 sites.
2. The correlator of (4, 8) with `P2` agrees with the exact one to `1e-9`.
3. The moments `m_0` to `m_3` for `P1` and `m_0` to `m_5` for `P2` for 8 nucleons in a small box.
4. The generators agree for the exact state, and `hamiltonian` conserves the norm for the approximate state.
5. The replacement of a removed term, written as an operator, gives the generator `commutator`.
6. The Runge-Kutta evolution converges to the exponential with the fourth power of the step.
7. The response at infinite time agrees with `closure:1` of `scripts/measure_closure.py`.

### Runs

The cases, the interaction, the momentum, and the definition of the error are those of `TRUNCATION_PLAN.md`, "Protocol".

| step | content | recorded values at 10 MeV (percent) |
|---|---|---|
| 1 | `P1`, exact state, (4, 8), (4, 12), (8, 8), (8, 12), (12, 8), (16, 8) | 0.7, 1.0, 7.0, 5.6, 4.9, 1.6 |
| 2 | `P2n` and `P2`, exact state, the same cases, and `P3` for (8, 8) | `P2` for (8, 8) 4.4, `P3` 0.8 |
| 3 | `P1`, `P2n`, and `P2`, both generators, approximate state, (4, 8) and (16, 8) | `P1` 1.5 and 7.1 |
| 4 | noise of sampled positions, `P1`, `P2n`, and `P2`, (4, 8) and (16, 8) | `P1`, (4, 8), 10,000 samples: 0.7 |
| 5 | helium-4 at `L = 4`, three momenta | `P1` 0.2, 2.7, 9.6 and `P2n` 0.7, 1.1 at the two larger momenta, exact state |

- **Step 1.** The values have to be reproduced before step 2 is started.
- **Step 2.** The vectors of `P2` require about 5 GB for (16, 8) and 6 GB in single precision for (8, 12). If they do not fit, they are formed in blocks and `S` and `K` are summed over pairs of blocks. (8, 16) is run for `P1` only, if it fits. The number of independent operators is compared with the number of symmetric states, since a set that is nearly complete is not a test (as for (4, 8)).
- **Step 3.** The approximate state is that of Benchmark 2 (`correlated_state`). Report the growth rate of `commutator`. For 8 and 12 nucleons the overlap of this state is at most 0.35, and they are not run.
- **Step 4.** All elements of the state are known in these boxes, so that positions are drawn directly from the guiding density and no sampler is required. `|Psi|^2` is not a sufficient guiding density for a state with zeros, since the positions with `Psi = 0` and `b_j` different from zero are never drawn. The guiding density of `exp5.py` contains the sum of the `|b_j|^2`. Use `1e3` to `1e6` samples with at least 8 seeds.
  Compare `K` in its symmetric form with the form in which only `H - E` on the right vector is used, which is not symmetric for a finite sample. A cutoff of `S` is a parameter in this step, and its choice may not use the exact response.
- **Step 5.** The operators have the momentum `q`, i.e. `sum_x exp(-i q x) c^dag_x c_(x+d)` and the same with `n_(x+e)`, which gives `N` operators for `P1` and `N + N^2` for `P2`. `P2` has `4160` vectors with `262144` elements (9 GB in single precision), so that the blocks of step 2 are used. Both the exact state and the product of pair functions (`jastrow_state`) are run.
  The present values of the rank 2 with the field (4.4, 8.4, and 9.3 percent) and with `lambda` (8.9, 5.9, and 6.8 percent) are for the product state and are compared only with the values of the projection for the product state.

### Criteria

Both sets of `TRUNCATION_PLAN.md` ("reduces the error" and "can be used for a large nucleus") apply without a change, with the last time `t_max`. One criterion is added.

6. With `1e5` samples the error for (16, 8) with the approximate state is at most 1.5 times that without noise.

Every criterion is reported for every set of operators, including those that fail. The number of operators, the memory of `S`, and the time of a step at `L` = 4 to 6 are stated (`N^2` operators of `P2` for each momentum are 4096, 15625, and 46656).

## Part 2. Sampled spectators

**Method.** The interaction is diagonal in the sites. For fixed positions of the other nucleons, the nucleon `i` has the Hamiltonian `h_i = T_i + sum_(j != i) V(x_i, x_j)`, and the operator is approximated by

    Theta(t) = sum_i exp(i h_i t) theta_i exp(-i h_i t).

It has `N^2` coefficients for each configuration, the evolution is unitary, and all correlations of the positions of the other nucleons are included. The hopping of the other nucleons during the evolution is omitted. The operator is a symmetric sum over the nucleons, so that it preserves the antisymmetry of the state. The correlator is

    C(t) = A <exp(-i h_1 t) Psi| theta_1 |exp(-i h_1 t) Theta^dag Psi>.

**Next order.** Pairs of nucleons move with the others fixed, and the term with one nucleon is subtracted `A - 2` times. This is exact for two nucleons.

**Runs.** (4, 8), (8, 8), and (12, 8) with the exact state and without sampling. For more than one nucleon per component, the first component is expanded in the positions of its nucleons. The pair order is run for (4, 8) and (8, 8).

**Tests.** The first order is exact for one nucleon and if the hopping of the other nucleons is set to zero. The power of the time in the first error is measured. The connected correlator is formed with the same subtraction as in `Case`.

**End.** The part is ended if the first order has a larger error than the rank 2 with `lambda` at 10 and 20 MeV for (8, 8) and (12, 8), and the pair order for (8, 8) does not have an error below half that of the rank 2 with `lambda`.

## Part 3. Generator of the rank 2 that is Hermitian in the metric

**Method.** The present generator of the rank 2 with `lambda` is written as `-i G`. It is replaced by `-i S^-1 (S G + (S G)^dag)/2` with the exact `S` for the operators of rank 1 and 2. The growing modes are then absent.

**Runs.** (4, 8) and (8, 8), with the dimension 4160 of the generator before the redundant operators are removed (`generator_matrix` in `rlm3d/probe_cubic.py`). The order of the elements and the relation between `O` and `O^dag` are tested first with the evolution of `Probe`.

**End.** The part is ended if the error is above half that of the rank 2 with `lambda` for (8, 8). The damping (A6) removes the growth and does not reduce the error, so that a gain is not assumed. An approximate `S` from `rho` and `lambda` is considered only after a gain, since the exact one requires the density of four nucleons.

## Part 4. Rank 3 without its own interaction

**Method.** `Z` is evolved with the hopping and the mean field of one nucleon only, with the source `[V, Y]`. The interaction of its three nucleons and the other parts of `C z` are omitted in `dZ/dt`. `Z` contributes to the correlator through its expectation value and through the contractions of the terms of rank 4 with the ranks 2 and 1, since `[V, Z]` contains no terms below the rank 3. It is an option of `TripleProbe`.

**Before the runs.** `PLAN.md`, "Origin of the growing modes", contains the parts of the replacement that were already removed one at a time. In both forms the accuracy was lost in one of the two cases. These forms are not repeated, and a gain is not expected.

**Runs and end.** (4, 8), (8, 8), and (12, 8). The part is ended if the error at 10 MeV is not below that of `3:field` (15.6, 19.9, and 27.6 percent) in at least two of the three cases.

## Records

- Results are appended to the new files `data/explore_closure.csv` (columns of `data/explore_truncation.csv` with the set of operators, the generator, the number of independent operators, the cutoff of `S`, the residual, and the change from `P1`), `data/explore_closure_noise.csv`, and `data/explore_closure_helium.csv`. No existing file is changed.
- Each technique is committed with its tests and its rows. A technique that fails its exact test is recorded with the reason and is not run.
- The note is `writeup/closure_note.tex`, written with the `mimic` skill and with figures made with the `plotstyle` skill. It contains the equations, the table of the criteria, the error against the number of nucleons, the error against the number of samples, and the response of helium-4. Numbers of the preliminary check are not used in it.
- The note states the relation to the methods of nuclear theory. The projection is the equation of motion method of Rowe with the metric of the nucleus, the rank 1 with the field has the generator of the random phase approximation, and the rank 2 with `lambda` corresponds to the linearized time-dependent density matrix theory with a vanishing cumulant of three nucleons. The last two statements were derived on 2026-12-29 and not tested. They are tested with independent matrices on 8 sites before they are stated.
  References are checked, and those that cannot be checked are left as placeholders.
- A section with the results in `PLAN.md`, the commands in `scripts/README.md`, the note in the table of `CLAUDE.md`, and the open decision "Accuracy of the response for more nucleons" are updated.

## Verification

- `python -m pytest`, with failures reported with their output.
- The recorded values of step 1 are reproduced, and no file in `data/` or `figures/` is overwritten or deleted.
- Every number of the note is in one of the files above, and the note compiles with `pdflatex`.
