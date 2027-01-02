# Plan for tests of TDHF and time-dependent coupled cluster in collisions

This plan is for a cloud session on the branch `tdhf-tdcc-collisions`. The long-term goal of the project is the evolution in real time of collisions of larger nuclei. This plan determines how accurate time-dependent Hartree-Fock (TDHF) and time-dependent coupled cluster with singles and doubles (TDCC) are for collisions on the cubic lattice. Two deuterons are the main test, since the exact evolution exists. Two nuclei of helium-4 are
computed afterwards with both methods.

## Decisions (Anthony, 2027-01-02)

1. TDHF and TDCC are used only as references for the methods of this project for now. They are not methods of the project.
2. All calculations are done on the three-dimensional cubic lattice. No chain and no narrow box is simulated.
3. The work is done in a cloud session on this branch.

If a detail is not fixed here, the session chooses the simplest form that passes the exact tests and records it in `PLAN.md`.

## Before the work

1. Follow `PLAN.md`, "Rules for every cloud session", on the existing branch `tdhf-tdcc-collisions`. No new branch is created. The branch is pushed after every finished item. No pull request is opened.
2. Read in `PLAN.md` the sections "Inelastic scattering of two deuterons" and "Larger boxes for two deuterons", and the docstrings of `rlm3d/cubic.py`, `rlm3d/dd_exact.py`, `rlm3d/dd_channels.py`, `rlm3d/probe_cubic.py` (`hartree_fock`), `rlm3d/alpha_cubic.py`, and `rlm3d/records.py`.
3. The checks in `reports/tdhf_tdcc/` contain the bound packets, the exact evolution with the full array, and the determinant with the largest weight. They are a starting point and not a part of the package.
4. The memory and the number of cores of the session are measured first. Boxes that do not fit are omitted and recorded.

## Results that determine the plan

The checks are in `reports/tdhf_tdcc/` (`mean_field_check.py`, `determinant_weight.py`, and their output in the `.txt` files).

**The mean field does not bind the deuteron at `a <= 3 fm`.** The table contains the lowest energy that was found for a product of one orbital for each nucleon in a box with `L = 12`, with the couplings of `scattering_params(a, 5, 0)`. The weight is the largest one of a product state in the exact deuteron, whose center of mass has a Gaussian with the width `W`.

| `a` (fm) | deuteron, product (MeV) | deuteron, exact (MeV) | helium-4, product (MeV) | weight for `W` = 2, 4, 6 fm |
|---|---|---|---|---|
| 4 | -0.61 | -2.23 | -16.8 | 0.92, 0.39, 0.22 |
| 3 | -0.01 | -2.23 | -10.5 | 0.73, 0.36, 0.21 |
| 2.5 | -0.02 | -2.23 | -6.7 | 0.65, 0.36, 0.22 |
| 2 | -0.03 | -2.25 | -1.2 | 0.62, 0.39, 0.26 |

- At `a <= 3 fm` the product state of the deuteron is spread over the box. Therefore, TDHF has no stable deuteron, and a large error for two deuterons is expected. This is not evidence about TDHF for larger nuclei.
- The product state of helium-4 is bound at all spacings, but weakly at 2 fm. The two nuclei of helium-4 are the first meaningful test of TDHF.
- The weight decreases as the packet becomes wider, since the position of the center of mass is a correlation between the nucleons. A determinant that moves with the nucleus does not remove this effect.

**The weight of one determinant decreases during the evolution.** Two deuterons with `S = 2` were evolved exactly in the box with `L = 4`, with packets of the width 2.5 fm at the distance `2 a`. The product of the weights of two isolated deuterons is given for comparison. The weight is found by a maximization and is a lower bound.

| `a` (fm) | momentum of each nucleon (fm^-1) | `T` (MeV^-1) | weight at `t = 0` | weight at `T` | isolated deuterons at `T` |
|---|---|---|---|---|---|
| 4 | 0.15 | 1.2 | 0.51 | 0.21 | 0.19 |
| 3 | 0.25 | 1.0 | 0.19 | 0.05 | 0.09 |

- At 4 fm the decrease is caused by the spreading of the packets and not by the collision. At 3 fm the collision decreases the weight further, by a factor of about 2.
- The amplitudes of TDCC are relative to this determinant, so that they become large when its weight is small. At 3 fm this is expected to limit TDCC.
- The box is too small. At 3 fm the packets already overlap at `t = 0`, and no run reaches separated final states.
- The packets have to contain the bound state for each total momentum. If the wavefunction at momentum zero is multiplied by a phase, 2 and 6 percent of each packet are in the continuum for these two cases.

## Systems

The Hamiltonian is that of `rlm3d/cubic.py` in periodic cubic boxes. For two deuterons the couplings are those of `scattering_params(a, L, 2)`.

| name | nucleons | boxes | elements of the exact state | purpose |
|---|---|---|---|---|
| `d` | 1 `p+`, 1 `n+` | `L` = 4 to 8 | at most 2.6e5 | spreading of one packet, TDCC is exact |
| `dd` | 2 `p+`, 2 `n+` | `L` = 4, 5, and 6, `a` = 4, 3, and 2 fm | 4.1e6, 6.0e7, and 5.4e8 | main test |
| `alpha` | one of each component | `L` = 4 and 5 | 1.7e7 and 2.4e8 | one moving nucleus of helium-4, with an exact reference |
| `aa` | two of each component | `L` = 6 and 8 | not possible | collision of two nuclei of helium-4 with TDHF and TDCC |

- The elements of `dd` are the products of the numbers of pairs of sites of the protons and the neutrons. For `L = 6` the state requires 8.6 GB in `complex128` and 4.3 GB in `complex64`, and the evolution requires about twice this memory. `complex64` is used for `L = 6` only after its error is measured for `L = 5`.
- The state is a packet of both nuclei and contains all total momenta. Therefore, the codes with the symmetry of the cube (`rlm3d/dd_wedge.py`) do not apply, and `L = 6` is the largest exact box. The size is 24 fm at `a = 4 fm`, which is the first case in which separated final states are expected.
- The packets are started at the distance `L/2` along `z`. In the periodic box they are separated again after they have moved by `L/2` relative to each other. The results are used only until the packets meet for the second time.
- For `alpha` and `aa`, `C_T = 0` with the coupling `(C_1S0 + C_3S1)/2`, so that the number of nucleons of each component is conserved. `D` is fitted to -28.3 MeV with the exact state for `L = 4`. The product state has to be bound with these couplings, otherwise the spacing is omitted for TDHF.
- `S = 0` and `dd -> t p` are not included. They require the exchange of spins, several determinants for the initial state, and a triton with the correct kinetic mass.

## Observables

The observables are the same for the exact state, TDHF, and TDCC.

1. The density and the current along `z`, the momentum distribution of the nucleons, and the energy.
2. The number `N_h` of nucleons in one half of the box, and its variance. Since TDHF is known to underestimate this variance, it is the main observable for the comparison.
3. The number of pairs `p+ n+` at one site.
4. For four nucleons, the probability that the state contains two deuterons in their bound states. One minus this probability is the probability of the breakup after the separation.

Every collision is also run for each nucleus alone. The difference contains the effect of the collision and not the spreading of the packets.

## Equations

### Exact evolution

The symmetric Trotter step of `determinant_weight.py` is used, with the exact hopping of every nucleon and the interaction as a phase. The error of the step is measured with `dt` and `dt/2`.

### TDHF

With the orbitals `phi_s,i(x)` of the component `s` and the densities `rho_s(x) = sum_i |phi_s,i(x)|^2`, the equations are

    i d phi_s,i/dt = [h + Gamma_s(x)] phi_s,i.

For `S = 2`, `Gamma_p+ = g_1 rho_n+` and `Gamma_n+ = g_1 rho_p+`. For equal densities `rho` of the four components, `Gamma = (3/2)(g_1 + g_0) rho + 3 (D/a^6) rho^2`.

Two initial states are used: the minimum of the energy, multiplied by the phase of the motion, and the determinant with the largest weight in the exact packet. At `a <= 3 fm` only the second one is localized for the deuteron.

### TDCC

The state and its left partner are

    |Psi> = e^(i theta) e^(T_1 + T_2) |Phi>,      <Psi~| = e^(-i theta) <Phi| (1 + Lambda_1 + Lambda_2) e^(-T_1 - T_2),

where `|Phi> = prod_i c^dag_i |0>` contains the occupied orbitals. With `Hbar = e^(-T) H e^(T)` and fixed orbitals,

    i dt_mu/dt = <Phi_mu| Hbar |Phi>,      -i dlambda_mu/dt = <Phi| (1 + Lambda) [Hbar, tau_mu] |Phi>,

with the excitations `tau_mu`. Expectation values are `<Psi~| O |Psi>`. Their imaginary part is an error of the truncation and is reported.

| form | orbitals | purpose |
|---|---|---|
| `fixed` | those of `t = 0` | test of the code, expected to fail when the nuclei have moved |
| `mean-field` | occupied orbitals follow TDHF, `T_1` is kept | simplest moving reference |
| `adaptive` | biorthogonal orbitals from the variational principle, `T_1 = 0` | form that is more stable for electrons in strong fields (arXiv:1912.09217) |

- **Initial state.** One deuteron has the coefficients `psi(x, y) = sum_k s_k u_k(x) v_k(y)` from the singular value decomposition. With `u_1` and `v_1` occupied, `T_1 = 0` and `T_2 = sum_{k > 1} (s_k/s_1) c^dag_{u_k} c^dag_{v_k} c_{v_1} c_{u_1}`. This is exact, and no equation for the ground state is solved. Two separated deuterons are given by the sum of their `T_2`, up to the overlap of the packets, which is measured.
- **Larger nuclei.** The initial amplitudes of helium-4 follow from the stationary equations of coupled cluster. No evolution in imaginary time is used.
- **Left state.** For two separated nuclei the exact left state contains `Lambda_A Lambda_B`, which has four excitations and is not contained in `Lambda_2`. Observables of one nucleus are not affected, but the variance of `N_h` can be. For four nucleons the variance is also computed from the full expansion of `|Psi>`, so that this error is separated from that of `T`.
- **Three-body coupling.** `D` is normal ordered with respect to the reference, and the remaining part with three particles is omitted. Its effect is measured for `alpha`.

## Cost

The estimates are for equal couplings or `S = 2`, where the component of every nucleon is conserved. They are not measured.

- `T_2` contains `N^2` coefficients for each of the `A(A - 1)/2` pairs of occupied orbitals. This is 0.45 GB for `A = 8` and `L = 10`, and 24 GB for `A = 32` and `L = 12`. The rank 2 of the evolved probe has `N^4 = 1e12` coefficients at `L = 10`.
- Since the interaction acts at one site, the largest contraction is a product of matrices with about `A^2 N^3` operations.
- The Runge-Kutta steps are limited by the hopping. Therefore, the hopping is applied exactly in the interaction picture, as in `rlm3d/probe_cubic.py`.

## Order of the work

Each stage ends with its tests and a table in `PLAN.md`. A failed method is recorded with its numbers.

1. **Exact reference and its structure.** Code for the exact state, bound packets, and observables. `T_1` to `T_4` are then extracted from the exact state of `dd` with the determinant of the largest weight, and the error of each observable is computed for the state with `T_1` and `T_2` alone. This measures the error of the omitted `T_3` and `T_4` before any equation of TDCC is written. Several momenta and
   widths are used. The determinant of the largest weight can change discontinuously, which is recorded.
2. **TDHF** for `dd` and `alpha`, with both initial states.
3. **TDCC with the form `fixed`** for `d` and `dd`. A general code with dense arrays is written first and is compared with matrices in the Fock space. The kernels for larger boxes are compared with this code.
4. **TDCC with moving orbitals**, first `mean-field` and then `adaptive`, for `d`, `dd`, and `alpha`.
5. **`aa`** with TDHF and the best form of TDCC. No exact reference exists. The difference of the two methods and the record of the truncation are reported, and the accuracy is not claimed.
6. **Report.** A note in `writeup/` (skill `mimic`), figures (skill `plotstyle`), and measured times and memory, extrapolated to two nuclei of oxygen-16.

**Decision after stage 1.** If the state with the exact `T_1` and `T_2` has an error above 20 percent for both the variance of `N_h` and the probability of the breakup in all collisions, stage 2 is completed, the work ends, and the result is given to Anthony. Otherwise all stages are carried out.

## Exact tests

1. TDCC is exact for one deuteron, with every form of the orbitals.
2. Two deuterons without an interaction between them give the product of the two evolutions. The same holds for two distant deuterons until the packets overlap.
3. With `g_1 = 0`, TDHF and TDCC are exact.
4. The derivatives of `T` and `Lambda` agree with matrices in the Fock space for four nucleons on at most 8 sites.
5. Energy and number of nucleons are conserved. For TDHF and the forms `fixed` and `adaptive` the energy is conserved also with the truncation, so that its change is an error of the time step. For `mean-field` this is not guaranteed, and its change is reported.
6. The exact evolution agrees with `NucleonBasis` in a small box, and for a state with the total momentum zero with `rlm3d/dd_exact.py`.

## Results to report

- **Error.** The difference from the exact observable relative to the change that the collision causes, as a function of time, and `t10` and `t20`, the largest times with an error below 10 and 20 percent.
- **Three intervals.** Before the overlap of the packets, during it, and after the separation. The interval is determined from the exact density.
- **Record without the exact state.** The norms of `T_2` and `Lambda_2`, the overlap of the left and right orbitals, and the imaginary part of the observables. It is tested whether one of them predicts the error, as is required for larger nuclei.
- **Comparison.** TDCC is useful if its error of the variance of `N_h` and of the breakup is below 20 percent after the separation and smaller than that of TDHF. If it is accurate only before the separation, the cause (`T_3` and `T_4`, or the weight of the reference) is determined with the amplitudes of stage 1.

| file | content |
|---|---|
| `rlm3d/collision_box.py` | boxes, couplings, packets, exact evolution, and observables |
| `rlm3d/cluster_amplitudes.py` | extraction of `T_1` to `T_4` from an exact state |
| `rlm3d/tdhf.py`, `rlm3d/tdcc.py` | the two methods |
| `scripts/measure_collision.py` | runs, with one part for each stage |
| `tests/test_collision_box.py`, `tests/test_tdhf.py`, `tests/test_tdcc.py` | tests |
| `data/explore_collision_*.csv`, `data/explore_collision_*.npz` | results, written with `ResultsFile` and `save_new` |

## Limits

- The exact boxes have at most 24 fm at `a = 4 fm` and 12 fm at 2 fm, so that separated final states may not be reached at the smaller spacings. If this is the case also for `L = 6` at 4 fm, the result is recorded, and a longer box is proposed to Anthony and not used without his decision.
- For 8 nucleons there is no exact reference in a box in which two nuclei are separated.
- The interaction that is fitted to helium-4 binds 16 nucleons too strongly (`PLAN.md`, "Binding of larger nuclei and sampled densities for helium-4"). Collisions of oxygen-16 require another interaction.
