# Plan for inelastic deuteron-deuteron scattering with truncations of the weight

This plan is for a cloud session on the branch `dd-inelastic-scattering`. The goal is an inelastic amplitude for the scattering of two deuterons on the periodic cubic lattice, computed with every truncation of the weight that was developed for the operators `c`, including the separately evolved operators `c(t)`, and extracted with RESOS and with packets. The branch contains the interfaces and the tests. The functions
that raise `NotImplementedError` are written in this work.

## Decisions (Anthony, 2026-12-29)

1. **Channels.** `S = 2` with the breakup `dd -> d p n` first, and then `S = 0` with the rearrangement `dd -> t p` and `3He n`.
2. **Estimators.** RESOS and packets. The packets give `S_fi(E)` as the main result, and the probability of the final channel is a check from the same runs.
3. **Sources.** Two local pairs and two full deuterons are both tested, for every truncation where the memory permits it.
4. **No result ends the work.** The diagnostics below are reported, and all stages are carried out. A truncation or an estimator that is not accurate is recorded with its numbers.
5. The work on scattering with a cutoff of the weight, which was ended on 2026-12-26, is opened again for this purpose. The earlier results are not changed.

No open question blocks the work. If a detail is not fixed here, the session chooses the simplest form that passes the exact tests and records it in `PLAN.md`.

## Expected limits

These numbers are known before the work and are stated in the report.

- **Time.** The truncations have errors of about 10 percent up to 0.1 to 0.4 MeV^-1 (`PLAN.md`, "Pair operators with a mean field on the cubic lattice" and "Separate operators at weight 5 on the cubic lattice"). RESOS requires `epsilon T` of about 4 to 6, so that `epsilon` of about 10 MeV or more is expected to be accessible. The pair operators had transform errors of 2 to 7 percent at 10 MeV.
- **Packets.** The deuteron has the kinetic mass 2.23, 1.88, and 1.55 times `2m` at `a` = 4, 3, and 2 fm for the binding energy 2.2246 MeV. Two deuterons without an interaction require a time of about 2.5 to 4 times `r_0/v` for `S = 1` (`reports/dd_inelastic/free_packet_check.txt`), which is 4 to 6 MeV^-1 at `a = 4 fm` and `k = 0.3 fm^-1`, 1.3 to 2.6 at 3 fm and 0.5, and 0.5 to 0.9 at
  2 fm and 0.8. Therefore, the packets require longer times than those at which the truncations are accurate.
- **Box.** In boxes with `L = 6` the same free packets give `S` between 1.1 and 1.6 in place of 1, since the packets are not localized within the box. For `L a >= 48 fm` the result converges to 1 within about 10 percent. The four-nucleon problem is limited to `L <= 6`. The calibration in the section "Packets" is therefore required.
- **Spacing.** The breakup begins at 2.22 MeV. With the lattice masses this is `k a` of about 2.0 at 4 fm, 1.4 at 3 fm, and 0.8 at 2 fm (`k = sqrt(M_d E)/hbar`), so that the coarse lattices have large artifacts for `S = 2`.
- **Triton.** Its kinetic mass is 2 to 9 times `3m` (section "Triton"). The measured dispersion of every cluster is used.

## Before the work

1. Follow `PLAN.md`, "Rules for every cloud session", on the existing branch `dd-inelastic-scattering`. No new branch is created. Push the branch after every finished item, so that an interrupted session loses nothing. No pull request is opened.
2. Read in `PLAN.md` the sections "Four nucleons, exploratory calculations" (table of the channels), "Two deuterons with separately evolved operators of weight 5", and all sections from "Mean field propagation on a cubic lattice" to "RESOS estimator for two deuterons on the cubic lattice with exact correlators". Read Section V of `writeup/hamiltonian_basis_note.tex` and `writeup/nd_estimator_note.tex` for the
   LSZ reduction, and `PROPAGATION_OPTIMIZATIONS.md` before an engine is changed.
3. Read the docstrings of `rlm3d/cubic.py`, `rlm3d/dd_cubic.py`, `rlm3d/pair_cubic.py`, `rlm3d/separate_sparse.py`, `rlm3d/prop_cubic.py`, and `rlm3d/prop_mean_field.py`. The RESOS papers are not in the repository, and all formulas that are required are given here.
4. The three checks in `reports/dd_inelastic/` can be run in less than two minutes and are the reference for the formulas below.

## Definitions

### Hamiltonian and couplings

The Hamiltonian is that of `rlm3d/cubic.py`. With `g_1 = C_3S1/a^3`, `g_0 = C_1S0/a^3`, and `d = D/a^6`, two nucleons at one site have the energy

- `g_1` for `p+ n+` and `p- n-`, and `g_0` for `p+ p-` and `n+ n-`,
- `(g_1 + g_0)/2` for `p+ n-` and `p- n+`, with the exchange `(g_1 - g_0)/2` between `c^dag_{p+} c^dag_{n-} |0>` and `c^dag_{p-} c^dag_{n+} |0>`,

and every set of three different components at one site has the additional energy `d`. The signs `+` and `-` denote spin up and down.

`a_t` is fitted to the energy -2.2246 MeV of the deuteron on the infinite lattice (`coupling_for_binding`), and `a_s = -23.7 fm`. `D` is fitted to -8.48 MeV in the box of the calculation. The values with `a_t = 5.42 fm` are not used, except for the comparison with older data.

### Triton

The triton with spin up, `T = 1/2`, and the total momentum zero is

    |t> = L^(-3/2) sum_x sum_{y,z} [ a(y,z) p+^dag(x) n+^dag(x+y) n-^dag(x+z) + 2^(-1/2) b(y,z) p-^dag(x) n+^dag(x+y) n+^dag(x+z) ] |0>,

with `b(y,z) = -b(z,y)` and `sum a^2 + b^2 = 1`. The interaction acts as

    (H a)(y,z) = [g_1 delta(y) + (g_1 + g_0)/2 delta(z) + g_0 delta(y,z) + d delta(y) delta(z)] a(y,z) + 2^(1/2) (g_1 - g_0)/2 delta(z) b(y,0),
    (H b)(y,z) = (g_1 + g_0)/2 [delta(y) + delta(z)] b(y,z) + 2^(-1/2) (g_1 - g_0)/2 [delta(z) a(y,0) - delta(y) a(z,0)].

This form is implemented in `reports/dd_inelastic/triton_check.py` and agrees with the Hamiltonian of `cubic.py` in the space of three nucleons to `1e-8` MeV (`L` = 2 and 3, with and without `D`).

| `a` (fm) | `L` | `E_d` in the box (MeV) | `E_t` for `D = 0` (MeV) | `D/a^6` (MeV) | kinetic mass / `3m` |
|---|---|---|---|---|---|
| 4 | 4 | -2.48 | -14.78 | 7.06 | 9.1 |
| 4 | 5 | -2.31 | -14.77 | 7.02 | 9.2 |
| 3 | 4 | -2.94 | -23.01 | 17.38 | 4.3 |
| 3 | 5 | -2.52 | -22.99 | 17.09 | 5.0 |
| 2.5 | 4 | -3.46 | -31.08 | 28.91 | 2.4 |
| 2.5 | 5 | -2.81 | -31.05 | 27.76 | 3.4 |
| 2 | 4 | -4.48 | -45.66 | 59.97 | 1.0 |
| 2 | 5 | -3.42 | -45.61 | 49.37 | 1.9 |

The dependence of `D` and of the mass on `L` shows that boxes of 8 to 10 fm are too small. The triton with spin down follows from a flip of all spins, and 3He from the exchange of protons and neutrons.

### Channel states

`D^dag_m(P)` creates the exact bound state of the box with the total momentum `P` and the spin component `m`, with the pairs `p+ n+` for `m = 1`, `(p+ n- + p- n+)/sqrt(2)` for 0, and `p- n-` for -1. `TwoDeuterons` in `pair_cubic.py` contains the energies and wavefunctions for all `P`. The coefficients `c_{m m'}` of the spin are in `SPIN_COUPLING`.

- **`dd` and `dd0`.** `A^dag(P) = sum_m c_{m m'} D^dag_m(P) D^dag_m'(-P)`, which is even in `P`. Without the exchange of nucleons the norm of `A^dag(P) |0>` is 1 for `P != -P` and 2 for `P = -P` in the box (`P = 0` and the momenta at the edge of the Brillouin zone). The state of a shell with `n` momenta is the first quantized sum `n^(-1/2) sum_P |P, -P>`, i.e. `(2 n)^(-1/2) sum_P A^dag(P) |0>` with the sum over all momenta of
  the shell. Its norm is 1 for both cases. For `P = 0` this is `D_0^dag D_0^dag/sqrt(2)`, so that the factors 2 of `dd_cubic.py` are contained in the state.
- **`tp`.** `n^(-1/2) sum_q [t^dag(q) p^dag(-q) - 3He^dag(q) n^dag(-q)]/sqrt(2)` with the spins coupled to 0, which is the state with isospin 0. The relative sign and the phases of 3He are fixed by the isospin, and the test is that the state is an eigenstate of `T^2` with `T = 0` and is coupled to `dd0`. The orthogonal combination with `T = 1` is not coupled.
- **`dpn`.** `D^dag_1(-P)` times an exact state of `p+ n+` with the total momentum `P` other than the bound state. The states that are coupled by the contact interaction are the solutions of `1 = (g_1/L^3) sum_k 1/(E - e_k)`, and the remaining ones are free and vanish at equal positions. All of them are included, summed over the symmetries of the cube.

The channel energies are the sums of the energies of the clusters in the box. The states of different channels are not orthogonal, and their overlap is computed and not neglected.

### Sources

- **`local`.** `O = P(0) P(R)` with the pairs at one site, coupled to `S`, for one `R` of each set that is related by the symmetries of the cube (`TwoDeuterons.orbits`). For `S = 2` there is one product of four `c` for each `R != 0`. For `S = 0` there are six, and for `R = 0` they are the four nucleons at one site. The correlators with the fixed state `f` are linear in the source, so that sums over `R` are formed after the
  evolution. The function of `R` for a shell is `n^(-1/2) sum_P cos(P R)`, and the overlap of the local pair with the deuteron, `Z(P)^(1/2) = <0| P(P) D^dag(P) |0>`, is known exactly and is divided out. The remaining continuum of the pair is a systematic error of this source at finite `epsilon` and finite time. It is measured with exact correlators.
- **`deuteron`.** The operators contain the wavefunctions. For the pair operators and the Majorana propagation this requires no additional evolution. For the separate `c(t)` it is a sum over the positions of the four nucleons, with one evolution of the operators for each set of positions that is not related by translations and the symmetries of the cube. This is about 500 sets at `L = 3` and 6000 at `L = 4`. With the field
  `vacuum` one evolution for each position in the product is sufficient, since the operators at other sites are translations. The sets are sorted by their weight in the source, and those with the smallest weights are omitted up to a total of `1e-3` of the norm. The omitted weight is recorded.
- The evolved operator is always that of the two deuterons, and the fixed state `f` always contains the full wavefunctions. This is possible since `H` and the states are real, so that `C_fi(t) = C_if(t)`. No operator of the triton is evolved.

## Exact reference

`FourNucleons` in `rlm3d/dd_exact.py` extends `DeuteronPair` of `dd_cubic.py`. The first nucleon is at the origin, and one component has `L^9` elements.

- `S = 2`: `p+ p+ n+ n+`, with only `g_1`.
- `S = 0`: A = `p+ p- n+ n-`, B = `p+ p+ n- n-`, C = `p- p- n+ n+`. A has no symmetry under permutations, and B and C are antisymmetric in equal nucleons. In A the pairs have the energies of the section "Hamiltonian and couplings", and every set of three nucleons at one site has `d`. In B and C only the four pairs of a proton and a neutron interact, with `(g_1 + g_0)/2`, and `D` does not contribute. The exchange connects A with C for `p+ n-` at one
  site and A with B for `p- n+` at one site. The signs follow from the order of the operators and are tested.
- Memory for one vector in `complex128`: 0.03 GB for each component at `L = 5` and 0.16 GB at `L = 6`, i.e. 0.1 and 0.5 GB for `S = 0`. The block recursion stores two blocks of vectors, so that at `L = 6` the shells are divided into blocks that fit into 15 GB, or `complex64` is used after its error is measured at `L = 5`.

**Exact tests.** (1) `S = 2` against `DeuteronPair.apply` and the stored `data/explore_dd_cubic_*_B2.2246.npz`. (2) `S = 0` at `L = 2` against `NucleonBasis` with `hamiltonian_terms`, with `C_T` and `D` different from zero, for the spectrum and for the correlators. (3) The three components of a state with `S = 0` stay in `S = 0`. (4) The Trotter circuit against `NucleonBasis.compile(trotter_terms(p, dt))`.

## RESOS

With `z = E + i epsilon` relative to `2 E_d` and the phase `exp(2 i E_d t)` in `C`, `G_fi(z) = -i int_0^inf dt exp(i z t) C_fi(t) = <f| (z - H')^-1 |i>` for `H' = H - 2 E_d`. With `V_i |i> = (H' - E_i) |i>` and `V_f |f> = (H' - E_f) |f>`,

    (z - E_f)(z - E_i) G_fi = (z - E_f) <f|i> + <f| V_i |i> + <f| V_f (z - H')^-1 V_i |i>,

so that the amplitude is

    T_fi(z) = (z - E_f)(z - E_i) G_fi(z) - (z - E_f) <f|i>.

At `z = E_i = E_f` the forms with `V_i` and `V_f` are equal. For `f = i` and `<i|i> = 1 + x`, where `x` is the exchange, the subtraction contains the disconnected part `z - E_i` and the term `(z - E_i) x`, which is that of `dd_cubic.py`.

- **Finite time.** The disconnected part and the terms from `<f|i>` are integrated exactly, and only the connected correlator is set to zero after `T` (`PairAmplitude.T` with `t_max`). A result with the connected correlator set to zero at all times is given in every table (form `zero`).
- **Momentum of the energy.** The momenta of the box are not those of `z`. `T_fi` is interpolated in the variables `E_f(q)` and `E_i(q)` to the momenta `q_f(z)` and `q_i(z)`, separately for each index, with polynomials of degree 1 to 3 for `t_fi` (below). The spread between the degrees is an error of the estimator and is reported. `variable` and `interpolate` in `dd_estimator.py` contain a form with the singularity of the breakup.
- **Accuracy at finite `epsilon`.** `S` from `t(z)` and `rho(z)` with the complex `z` is given for `epsilon` of 2, 4, 10, and 20 MeV. No extrapolation in `epsilon` is applied to the main result.

## Normalization

The amplitude in the infinite volume is `t_fi = (L a)^3 T_fi/sqrt(n_f n_i)` for all channels with two clusters, since the states of the shells contain the symmetry of identical deuterons. With

    rho_c(E) = int d^3q/(2 pi)^3 delta(E - E_c(q)) = q^2/(2 pi^2 |dE_c/dq|),
    S_fi = delta_fi - 2 pi i sqrt(rho_f rho_i) t_fi,

the test at low energy is `t = 4 pi hbar^2 a_dd/M` and `S = 1 - 2 i q a_dd`. The dispersion is the energy of the clusters averaged over the angles (`dispersion` in `free_packet_check.py`). The inelasticity of `dd` is `1 - |S_ii|^2`. Below the breakup, `S` for `dd0` and `tp` is unitary, and `t^-1 = K^-1 + i pi rho` with a real symmetric `K` is the measure of its violation.

## Breakup

For `S = 2` the inelastic probability is determined in three ways.

1. `1 - |S_ii|^2` from the elastic amplitude.
2. The sum over the exact states of `dpn`,

       P(E) = 4 pi^2 rho_i ((L a)^3/n_i) sum_f |T_fi|^2 delta_eps(E - E_f),    delta_eps(x) = (epsilon/pi)/(x^2 + epsilon^2).

   For a channel with two clusters this sum gives `4 pi^2 rho_i rho_f |t_fi|^2 = |S_fi|^2`. Above 4.45 MeV the breakup into four nucleons is not contained in it.
3. `1 - sum_c P_c(t)` over the elastic channel from the probability of the packets.

The single amplitudes `T_fi` for `dpn` are the inelastic amplitudes of this channel, and those with the largest contributions are given.

## Packets

The packet `Phi_c(r) = u_c(r)/r` with `u = exp(-(r - r_0)^2/(2 w^2) -+ i k r)` has `G_c(q) = 4 pi int r dr [sin(q r)/(q r)] u(r)`, the coefficients `g_c(q) = sqrt(n) G_c(q)/(L a)^(3/2)` in the shells, and `eta_c(E) = sqrt(rho_c(E)) G_c(q_c(E))`. Then

    S_fi(E) = [2 pi eta_f(E)^* eta_i(E)]^-1 int dt exp(i E t) <Phi_f| exp(-i H' t) |Phi_i>,

where the incoming packet has the upper and the outgoing packet the lower sign. This form of the S matrix from correlators of packets is that of Tannor and Weeks (J. Chem. Phys. 98, 3884 (1993)). The session checks this reference before it is cited in a note.

- The correlators of the packets are sums over those of the shells. No additional propagation is required.
- `packet_check.py` tests the normalization for two coupled channels with a known S matrix. The elastic and the inelastic element agree within `4e-4`, including the phases.
- The integral begins at `t = 0`. The part with `t < 0` is negligible only if the packets are separated. It can be computed from `C_fi(-t) = C_fi(t)^*`, and its size is reported.
- **Calibration.** For every packet and window, `S_free` is computed with the energies of the shells and no interaction. Its difference from 1 is the error from the box and the window. The result is given without a correction and divided by `S_free` (elastic) or by `sqrt(S_free,f S_free,i)` (inelastic). A result with `S_free` below 0.5 in magnitude is given only without the division and is marked.
- **Channel probability.** `P_f(t) = sum_f |sum_i C_fi(t) g_i|^2/<Phi_i|Phi_i>`. After the collision it is compared with `int dE |eta_i|^2 |S_fi|^2/int dE |eta_i|^2`. The channels are not orthogonal while the clusters overlap, so that `P_f` is a probability only at late times.
- The parameters `(r_0, w, k)` are scanned on exact correlators for each box, and the same ones are used for all truncations. The starting values are those of `free_packet_check.py`.

## Truncations

The names are defined in `rlm3d/dd_truncated.py`. Each one is run for both sources and both channels.

| name | method | module | sizes |
|---|---|---|---|
| `majorana:4`, `:6`, `:8` | monomials with more operators are deleted, `local=None`, `replace=None` | `prop_cubic.py` | `L` = 2, 4 (3 without the translations) |
| `majorana-RULE:4`, `:6` | longer monomials are replaced after every rotation, for the rules `mean`, `first`, `rotated`, `merge` | `prop_mean_field.py` | `L = 2`, and 3 if the time permits |
| `separate:1`, `:3`, `:5` with `vacuum`, `separate`, `source`, `transition` | separate `c(t)` | `separate_sparse.py` | `L` = 2, 3, 4 |
| `pair:2`, `:3` with `none`, `second`, `both` | separate pairs | `pair_cubic.py` | `L` = 2, 3, 4 |
| ending `+half` | both operators are evolved for `t/2` | all of `HALF` | `L` = 2, 3 |

- **Control.** In `prop_cubic.py` the replacement `mean` is applied at the end of a group, where it is exact. With `k_max >= 4` it is the state of four nucleons and not a truncation. It is run once as a test of the source and the readout and is not listed as a result. The existing rules in `prop_mean_field.py` act after every rotation and are not exact.
- **Not included.** The closures of `probe_truncation.py` and `probe_rank3.py` act on a density operator in a nucleus. They have no form for the vacuum matrix element of four operators `c`.
- **Cutoff.** `delta` is at most `1e-5`, and one run with a smaller value is made for every method and size. The Trotter error is measured by comparison with the exact evolution with the same circuit and in continuous time.
- **Form `+half`.** `<0| O_f(t/2) O_i(-t/2)^dag |0> = sum_n u_n v_n` without a complex conjugation, where `u` and `v` are the amplitudes of `<0| O_f(t/2)` and `<0| O_i(t/2)` in the space of four nucleons, since `H` and the operators are real. For `f = tp` the operator `O_f` is a product of four `c` with the wavefunction of the triton, and only the separate operators are used.

### Changes of the engines

Every change is an option or a new class. The defaults and the stored results do not change, and the existing tests have to pass.

1. **`separate_sparse.py`, fixed state.** `vacuum_element` starts from one product of modes. `_apply` already accepts a list of states, so that an argument with the keys and amplitudes of a state is added. Exact test: against the sum of `vacuum_element` over the products at `L = 2`.
2. **`separate_sparse.py`, three-body coupling (`S = 0`).** The commutator with `D` generates the rank `R + 2` from the rank `R`. `_derivative` replaces only the rank `R + 1` and drops the rank `R + 2` without a record. In the rule `z - exp(-C) (1 - P_R) exp(C) z` every set of `n` contracted pairs has the factor

       (-1)^(n+1)          for the rank R + 1 and n >= 1  (present code),
       (-1)^n (n - 1)      for the rank R + 2 and n >= 2,

   as is checked in `packet_check.py`. Therefore, `_contract` receives a factor `-(n - 1)` for these terms. For the field `vacuum` they are deleted. Exact tests: three and four nucleons at one site with `D` against `separate_field.py`, whose general form contains all ranks, and against the state with the same circuit for a rank without a truncation.
3. **`pair_cubic.py`, spin (`S = 0`).** `PairField` contains only `p+` and `n+`. For `S = 0` the pair operator `c c` with the spin component `m` and the terms `c^dag c c c` contain all components that conserve the spin and the isospin. A general form with a component index on every leg is written first and tested against `separate_field.py` with clusters of two operators at `L = 2`. The density of the other pair contains the average over its spin component. For
   `D_0` it is not diagonal in the component only if the average is not taken, and the choice is recorded. The three-body coupling generates the rank 4 from the rank 2 and the rank 5 from the rank 3. With the field, the rule of item 2 is used.
4. **`prop_cubic.py`.** The sources are dictionaries with all positions. For `S = 2` at `L = 4` the state of two deuterons has about 4e6 products (5e5 after the translations are used), so that products below `1e-5` of the largest one are omitted, and the omitted weight is recorded.

## Order of the work

All stages are carried out. In each stage the smallest size is completed for all methods before the next one is started.

1. **Exact, `S = 2`.** `dd_channels.py` for `dd` and `dpn`, `dd_exact.py`, and `dd_amplitudes.py`. Runs with `a` = 2, 2.5, 3, and 4 fm and `L` = 3 to 6. **Diagnostic 1** (`window`): the inelasticity from the three ways of the section "Breakup" and from the packets, for the energies 1, 3, 5, 10, and 20 MeV, their dependence on `a`, `L`, and `epsilon`, and the change if the correlators are cut at `T` = 0.2, 0.4, and 1 MeV^-1.
2. **Truncations, `S = 2`.** All names of `TRUNCATIONS` and `HALF` and both sources at `L = 2`, then 3, then 4, with `a = 4 fm` first and `a` = 3 and 2 fm afterwards. The boxes `L = 2` test the code and are too small for scattering.
3. **Exact, `S = 0`.** `D`, the triton, `tp`, and the three components. **Diagnostic 2**: the same quantities, the unitarity below the breakup, and `T_fi = T_if` at the momenta of the energy.
4. **Truncations, `S = 0`.** The changes 2 and 3 of the engines, and then as in stage 2.
5. **Comparison.** A table of all truncations, a note in `writeup/` (skill `mimic`), and figures (skill `plotstyle`, `scripts/plot_dd_inelastic.py`): the error of `C_fi(t)`, and the inelastic amplitude with the exact one for both estimators.

A run that exceeds the memory or the time (`--seconds`) is saved up to its last complete step, its limit is recorded, and the next run is started. Slow parts that do not depend on each other are run at the same time with `NUMBA_NUM_THREADS` and `OMP_NUM_THREADS` set such that the number of cores is not exceeded.

## Results to report

- **Error of the correlators.** The error relative to the connected correlator at the same time, `t10` (the largest time with an error below 10 percent), and the errors of the transforms at `epsilon` of 2, 4, 10, and 20 MeV, as in `PLAN.md`, "Pair operators with a mean field on the cubic lattice", together with the record of the truncation.
- **Error of the inelastic amplitude.** Every amplitude is given with the exact one for the same box, source, `T`, `epsilon`, and packet, so that the error of the truncation is separated from that of the estimator. The form `zero` is always given. In earlier studies fits gave plausible values without an interaction.
- **Conclusion.** For each truncation the smallest `epsilon` and the largest `T` at which the inelastic amplitude has an error below 20 percent, or the statement that there is none.

| file | keys (the columns that identify a row) |
|---|---|
| `data/explore_dd_inelastic_couplings.csv` | `a, L` |
| `data/explore_dd_inelastic_exact_S<S>_a<a>_L<L>.npz` | states, energies, overlaps, and the block recursion or the correlators |
| `data/explore_dd_inelastic_window.csv` | `a, L, S, estimator, E, eps, T, packet, degree` |
| `data/explore_dd_inelastic_S<S>_a<a>_L<L>_<truncation>_<source>_dt<dt>_T<T>_del<delta>.npz` | correlators and the record |
| `data/explore_dd_inelastic_error.csv` | `a, L, S, truncation, source, dt, T, delta, final, initial` |
| `data/explore_dd_inelastic_amplitudes.csv` | the keys of the two previous tables |

The files are written with `ResultsFile` and `save_new`. Existing files in `data/` and `figures/` are not changed. The results are recorded in `PLAN.md` in the section "Inelastic scattering of two deuterons", the commands in `scripts/README.md`, and the open decision in `CLAUDE.md` is updated.

## Verification

- `python -m pytest tests/test_dd_inelastic.py`. The tests with the mark `todo` are the specification, and the mark is strict, so that it is removed when a function is written. If a test contains an error, it is corrected and the reason is recorded. Tests for the changes of the engines are added.
- `python -m pytest` before the last push. The files can be run in groups at the same time.
- Every number of the note is in a file that the note names.
