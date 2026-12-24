# Operator bases and frame changes for the truncated operator propagation

Report of the analyst for bases and frames. All scripts and logs of the tests are in
`reports/path_propagation/scripts/bases/`. Nothing was written into `/home/user/RESOS3D`.
Each statement is marked as **[derived]**, **[measured]** (with the script and the log), **[data]** (read from a file of the
repository), or **[conjecture]**.

## 0. Summary of the result

1. The failure of the Majorana propagation is a property of every operator basis that is orthonormal in the Hilbert-Schmidt
   inner product, and no rotation of the single-particle modes changes it. The part of `O(t)` that determines the vacuum correlator
   carries the fraction `2^-(N-A)` of the Hilbert-Schmidt weight. The only change of the letters that removes this is the normal
   ordering with respect to the vacuum, which is the basis `{1, c, c^dag, c^dag c}` of Stage 5.
2. In the normal-ordered basis the number of strings that survive the cutoff `delta` depends on the single-particle basis and
   on the interpolating operator. In the tests of this report the number of strings at equal error of the Fourier transform was reduced by
   factors of 2 to 10, and the factor increased when the lattice was refined. The scaling with `A` is not changed.
3. The connected parts of the states of three and four pairs are of order one in the toy systems of the repository
   (`|T_3|/|Psi_3| = 0.3` at a state time of 0.25 MeV^-1 and 0.6 at 1 MeV^-1). Therefore, a bounded (cumulant) form of the product of separately
   evolved operators does not give an accurate correlator there. This was tested and is a negative result.

## 1. Setup of the tests

The tests of Sections 2.2 and 3 use `rlm3d/factorized.py` (`FourNucleons`, two protons and two neutrons with spin up, `S = 2`,
`omega = 0`) with the coupling of `scattering_couplings`, the source `FourNucleons.source(k = 0.2, b = 4)`, `dt = 0.01 MeV^-1`,
`T = 1 MeV^-1`, and `epsilon = 4 MeV`, which are the parameters of `scripts/measure_dd.py`. The state is evolved exactly over `dt`
in the lattice basis. After every `dt` it is rotated into the basis of the cutoff, the amplitudes below `delta` (relative to
the norm of the source) are removed, and it is rotated back. This is the cutoff `cut = "step"` of `rlm3d/dd_propagation.py`.

- `kept` is the largest number of nonzero amplitudes divided by the number of amplitudes allowed by the symmetries in the lattice basis.
- `err_E` is the error of the Fourier transform of the connected correlator at the threshold of two deuterons, divided by its exact
  magnitude. This is the quantity of the table in `PLAN.md`, "Propagation of the product of four annihilation operators".
- Differences from the repository. The evolution between the cutoffs is continuous in time, and the coupling is `C(r_n)` and not
  `C(L, r_n)`. For `l_max = 1` and `N_r = 4` the lattice basis gives `kept = 0.985` at `err_E = 3.7` percent, compared with 0.95 at
  1 percent in `data/explore_dd_propagation.csv`. The rotation acts on all amplitudes, so the tests measure the accuracy at a
  given number of strings and not the cost.
- Sources. `point` is the source of the repository (two pairs, each at one point). `low` is the same source multiplied by
  `exp(-(H_pair - E_0)/5 MeV)` for each pair, where `H_pair` is the Hamiltonian of one proton and one neutron. It stands for an operator
  that contains the wavefunction of the deuteron (the proposal at the end of `PLAN.md`). The filter is used only to construct the operator.

## 2. Diagnosis

### 2.1 Majorana monomials

**D1. The vacuum sector is an exponentially small part of the Hilbert-Schmidt weight [derived, checked].** Every factor conserves the
particle number. Therefore, `O(t)` is a sum of blocks that map `n` nucleons to `n - A` nucleons, and `Tr(O^dag O)` of each block is
constant in time. For `O = c_a c_b`, the block of `n` nucleons has `Tr = C(N - 2, n - 2)`, and the sum over `n` is `2^(N-2)`. The
correlator is determined by the block with `n = A` alone, whose trace is 1. Its fraction of the weight is

    w_vac = 2^-(N-A),

which is 1/64 for 8 modes and `3e-24` for the settled size (`N = 80`). The same counting gives the dimension of the space in which
`O(t)` moves, `sum_n C(N, n) C(N, n + A) = C(2N, N - A)` without symmetries (8008 for 8 modes, compared with 28 pair states).
The script `majorana_diag.py` (log `majorana_diag_Nr2.log`) gives `sum |o|^2 = 0.2500` at all times for a source with `C(0) = 1`,
which is `2^(N-2)/2^N`.

**D2. The removed weight is of the size of the whole vacuum sector [data].** In `data/stage3_error.csv` (`l_max = 0`, `N_r = 2`,
`delta = 1e-4`, `t = 1`) the removed weight is `2.6e-3`, which is 1.0 percent of the total weight 0.25, and the error is 0.78. The
weight of the vacuum sector is 1.6 percent. A truncation that is controlled by the Hilbert-Schmidt norm can therefore remove the
complete signal. This explains the statement of `PLAN.md` that the removed weight does not indicate the error.

**D3. The readout is a sum with cancellations, and weight leaves the readable monomials [measured].** `majorana_diag.py`, 8 modes, 3S1,
`dt = 0.005`, no truncation. `s` is the number of singly occupied modes, and a monomial enters the readout only for `s = 2`.

| `t` (MeV^-1) | weight with `s = 2` | weight with `s = 4` | weight of the monomials in the readout | `abs(C)` | `sum abs(terms)` |
|---|---|---|---|---|---|
| 0.02 | 1.000 | 0.000 | 0.961 | 0.978 | 1.26 |
| 0.05 | 0.992 | 0.008 | 0.787 | 0.866 | 1.52 |
| 0.1 | 0.909 | 0.088 | 0.465 | 0.565 | 1.76 |
| 0.2 | 0.651 | 0.290 | 0.500 | 0.805 | 3.39 |

The readout contains 512 monomials for 2 pair amplitudes, i.e. each amplitude is a signed sum over the `2^(N-2) = 64` patterns of
doubly occupied modes for each of its 4 patterns of single indices. The number of patterns doubles with every mode, and each pattern
has a matrix element of magnitude one. The ratio of `sum abs(terms)` to `abs(C)` is 4.2 at `t = 0.2` for 8 modes. Its growth with `N` was not
measured, since the run without truncation requires `2^21` monomials for 12 modes.

**D4. Consequence for frames [derived].** A rotation of the modes (interaction picture with respect to `H_1`, eigenmodes of `H_1`,
natural orbitals, a Gaussian reference) is an orthogonal map of the Majorana operators. It conserves the length, the Hilbert-Schmidt
norm, and the decomposition into blocks of D1. Therefore, `w_vac` and the cancellations of D3 are the same in every such frame.
The cancellations are removed only by the letters `{1, n}` in place of `{1, 1 - 2n}`, which are not orthogonal, and
`<0| n = 0` then makes every string with `n` or `c^dag` invisible. This is the frame `b = z` of
`PROPAGATION_OPTIMIZATIONS.md`, Section 3.4, and the result of Stage 5. No further basis exists between the two that is closed on
fewer strings (Appendix A of the note, closure on the products of `A` annihilation operators).

**D5. The penalty is a cost and not the cause [data].** The failure is present at `l_max = 0`, where the penalty has no quartic
monomial (`data/rotation_counts.csv`), and the cutoff on the amplitudes has the same result for `omega = 0`
(`data/explore_dd_propagation.csv`). The penalty changes the number of rotations (576 and 9,216 per pair of radii for `l_max = 1` and 2).

### 2.2 Products of annihilation operators (amplitudes of `<0| O(t)`)

**D6. The cutoff removes few strings for three reasons [measured].**

- The point source contains all energies up to the cutoff of the lattice, and all strings allowed by the symmetries have
  amplitudes of similar size. With the `low` source the lattice basis requires `kept = 0.62` at `err_E = 1.6` percent in place of 0.95 at
  5.9 percent (`l_max = 1`, `N_r = 6`, Table 1).
- The errors of a cutoff in the lattice basis are slow in time. At equal `delta` the largest error in time is about the same in the
  lattice basis and in the eigenbasis of `H_1`, but the error of the Fourier transform at the threshold is smaller by a factor of 4 to
  25 in the eigenbasis (Table 1, `delta = 1e-3`, 3.7 against 0.15 percent for `N_r = 4`, 22 against 4.7 percent for `N_r = 6`). In the eigenbasis the
  removed amplitudes are those of strings far from the energy of the source, which oscillate with the difference of the energies and are averaged by the Fourier transform.
- The cutoff acts on the full amplitude, and the observable is the connected part. The ratio of the Fourier transforms of the full
  and the connected correlator is 6.4 and 9.7 for `N_r = 4` and 6 (`conn_4_point.log`, `conn_6_point.log`), and 6 to 20 in
  `PLAN.md`, "Errors of the correlators in the LSZ reduction".

**D7. The cutoff does not break the rotational symmetry in a relevant way [measured].** A cutoff that removes all values of `m` of one
shell configuration together has the same error as the cutoff on single amplitudes (3.7 percent at `delta = 1e-3`, 25 against 23
percent at `3e-3`, `variants.py shell`, `l_max = 1`, `N_r = 4`).

### 2.3 Products of separately evolved operators

**D8. The connected parts are of order one [measured].** `cumulant.py` uses `rlm3d/pair_powers.py`. Its exact correlators agree with
`data/explore_pair_powers_*.npz` to `3e-16`. With the generating function `exp(sum_k lambda^k T_k(t))` of the states
`Psi_N(t)/N!` of `N` pairs in the exterior algebra, `T_2 = (Psi_2 - T_1^2)/2` and `T_3 = Psi_3/6 - T_1^3/6 - T_1 T_2` are the connected
parts of two and three pairs.

| system | state time (MeV^-1) | `abs(T_2)/abs(Psi_2)` | `abs(T_3)/abs(Psi_3)` |
|---|---|---|---|
| `a = 2`, `l_max = 0`, `N_r = 8` and 12 | 0.1 | 0.22 | 0.03 |
| | 0.25 | 0.54 | 0.29 |
| | 1.0 | 0.79, 0.78 | 0.58, 0.57 |
| `a = 3`, `l_max = 0`, `N_r = 6` | 0.25 | 0.44 | 0.16 |
| | 1.0 | 0.78 | 0.59 |

The values do not depend on `N_r` between 8 and 12, since all pairs are created inside of one Gaussian of width 4 fm. The state of three pairs is
therefore not close to any function of the states of one and two pairs after a state time of about 0.25 MeV^-1 (a correlator time of 0.5 MeV^-1 in the form `half`).
The cutoff of the rank fails at the same time (`t_10 = 0.4` to 0.65 for rank 4 in `data/explore_pair_powers.csv`).
The lack of unitarity increases the error at late times, but it is not the reason why the error appears.

## 3. Proposals

Table 1. Cutoff `delta` on the amplitudes of two deuterons, `a = 2 fm`, `l_max = 1`. Each entry is `kept` → `err_E` in percent.
The mean of `kept` over the steps is given in parentheses where it was recorded. Logs `sp_4_*.log`, `sp_6_*.log`, `sp_8_low.log`
(script `basis_sparsity.py`).

| `N_r` (allowed) | source | lattice | eigenbasis of `H_1` | natural orbitals |
|---|---|---|---|---|
| 4 (2,040) | point | 0.68 → 23, 0.985 → 3.7, 1.0 → 0.34 | 0.45 → 5.7, 0.94 → 0.15 | 0.64 → 26, 0.997 → 0.7 |
| 4 | low | 0.65 → 6.5, 0.80 → 0.6 | 0.24 → 10, 0.47 → 1.8, 0.93 → 0.08 | 0.06 → 5.0, 0.20 (0.15) → 1.8, 0.79 → 0.15 |
| 6 (10,926) | point | 0.79 → 22, 0.95 → 5.9, 0.99 → 2.8 | 0.43 → 14, 0.58 → 4.7, 0.90 → 1.1, 0.95 → 0.3 | 0.87 → 17, 0.98 → 2.8 |
| 6 | low | 0.49 → 7.2, 0.62 → 1.6, 0.73 → 0.5 | 0.19 → 6.6, 0.30 → 2.3, 0.43 → 0.9 | 0.19 (0.06) → 6.8, 0.37 (0.14) → 2.3, 0.57 (0.28) → 0.4 |
| 8 (35,552) | low | 0.16 → 104, 0.31 → 19, 0.48 (0.44) → 2.2 | not computed (run stopped) | 0.15 (0.10) → 25, 0.30 (0.22) → 3.8 |

Table 2. Refinement of the lattice at a fixed wall of 16 fm, `l_max = 0` (logs `uv_a2_*.log`, `uv_a1_*.log`).

| `a` (fm), `N_r` (allowed) | source | lattice | eigenbasis of `H_1` | natural orbitals |
|---|---|---|---|---|
| 2, 8 (784) | low | 0.61 → 0.41 | 0.45 → 0.29 | 0.55 → 0.44 |
| 1, 16 (14,400) | low | 0.32 → 4.4, 0.775 → 0.39 | 0.046 → 1.0, 0.137 → 0.13 | 0.045 → 0.9, 0.147 → 0.15 |
| 2, 8 | point | 0.90 → 3.3, 1.0 → 0.46 | 0.92 → 0.25 | |
| 1, 16 | point | 0.53 → 5.5, 0.98 → 1.85 | 0.215 → 1.9, 0.86 → 0.12 | |

For an error of about 0.4 percent with the `low` source, the lattice basis requires 480 strings at `a = 2 fm` and 11,200 at `a = 1 fm`. The
eigenbasis requires about 350 and between 660 and 2,000. For the point source at 1.9 percent and `a = 1 fm` the numbers are 14,100 and 3,100.

### P1. Interpolating operators with a small range of energies

- **Definition.** The pair operators at a point are replaced by pair operators that contain the wavefunction of the deuteron in the
  same basis (the lowest state of two nucleons, or a sum of few low states), with the same center-of-mass functions. The stored object, the
  Trotter step, and the cutoff are unchanged. The amplitude is obtained with the LSZ reduction and the overlap `Z`, as for the neutron and the deuteron.
- **Cause addressed.** D6, first item.
- **Evidence [measured].** Table 1, rows `low` against `point` in the lattice basis (`N_r = 6`, 0.62 → 1.6 percent against 0.95 → 5.9 percent).
  The source also determines the gain of P2 and P3. `PLAN.md`, "Exact reference for two deuterons", proposes the same operators for the interpolation in the momentum.
- **Expected effect.** A factor of 1.5 to 2 in the number of strings at an error of 1 to 5 percent in the lattice basis at these sizes, and no change of the scaling.
- **Smallest experiment.** `scripts/measure_dd.py` with the amplitude of `pair_source` replaced by the product of two lowest states of
  `separate_pairs` (same sizes, `l_max = 1` and 2), compared with `DeuteronPairs.hamiltonian()`.
- **Risks.** The filter of this report is not the operator that would be used. The connected correlator of the `low` source is larger (0.39 to 0.99 of `C(0)`, against 0.16 to 0.40 for the point source),
  so that part of the gain is a larger signal. The estimator has to be derived for extended operators.
- **State vector.** The stored object is the same as in `rlm3d/dd_propagation.py` (amplitudes of products of `A` annihilation operators with a cutoff). The proposal changes the operator `O` and not the method.

### P2. Cutoff in the eigenmodes of `H_1` (strings in the interaction picture)

- **Definition.** The modes are `c_k = sum_n u_(n k)^l c_(n l m s t)`, where `u^l` are the eigenvectors of the radial matrix of `H_1` for each `l`. The labels `l, m`, spin,
  and isospin are kept, so that the conserved quantum numbers are the same. `H_1 = sum e_k n_k` gives a phase for each string and no new string. In the
  interaction picture the coefficients change only through `H_2`, with the phases `exp(i (E_K - E_K') t)` between the strings `K` and `K'`. The contact
  interaction is `sum_(n L M) v_(n L) P^dag_(n L M) P_(n L M)` with the pair operators `P_(n L M)` of `rlm3d/pair_blocks.py` written in the new modes.
  The stored object is the list of the products of `A` operators `c_k` with a coefficient above `delta`.
- **Cause addressed.** D6, second item. The cutoff removes strings by their distance in energy from the source, which is the variable of the estimator.
- **Evidence [measured].** Tables 1 and 2. At equal `err_E` the number of strings is smaller by a factor of about 2 at `a = 2 fm` (both sources) and by 4.5 (point)
  to about 8 (low) at `a = 1 fm`, `l_max = 0`. The error in time at equal `delta` is not smaller.
- **Expected effect.** The number of strings should become independent of the refinement of the lattice for sources with a small range of energies, up to the
  power-law part from the contact interaction **[conjecture, supported by Table 2 with two values of `a`]**. No change of the scaling with `A` or with the wall.
- **Cost [measured].** The contact interaction loses its locality in the radius. The number of nonzero matrix elements of one pair increases by the factor `N_r^3`
  (64, 216, 512 for `N_r = 4`, 6, 8, `connectivity.py`). With the separable form above, the factor is expected to be of order `N_r` **[conjecture]**. A gain in time requires
  that this factor is smaller than the reduction of the strings, which is not the case at `a = 2 fm`.
- **Smallest experiment.** `l_max = 0`, wall 16 fm, `a = 2` and 1 fm (784 and 14,400 amplitudes). The dictionary engine `rlm3d/prop_opbasis.py` is run with the fermion terms of the
  rotated Hamiltonian and `w_max = 4`, against `FourNucleons.evolve`. Reported are strings and term applications per step at equal `err_E`, at `epsilon = 4` and 1 MeV.
- **Risks.** The measured gain is for the Fourier transform at the threshold with `epsilon = 4 MeV` and `T = 1 MeV^-1`. At `epsilon = 1 MeV` the average over the
  oscillations is weaker for strings within a few MeV of the source. Not tested for `l_max = 2` and for `omega > 0`.
- **State vector.** Without the cutoff this is the state of `A` nucleons in a rotated single-particle basis. The proposal concerns only the propagation with the cutoff, and
  its benefit is the number of strings at fixed error. It is not a new method.

### P3. Frame of natural orbitals that follows the operator

- **Definition.** `O(t) = sum_K o_K(t) prod_k ctilde_k(t)` with `ctilde_k(t) = sum_j X_(j k)(t)^* c_j`, where `X(t)` contains, for each `l`, the eigenvectors of the one-body
  density matrix of `<0| O(t)` averaged over `m`. The frame is a Gaussian unitary transformation, and the coefficients obey the equation with the rotated Hamiltonian minus
  `i X^dag dX/dt`. This is the analog of the frame of StatePrep2D that follows the state (`PROPAGATION_OPTIMIZATIONS.md`, Section 3.4). In the test `X(t)` is
  computed from the truncated state at every step.
- **Evidence [measured].** Table 1. For the `low` source the mean number of strings is 2 to 3 times smaller than in the eigenbasis of `H_1` at equal error (`N_r = 6`, 0.14 against
  0.26 at 2.3 percent), and the largest number is about equal. For the point source there is no gain over the lattice basis. At `l_max = 0` and `a = 1 fm` it is equal to the eigenbasis. At `N_r = 8` the gain over the lattice basis is a factor of 1.6 to 2 (0.30 → 3.8 percent against 0.48 → 2.2 percent), and the eigenbasis was not computed.
- **Expected effect.** A further factor of up to 2 to 3 in the mean number of strings for operators with a small range of energies. **[conjecture]** for larger sizes.
- **Smallest experiment.** The experiment of P2 with the orbitals fixed over segments of 0.1 MeV^-1 and rotated between the segments with the exact one-body rotation of the strings (`w_max = 4` is conserved by a one-body rotation).
- **Risks.** The interaction in the rotated modes is dense and depends on time, as in P2. The rotation of a truncated list of strings between frames produces many strings and requires its own cutoff. The implementation is the largest of the proposals.
- **State vector.** As P2.

### P4. Strings coupled to a fixed total angular momentum

- **Definition.** The stored objects are the reduced coefficients of the products of `A` annihilation operators coupled to total `L = 0` (and antisymmetrized), in place of the
  coefficients of all values of `m`. For operators with `c^dag` (ranks of `c(t)` and of the pair blocks) the same coupling gives one reduced coefficient per
  set of radial and angular labels.
- **Evidence.** **[data]** `data/explore_dd_count.csv`. For `l_max = 6` and a wall at 12 fm the numbers are `6.4e7` (Fock basis with `M = 0`), `3.9e6` (`L = 0`), and `3.2e5`
  (all symmetries), which are factors of 17 and 200. **[measured]** The coupling does not reduce the error at an equal fraction of the strings (D7).
- **Expected effect.** An exact reduction of the stored coefficients by one to two orders of magnitude for `l_max >= 6`, and a factor of about 1.2 for `l_max = 1` (1,712 shell configurations for 2,040 amplitudes). The factor for the coefficients of rank 3 and 4 of the blocks was not computed.
- **Smallest experiment.** Count of the reduced coefficients of the ranks 2 to 4 of `rlm3d/pair_blocks.py` for `l_max = 1` and 2, compared with the columns `rank_3` and `rank_4` of `data/explore_pair_blocks.csv`.
- **Risks.** Recoupling coefficients in every factor of the step.
- **State vector.** For the products of `A` annihilation operators this is the basis of `rlm3d/exact4b.py`, which is an exact reference by decision. Only the application to the operators with `c^dag` is inside the scope.

### P5. Connected amplitude with a source term

- **Definition.** `<0| O(t) = A[<0| O_1(t) O_2(t)] + <0| T(t)`, where the first term is the antisymmetrized product of two separately evolved pairs (exact, two nucleons each).
  `T` obeys `i dT/dt = T H + A[O_1 O_2] V_inter`, where `V_inter` contains the contact terms between nucleons of different pairs. The source term is nonzero only for strings with two such nucleons at one radius.
  The cutoff is applied to `T` only, and the connected correlator is `<0| T(t) O^dag |0>` plus an exchange term of the product that is known exactly.
- **Cause addressed.** D6, third item.
- **Evidence [measured], `conn_prop.py`.** The connected part is not small at these sizes (`max |T|/|Psi| = 1.2`, 0.96, and 0.71 for `N_r = 4` and 6 with the point source and `N_r = 6` with the `low` source).
  In the lattice basis the cutoff on `T` is worse than the cutoff on the full amplitude (`N_r = 6`, point, 0.98 → 9.8 percent against 0.95 → 5.9 percent). In the natural orbitals of `T` with the `low` source it is better
  (0.057 → 7.9 percent and 0.25 → 1.3 percent, against 0.19 → 6.8 and 0.37 → 2.3 percent for the full amplitude).
- **Caveat of the test.** The source term of one step is of order `dt` and is removed if it is below `delta`. The result therefore depends on `dt` at fixed `delta`.
- **Smallest experiment.** The same script at a wall of 16 to 24 fm with `l_max = 0`, where `|T|/|Psi|` is expected to decrease, and with the cutoff applied every 10 steps.
- **State vector.** `T` has as many coefficients as the state of four nucleons. The proposal changes what the cutoff acts on.

### P6. Angular grid in place of `|l m>` (fallback of `CLAUDE.md`), for the number of terms only

- **Definition.** Modes `|r_n, Omega_q>` on `(l_max + 1)^2` directions. The contact interaction and the penalty are sums of `n_a n_b` (and spin exchange at one point), and all terms of `H_2` commute.
- **Evidence.** **[derived from `data/rotation_counts.csv`]** The number of quartic rotations at one radius is `14 (l_max + 1)^2`, i.e. 56 and 126 in place of 868 and 14,494 for `l_max = 1` and 2. The penalty is one diagonal phase per string in the basis `{1, c, c^dag, n}`.
  **[measured, `dvr_test.py`]** For `l_max = 1` (four tetrahedral directions, an exact rotation of the basis) the exact state has 13,152 nonzero amplitudes in place of 2,040, and the cutoff gives `err_E = 18` percent with 4.1 times the number of
  amplitudes of the `|l m>` basis.
- **Expected effect.** 15 to 115 times fewer rotations per step and 6 times more strings at `l_max = 1`. The loss increases with `l_max`, since the selection rules of `M` and parity are lost.
- **Recommendation.** Not for the number of strings. It is of interest only where the number of terms limits a calculation (the Majorana dictionary engine at `l_max >= 2`, one pion exchange with 170,240 monomials per pair of radii).
- **State vector.** A change of the single-particle basis. Its benefit for the propagation is the number and the commutation of the factors.

### P7. Records of the Majorana propagation that refer to the vacuum sector

- **Definition.** The Majorana propagation is kept as it is. In place of `sum |o|^2`, the record contains (a) the fraction `2^-(N-A)` of D1, and (b) for every removal the coherent sum
  `sum_A o_A <0| Gamma_A |pair>` of the removed monomials for each pair of modes, whose squared sum over the pairs is the norm of `<0| delta O`. A second study replaces the letter `n` in
  `rlm3d/prop_opbasis.py` by `n - x` and varies `x` from 0 (normal ordering) to 1/2 (the letters `{1, 1 - 2n}` with definite charge), with the readout `<0| (n - x) |0> = -x`.
- **Purpose.** This documents how the error depends on the reference occupation, which is the stated goal of the Majorana study. It does not make the Majorana propagation competitive (D4).
- **Evidence.** D1 to D3. Whether record (b) indicates the error is a **[conjecture]**. It is the direct first-order error and omits the later evolution of the removed part.
- **Smallest experiment.** 8 modes, `delta = 1e-4` and `1e-5`, comparison of record (b) and of `x = 0, 0.1, 0.25, 0.5` with the error against the exact reference.
- **State vector.** No. For `x = 0` with the removal of invisible strings it is the result of Stage 5.

## 4. Ideas that were tested and rejected

- **Cumulant (bounded) form of the product of pairs.** `Psi_3 ≈ T_1^3 + 6 T_1 T_2` and `Psi_4 ≈ T_1^4 + 12 T_1^2 T_2 + 12 T_2^2` (and `+ 24 T_1 T_3`), with exact `T_1`, `T_2`, `T_3`. **[measured, `cumulant.py`]**
  The order with `T_1` alone reproduces the rank 2 rows of `data/explore_pair_powers.csv` exactly. Error of the Fourier transform divided by the exact value, compared with rank 4 of the repository.

  | system | `N` | form | `epsilon = 8` | 4 | 2 | 1 MeV | largest error up to 4 MeV^-1 |
  |---|---|---|---|---|---|---|---|
  | `a = 2`, `N_r = 8` | 3 | `T_1, T_2` | 0.007 | 0.038 | 0.17 | 0.73 | 3.3 |
  | | 3 | rank 4 | 0.003 | 0.012 | 0.064 | 0.35 | 4.8 |
  | | 4 | `T_1, T_2` | 0.010 | 0.031 | 0.15 | 0.29 | 2.4 |
  | | 4 | `T_1, T_2, T_3` | 0.011 | 0.035 | 0.20 | 2.3 | 61 |
  | | 4 | rank 4 | 0.003 | 0.020 | 0.61 | 76 | 1.2e3 |
  | `a = 2`, `N_r = 12` | 4 | `T_1, T_2` | 0.010 | 0.033 | 0.098 | 0.23 | 0.69 |
  | | 4 | rank 4 | 0.003 | 0.016 | 0.19 | 2.0 | 26 |
  | `a = 3`, `N_r = 6` | 4 | `T_1, T_2` | 0.024 | 0.19 | 0.81 | 1.6 | 19 |
  | | 4 | rank 4 | 0.002 | 0.029 | 2.9 | 41 | 1.4e3 |

  The cumulant form has smaller errors at late times for four pairs, but it is less accurate than rank 4 for `epsilon >= 4 MeV`, it is not better than rank 2 at 1 MeV,
  and the next order increases the error. The reason is D8. Rejected for these systems. The ratios `|T_k|/|Psi_k|` are a test that should precede any product of separately evolved operators **[recommendation]**.
- **Correlator from `<0| O(t/2)` and its transpose with the cutoff on the amplitudes.** **[measured, `half_form.py`, `N_r = 4`]** No gain (`delta = 1e-3`, lattice 7.5 against 3.7 percent, eigenbasis 0.24 against 0.15 percent, at `kept` of 0.87 to 0.97). The state fills the allowed strings before `T/2`.
- **Fixed set of strings below a total energy of `H_1`.** **[measured, `variants.py ecut`]** Without a new tuning of the couplings the error is 30 percent with 97 percent of the strings (point) and 20 percent with 68 percent (low). The contact interaction at `a = 2 fm` couples all energies of the band.
- **Cutoff on shell configurations.** D7, no gain in the error.

## 5. Ideas that were rejected without a test

- **Interaction picture or exact rotation of `H_1` for the Majorana monomials.** D4. It removes the quadratic rotations and their Trotter error and does not change the weight of the vacuum sector.
- **Majorana monomials relative to a Gaussian reference other than the vacuum.** The reference of the correlator is the vacuum, for which the adapted letters are `{1, n, c, c^dag}`. P7 contains the scan of the reference as a study.
- **Jacobi coordinates.** They are not modes of a second-quantized basis. A calculation in them stores the state in relative coordinates and is outside the scope.
- **Oscillator basis with a cutoff on the total number of quanta of a string.** This is the only single-particle basis in which a cutoff on a weight of the string commutes with the Hamiltonian of the center of mass, which would address the open problem of the center of mass of the triton. The contact interaction is dense in it, the range in `r` requires about `(R/b)^2/2` quanta, and the stored object is the state of the no-core shell model. Outside the scope.
- **Dimer modes as elementary operators.** The contact interaction becomes a term `d^dag c c`, and strings `d d` are few. The weight of the bare dimer in the deuteron vanishes in the limit of zero range, so that a cutoff on the number of unpaired nucleons removes most of the state.
- **`omega = 0` with the analytic factor of the center of mass.** Already used in the exploratory calculations. It removes the rotations between different radii and does not change D6.

## 6. Ranked list

1. **P1**, operators with the wavefunction of the deuteron. Measured, small change of the code, and required for P2 and P3 to be effective.
2. **P2**, cutoff in the eigenmodes of `H_1`. Measured factors of 2 (at `a = 2 fm`) to 8 (at `a = 1 fm`) in the strings. The cost per string is the open question, and the first experiment is at `l_max = 0`.
3. **P4**, coupled strings for the operators with `c^dag`. An exact factor, known from the counts, with no effect on the error.
4. **P3**, natural orbitals. A further factor of 2 to 3 in the mean number of strings for P1 operators, with the largest implementation.
5. **P5**, connected amplitude with a source term, only together with P3 and at larger walls.
6. **P7**, records of the vacuum sector and the scan of `x` for the Majorana study.
7. **P6**, angular grid, only if the number of terms limits a calculation.

None of the proposals changes the scaling of the number of strings with `A`. The measured gains are factors of 2 to 10 at sizes of `2e3` to `3.6e4` amplitudes.

## 7. Limits of the tests

- Sizes. `l_max <= 1`, `N_r <= 8`, four nucleons, one value of `epsilon` (4 MeV) and `T` (1 MeV^-1), one energy (the threshold). The run for `N_r = 8` contains the natural orbitals and the lattice basis, and it was stopped before the eigenbasis of `H_1`. At this size the natural orbitals require about 1.6 to 2 times fewer strings than the lattice basis at equal error, which is less than at `N_r = 4` and 6.
- The cutoff was applied to an exactly evolved state after a rotation of all amplitudes. A propagation in the rotated basis with a Trotter step was not written.
- The `low` source is a filter of the point source and not the operator of P1.
- Interpolations between the measured values of `delta` were not fitted. The tables give the measured pairs.

## 8. Files

| script | content | logs |
|---|---|---|
| `majorana_diag.py` | D1 and D3 | `majorana_diag_Nr2.log` |
| `basis_sparsity.py` | cutoff in three bases, two sources | `sp_4_*.log`, `sp_6_*.log`, `sp_8_low.log`, `uv_*.log`, `sparsity_*.json` |
| `connectivity.py` | matrix elements of the contact interaction in two bases | `connectivity.log` |
| `conn_prop.py` | connected amplitude with a source term | `conn_*.log`, `conn_*.json` |
| `cumulant.py` | cumulant form for three and four pairs | `cumulant_*.json`, `cumulant_*.npz`, `cumulant_*.log` |
| `variants.py` | cutoff on shell configurations, fixed set in the energy | `variants_*.json` |
| `half_form.py` | form `half` with the cutoff | `half_4_*.log` |
| `dvr_test.py` | angular grid for `l_max = 1` | `dvr_4_point.log` |
| `show.py` | prints the rows of a log | |

All files are in `reports/path_propagation/scripts/bases/`. The scripts are run from this directory with `PYTHONPATH=/home/user/RESOS3D` and `OMP_NUM_THREADS=1`.
