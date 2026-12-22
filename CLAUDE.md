# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This directory contains no code yet. The project is in the goal-setting stage. There are no build,
test, or lint commands. Add them to this file when the first code is written. Do not start coding
before the open decisions below are settled with Anthony.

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
5. The time evolution is performed with Majorana-based Pauli path propagation. Determining how
   accurately and at what cost this method computes these correlators is one of the goals of the
   project.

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
   when Anthony asks.

## Environment

Python is the conda environment `stateprep` at `C:\Users\Work\anaconda3\envs\stateprep`
(Python 3.11, numpy, scipy, matplotlib, jupyter, quimb, qiskit). It is not on the Git Bash `PATH`.
Call it as `/c/Users/Work/anaconda3/envs/stateprep/python.exe` (Bash) or
`C:\Users\Work\anaconda3\envs\stateprep\python.exe` (PowerShell). Do not use the conda base
environment, the `C:\ProgramData\Anaconda3` install, or the Windows Store `python` alias. Ask before
installing or upgrading packages.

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
  basis. A discrete variable representation in angle, with the modes `|r, Omega_q>` on an angular
  quadrature grid, is kept as a fallback in case the number of terms in the `|r l m>` basis is too
  large.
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
- Center-of-mass penalty. The penalty is
  `H_pen = (m omega^2/2A) [sum_i r_i^2 + sum_{i != j} r_i . r_j]`, where the one-body term is
  exact (`r_n^2`, diagonal) and the two-body term is projected onto the truncated basis. The
  two-body term couples all pairs of radii and is expected to dominate the cost of the propagation.
  Therefore, at small basis sizes, it is compared with the case `omega = 0`, where the center of
  mass is free and its motion is divided out analytically. For a Gaussian center-of-mass source of
  width `b`, the factor is `(1 + i t/(M b^2))^(-3/2)`. With the penalty, `omega` is chosen in the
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
  in multipoles of `r_hat_1 . r_hat_2` up to `k = 2 l_max`. The estimator with one pion exchange,
  including the mixing of 3S1 and 3D1, is decided after the first milestone.
- Propagation and references. The method under study is Heisenberg propagation of `O(t)` as a sum
  of Majorana monomials, without any vacuum-aware pruning. In the single-mode basis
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
  `H_1` is quadratic (radial hopping, centrifugal term, one-body trap, and normal-ordering shifts)
  and `H_2` is quartic (contact, two-body penalty, and later one pion exchange). Contact terms at
  different radii commute. The constants from writing `1 - 2n` in Majorana form are tracked so that
  the vacuum energy is zero. The quadratic part is first Trotterized. Its exact application as an
  orthogonal rotation of the Majoranas is tried later as a variant.
- Truncation rule. Monomials are dropped if the magnitude of their coefficient is below `delta` or
  their Majorana length exceeds `k_max`. The discarded Hilbert-Schmidt weight is reported with every
  result. It does not bound the error of the vacuum correlator, so the comparison with the exact
  reference is the error measure. The branch coefficient is `sin 2 theta ~ dt/(m a^2)`, so `delta`
  and `dt` are scanned together.

## Open decisions

Settle these with Anthony before writing code, and record the outcome in this file.

- Language and library for the Majorana propagation (custom Python, custom Julia, or an existing
  package).
- Numerical parameters for the first milestone (`a`, `l_max`, `omega`, `b`, `epsilon`, `T`, `dt`,
  `delta`, `k_max`, and the wall position of the finite lattice used for the exact reference).
- Structure of the propagation engine (`PROPAGATION_OPTIMIZATIONS.md`, Section 4). One Trotter step
  contains a rotation for every monomial of `H_2`, so a scan of all stored monomials per rotation is
  not expected to be affordable. The handling of this (occupancy mask, monomials grouped by
  support, or expand and merge over blocks of commuting rotations) and the representation of a
  monomial (bit mask or sorted index list) are to be decided.
- File layout and data file naming.
