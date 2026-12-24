# Literature search: techniques for truncated operator (path) propagation

Date of the search: 2026-12-24. Scope: improvements of path propagation (Heisenberg evolution of an operator as a
truncated sum of Majorana monomials or of products of `{1, c, c^dag, c^dag c}`, including products of separately
evolved operators) for real-time vacuum correlators of few nucleons. Methods that replace path propagation are
mentioned only where one ingredient transfers.

## 0. How the sources were read (important for the reviewer)

- `WebFetch` could not reach `arxiv.org` in this session (the host is not in the allowed network domains). No paper was
  read in full text or on its abstract page. **Every literature claim below rests on the output of the search tool**,
  which returns titles, URLs, and a summary of the abstract and of text fragments of the indexed pages. In the reference
  list this level is called "search summary". Where the summary quoted a sentence of the paper, the reference list says
  "search summary with quoted fragment".
- Consequence: authors, titles, and arXiv numbers are verified against the search index. Numerical details of a method
  (thresholds, sizes, error values) are verified only as far as the summaries state them, and are marked where they are
  uncertain. Theorem statements were not checked.
- Statements labelled **[memory]** are recalled and were not verified online in this session.
- Statements labelled **[mapping]** are my own inference about how a technique applies to this project. They are not
  claims of the cited papers.
- Statements about the repository come from `CLAUDE.md`, `PROPAGATION_OPTIMIZATIONS.md`, and the sections of `PLAN.md`
  named in the task ("Results of Stage 3", "Results of Stage 5", "Results of Stage 4", and "Four nucleons, exploratory
  calculations" to the end).

## 1. Findings of the repository that the literature has to address

1. Majorana propagation with a coefficient cutoff `delta` or a length cap fails. The number of monomials saturates the
   group bound `2^k`, the vacuum correlator is a sum over many monomials with cancellations
   (`n = (1 + i gamma gamma')/2`), the error exceeds 10 percent after 4 of 200 steps at the settled size, the error
   depends on `delta/dt`, and the removed Hilbert-Schmidt weight does not indicate the error (0.003 for an error of 0.78).
   Truncation once per factor was better than after every rotation (0.44 against 0.78).
2. In the basis `{1, c, c^dag, c^dag c}` the products of `A` operators `c` close among themselves. The propagation is
   exact and is the evolution of `<0| O` in the space of `A` nucleons. A coefficient cutoff saves about 10 percent of
   the amplitudes at 1 percent error.
3. Products of separately evolved `c(t)` or `(c c)(t)` with a cutoff of the rank are short-time expansions. They are
   accurate up to `t` of about 0.2 to 0.5 MeV^-1 (`epsilon >= 4 MeV`), the error is unbounded at late times, and the
   blocks need 100 to 3000 times more coefficients than the state. The estimator needs `epsilon` of about 1 MeV, which
   is `T = 4 MeV^-1`. A truncated exponent (`K_2`, `K_3`) is unitary and accurate for short segments but stores the
   full state.

For orientation **[mapping]**: the hopping energy is `J = 1/(2 m a^2)`, which is 5.2 MeV at `a = 2 fm` and 20.7 MeV at
`a = 1 fm` (with `hbar^2/m = 41.47 MeV fm^2`). The evolution times `T = 1` to `4 MeV^-1` are therefore 5 to 80 hopping
times. The published Majorana propagation of Fermi-Hubbard quenches reports accuracy up to about 4 hopping times
(Section 2.2).

## 2. Techniques

### 2.1 Dirac propagation: exact cutoff at the particle number (confirms Stage 5)

- **Reference.** Naidu, D'Anna, Pérez-Salinas, Nys, Carrasquilla, "Dirac Propagation for Simulating Fermionic
  Observables under Particle-Number-Conserving Unitaries", arXiv:2611.32902 (24 Nov 2026).
- **Technique.** The observable is expanded in strings of Dirac operators (`c`, `c^dag`) and propagated in the
  Heisenberg picture under number-conserving gates. The summary quotes the abstract: "strings with weights above the
  total particle number can be discarded without incurring any error in the final expectation value", and the cutoff
  "bounds the number of retained strings polynomially in the number of modes at fixed particle number, including for
  interacting dynamics". Number-conserving Gaussian (and Clifford) unitaries are treated exactly, and the weight of a
  string is fixed under Gaussian unitaries.
- **Regime and limits.** Local (sparse) observables in a state of fixed particle number. The exact definition of the
  weight ("Dirac weight", "j-weight" per sector) and the benchmarks were not visible in the summaries.
- **Mapping [mapping].** This is the published form of the result of Stage 5 (`w_max = A` is exact). For the vacuum
  correlator the retained strings are the amplitudes of `<0| O`, so the paper does not reduce the cost below the
  state of `A` nucleons. Two ingredients may transfer: (i) the explicit formulas for interacting gates and the exact
  Gaussian step, to be compared with Appendix A of the project note; (ii) the bookkeeping per particle-number sector
  for an operator that contains `c^dag` (the separately evolved `c(t)` and `(c c)(t)`, whose ranks are the weights of
  that paper).
- **First experiment.** None needed for the correlator. Compare the gate formulas with `rlm3d/prop_opbasis.py`, and
  cite the paper where the result of Stage 5 is written up.

### 2.2 State-aware truncation of Majorana monomials: count unpaired Majoranas, never truncate paired ones

- **References.**
  - D'Anna, Nys, Carrasquilla, "Majorana string simulation of nonequilibrium dynamics in two-dimensional lattice
    fermion systems", arXiv:2511.02809, Phys. Rev. B (DOI 10.1103/f6mn-jc3r).
  - Miller, Holmes, Salehi, Chakraborty, Nykänen, Zimborás, Glos, García-Pérez, "Simulation of Fermionic circuits using
    Majorana Propagation", arXiv:2503.18939.
  - Santona et al. (author list not verified), "Hardware-Efficient Ground-State Preparation using Variational
    Imaginary-Time Majorana Evolution", arXiv:2610.01954 (only its truncation rule is used here, the method is
    imaginary time).
  - Schultheis, Kaldenbach, "Classical Simulation of Fermionic Quantum Circuits using Excitation Propagation",
    arXiv:2612.19244.
  - Begušić, Chan, "Real-time operator evolution in two and three dimensions via sparse Pauli dynamics",
    arXiv:2409.03097 (xSPD, the qubit analog: discard terms with many `X` and `Y` factors).
- **Technique.** A Majorana monomial has a nonzero expectation value in a Fock state only if every Majorana is paired
  with its partner on the same mode. D'Anna et al. therefore use two truncations: a coefficient cutoff
  (`epsilon = 1e-5`, after each gate) and a cutoff `S` on the number of *unpaired* Majoranas. The summary states that
  hopping terms change the number of unpaired operators and leave the weight unchanged, and that the interaction
  increases the weight and preserves the number of unpaired operators. Because a second-order Trotter layer changes the
  unpaired count by two in its interior, the cutoff is relaxed to `S' = S + 2` inside each layer. The paper of Santona
  et al. uses "paired acceptance": the length cutoff applies only to unpaired monomials, and paired monomials are kept
  at any length (with blockwise truncation, `w* = 6`). Excitation Propagation states that fully paired monomials are
  never truncated. Miller et al. truncate by monomial length and argue that the backflow from long to short monomials
  is quadratically suppressed.
- **Regime and limits.** Fermi-Hubbard quenches from Fock states, local observables. D'Anna et al. report accuracy to
  about 4 hopping times in 1D with the strong coefficient truncation. A hardware paper (arXiv:2510.26300) reports that
  one observable of a 2D Fermi-Hubbard experiment "cannot be captured by Majorana propagation" with length thresholds up
  to 10. One of the summaries states that convergence with the thresholds is a better proxy for the accuracy than the
  lost l2 norm (the paper of origin of this sentence was not pinned down; it agrees with the Stage 3 finding).
- **Mapping [mapping].** The vacuum is a Fock state. For a source with `A` operators `c`, a monomial contributes to
  the correlator only if exactly `A` modes carry a single Majorana and every other mode carries none or both
  (`PROPAGATION_OPTIMIZATIONS.md`, Section 3.1). The Stage 3 scans used the total length `k_max` and `delta`, which is
  the rule of Miller et al. and not the state-aware rule. The analog of `S` is a cap on the number `u` of singly
  occupied modes, `u <= A + 2 s`, with no cap on the modes that carry both Majoranas (the factors `1 - 2n` that
  produce the cancellations). The reason this can work better than `k_max`: the long monomials that are required for
  the cancellation have `u = A` and many paired modes, and `k_max` removes them, while a monomial with `u = A + 2 j`
  needs at least `j` hopping rotations, each with a factor of order `dt`, to return to `u = A`. The cap is not exact
  in the Majorana basis (monomials with `u > A` feed back into `u = A`), and it does not reduce the number of
  monomials with `u = A`, which is the part that saturates. The expected outcome is a better error per stored monomial
  than `k_max`, and not a cost below the Dirac basis.
- **First experiment.** Dictionary engine, `l_max = 0`, `N_r = 2` and 3 (8192 monomials at `N_r = 2`), 3S1. Compare at
  equal stored monomials: (a) `delta` alone, (b) `k_max`, (c) cap on `u` with `s = 0, 1, 2` and no cap on paired modes,
  (d) the same with the relaxed cap inside a step, each with truncation per rotation, per factor, and per step.
  Report the error of the correlator at `t = 0.1` and 1 and the peak number of monomials. This also settles the open
  decisions "truncation parameters" and "position of the truncation" with a rule from the literature.

### 2.3 Apply a number-conserving factor in one step, and truncate per block

- **References.** Schultheis, Kaldenbach, arXiv:2612.19244; D'Anna et al., arXiv:2511.02809 (relaxed cutoff inside a
  layer); Santona et al., arXiv:2610.01954 (blockwise truncation).
- **Technique.** Excitation Propagation uses the identity `G^3 = G` of a fermionic excitation generator, so that
  `exp(-i theta G) = 1 - i sin(theta) G + (cos(theta) - 1) G^2`, and works in a basis of excitation operators and
  control operators and their products. The summary states that it needs one backpropagation step "regardless of the
  fermionic excitation order". One summary also quotes the caution that strings above a threshold "might recombine to
  produce lower-degree strings" when the truncation follows every single rotation.
- **Regime and limits.** Circuits of fermionic excitation gates (chemistry ansatz circuits). Majorana-weight thresholds
  up to 10 because of memory. Quantitative results were not visible.
- **Mapping [mapping].** The grouped factors of the Trotter step (terms on the same four modes,
  `n_b (c^dag_a c_c + h.c.)`, and `n_a n_b`) are excitation generators and controlled excitations. In the Majorana
  engine each factor is a sequence of rotations whose intermediate results do not conserve the particle number, and
  Stage 3 found a smaller error with truncation per factor but a growth of the rows inside the density factor. The
  closed form applies the whole factor to a monomial at once, so that no intermediate monomial is stored or
  truncated. The basis "excitation and control operators" is close to `{1, c, c^dag, c^dag c}`, which is independent
  support for the choice made in Stage 5.
- **First experiment.** In the dictionary engine, apply one four-mode factor by the closed form and compare the peak
  rows and the error with the sequence of rotations at `l_max = 0`, `N_r = 3`, and at `l_max = 1`, `N_r = 1`, where the
  density factor exceeded `4e5` rows.

### 2.4 Readout-aware error theory (why the Hilbert-Schmidt weight fails, and what to use)

- **Reference.** Bhandari, Kottmann, Bärligea, "A Readout-Aware Theory of Approximate Heisenberg Propagation",
  arXiv:2610.26222.
- **Technique.** Approximate propagation is described as a weighted transfer from the observable to a readout defined
  by the state on a commutator graph. The central result ("delayed observability") gives conditions under which the
  error contributions vanish at low orders in the propagation time, which gives error estimates that depend on the
  readout and not on the operator norm. Tested in symmetry-adapted coordinates.
- **Regime and limits.** A theory paper with tests on small symmetric models. Details not visible.
- **Mapping [mapping].** It is the general statement behind Section 2.2: a discarded monomial matters only through
  its path back to the monomials with `u = A`, and the order in `dt` of that path is a truncation criterion. A direct
  use is an importance rule `|coefficient| x (bound on the return amplitude)` in place of `|coefficient|`. The
  importance rule with the adjoint of a previous evaluation gave the smallest error per string in the StatePrep2D
  engine (`PROPAGATION_OPTIMIZATIONS.md`, Section 6).
- **First experiment.** Part (c) of the experiment of Section 2.2 is the simplest form. A second form: in the scan at
  `l_max = 0`, `N_r = 2`, record for every removed monomial its `u` and its later exact contribution (available from the
  run without truncation), and test whether `u` predicts the contribution better than the coefficient.

### 2.5 Guarantees for weak interactions (explains the regime in which Majorana propagation works)

- **References.**
  - Facelli, Fawzi, Fawzi, "Fast convergence of Majorana Propagation for weakly interacting fermions",
    arXiv:2601.05226.
  - Facelli, Fawzi, Fawzi, Rouzé, Slezak, Stilck França, "Fast convergence of propagation algorithms for open quantum
    systems", arXiv:2610.06769.
  - Zhao, Marvian, Tong, "Efficient Classical Simulation of Weakly Interacting Fermion Dynamics", arXiv:2608.19448.
  - Chen, Rouzé, et al., "Convergence of the Cumulant Expansion and Polynomial-Time Algorithm for Weakly Interacting
    Fermions", arXiv:2512.12010 (thermal quantities, listed for completeness).
- **Technique and regime.** For `H = H_0 + u V` with `H_0` quadratic, Majorana propagation with Trotter steps and
  truncations finds a low-degree approximation of the evolved observable when one exists, with runtime
  `N^{O(log(t/eps))}` for `t <= t_max(u)` and the error in the *normalized Frobenius norm*. `t_max` is of order
  `log(1/u)` in the first paper and is extended to order `1/u` in the second (from a quoted fragment). Zhao et al. give
  a polynomial algorithm for a local observable for `lambda |t|^{2D+1} = O(1)` on a `D`-dimensional lattice, from the
  convergence of the perturbative expansion in the Heisenberg picture, with ideas of diagrammatic Monte Carlo.
- **Mapping [mapping], regime mismatch.** These results do not apply here, for two reasons. (i) The error is in the
  Frobenius norm, which is an average over all states, and the correlator is a vacuum matrix element. This is the
  measured failure (removed weight 0.003, error 0.78). (ii) The interaction is not weak. The contact is tuned to a
  bound state at -2.22 MeV or to a scattering length of -23.7 fm, the expansion in the interaction is the Born series
  of the few-body problem, and it does not converge at the times `T = 4/epsilon` that are needed. The papers are
  useful as the statement of where Majorana propagation is expected to work, which is the complement of this
  problem. They also show that the quadratic part is harmless: one summary (arXiv:2605.04025) states that Majorana
  propagation is exact without truncation for the free model because the operator complexity does not grow.
- **First experiment.** A control run of the Stage 3 scan with the couplings multiplied by a small factor (for
  example 0.1 and 0.01), to confirm that the error at fixed stored monomials falls with the coupling. This documents
  that the failure is a property of the regime and not of the implementation.

### 2.6 Extension of the correlator in time from accurate short-time data

- **References.**
  - Kemper, Jha, Bachhar, Toga, Guerrero Perez, Mayhall, "Efficient computation of real-time correlators using Pauli
    Propagation", arXiv:2607.24924.
  - Gambetta, Wang, Santos, "Maximum-Entropy Extension of Quantum Correlation Functions from Short Real-Time Dynamics",
    arXiv:2610.03696.
  - Erpenbeck et al., "Compact representation and long-time extrapolation of real-time data for quantum systems using
    the ESPRIT algorithm", arXiv:2506.13760, Phys. Rev. B 113, 115129 (DOI 10.1103/8vzv-y74m).
  - Bachhar, Jain, Jha, Kemper, Mayhall, "Sampling Pauli-Propagated Operators with Neural Quantum States",
    arXiv:2612.17286 (application of the first paper).
- **Technique.** Kemper et al. state that the growth of the number of Pauli strings beyond short times is the main
  limit of Pauli propagation for time-ordered two-point correlators, and they combine accurate short-time data with an
  extension in time that uses a positivity condition (a positive-semidefinite Toeplitz/Vandermonde structure, according
  to secondary summaries) and the dominance of a few frequencies. Gambetta et al. use Burg's maximum-entropy principle
  (an autoregressive all-pole model) for scalar and matrix-valued correlators and state that additional correlation
  functions can replace simulation time. Erpenbeck et al. fit sums of complex exponentials (ESPRIT), compare with
  linear prediction and dynamic mode decomposition, and give a criterion for whether the short-time data contain
  enough information.
- **Regime and limits.** Spin models (1D and 2D Heisenberg) with spectra dominated by a few frequencies. The methods
  are data-driven extrapolations, and the criterion of Erpenbeck et al. exists because the extrapolation can fail.
- **Mapping [mapping].** This addresses the binding constraint of the separately evolved products: they are accurate
  for `t` up to about 0.5 MeV^-1, and the estimator needs 4 MeV^-1. The diagonal correlator
  `<0| O exp(-i H t) O^dag |0>` is a positive-definite function of `t`, so the positivity condition holds, and the
  matrix of correlators for several sources (the momenta of the interpolation, the `0s`, `1s`, `0d` states) is the
  matrix-valued case. Two cautions. First, the extension is a post-processing of the output of the propagation and
  not a propagation method. It is in scope because it changes the time that the propagation has to reach. Second,
  the repository found that the information at `epsilon >= 4 MeV` does not give the scattering length through fits in
  the complex energy, with an amplification of the errors by a factor of 20 or more in the LSZ reduction. An
  extension from 0.5 to 4 MeV^-1 is an extrapolation by a factor of 8 for a spectrum that is a discretized continuum
  near a threshold, which is not the regime of a few frequencies. A failure is therefore possible, and the test is
  cheap and decisive.
- **First experiment.** No new propagation. Take the exact correlators that exist as Lanczos coefficients (two
  nucleons, `data/explore_nd_lanczos_*.npz`, `data/explore_dd_reference_*.npz`), keep `t <= t_max` for
  `t_max = 0.5, 1, 2 MeV^-1`, add errors of `1e-4`, `1e-3`, and `1e-2`, extend with ESPRIT, with the autoregressive
  model, and with the positive-semidefinite extension, apply the estimator at `epsilon = 1` and 2 MeV, and report the
  error of the amplitude against the full correlator. Use the matrix-valued form with the sources that already exist.
  The result states the `t_max` and the accuracy that a propagation method has to reach, which is the target for all
  other items.

### 2.7 Bounded resummations of products of separately evolved operators

The products of rank-truncated operators are unbounded at late times. The literature on truncated hierarchies reports
the same behavior and the following cures.

- **Cumulant (exponential) form of a correlator from time-dependent coupled cluster.** Vila, Rehr, Kas, Kowalski, Peng,
  "Real-time coupled-cluster approach for the cumulant Green's function", arXiv:2006.07477 (J. Chem. Theory Comput. 16,
  6983); Peng et al., "Exploring the exact limits of the real-time equation-of-motion coupled cluster cumulant Green's
  functions", arXiv:2406.00989 (J. Chem. Phys. 161, 204102). The Green's function is written as an exponential of a
  cumulant, and the cumulant is the solution of coupled first-order nonlinear differential equations for the cluster
  amplitudes. The second paper shows that the original ansatz is not exact in the limit of the expansion and
  proposes a double ansatz. Tested on core-hole Green's functions of small molecules and on Anderson models with three
  and four sites.
- **Time-dependent coupled cluster for nuclei.** Pigg, Hagen, Nam, Papenbrock, "Time-dependent coupled-cluster method
  for atomic nuclei", arXiv:1205.4002 (Phys. Rev. C 86, 014308); Bonaiti, Balos, Godbey, Hagen, Papenbrock, Woodward,
  "Computing nuclear response functions with time-dependent coupled-cluster theory", arXiv:2510.19940. The second
  paper obtains response functions of 4He and 16O from the Fourier transform of a transition moment evolved in real
  time, which is the closest published nuclear calculation to the present estimator. It is a method for a state with a
  reference determinant.
- **Unitary forms.** "Observables and Anti-Hermitian Generators in Time-Dependent Unitary Coupled Cluster Theory",
  arXiv:2608.20194 (authors not verified): a time-dependent anti-Hermitian cluster operator, unitary evolution, and
  conserved norm. Kvaal, Pedersen, et al., "The time-dependent bivariational principle", arXiv:2410.24192: the
  standard formulation can become ill defined. A paper on vibronic coupled cluster (arXiv:2312.14164) reports that the
  non-unitary single exponential diverged in norm and energy and that a unitary parametrization conserved both.
- **Truncated hierarchies of density matrices.** Akbari et al., "Challenges in Truncating the Hierarchy of
  Time-Dependent Reduced Density Matrices Equations", arXiv:1204.4395; Krönke, Schmelcher, "The BBGKY hierarchy for
  ultracold bosonic systems", arXiv:1712.00819 and 1712.00821; Wang, Principi, "A Majorana Formulation of
  Time-Dependent Two-Particle Reduced-Density-Matrix Dynamics", arXiv:2609.23993. Truncated hierarchies have an
  exponential-like instability that starts at the truncation order and propagates to lower orders. The cures are a
  reconstruction of the next order from cumulants, a purification or positivity projection that conserves the energy,
  and corrected equations of motion. Wang and Principi report that the projection introduces an effective
  irreversibility that affects the long-time dynamics.
- **Cluster (Ursell) operators and the pair-product form.** Fuchs, Holzmann, Laloë (Eur. Phys. J. B 25, 463,
  arXiv:cond-mat/0109265) and Grüter, Laloë, et al. (Ursell operators): the many-body evolution operator is expanded
  in connected `k`-body operators obtained from exact few-body evolutions. Yan, Blume, "Incorporating exact two-body
  propagators for zero-range interactions into N-body Monte Carlo simulations", arXiv:1508.00075 (Phys. Rev. A 91,
  043607): the pair-product approximation with the exact two-body propagator is exact for two particles, its leading
  error is from three-body correlations, it is valid for short time steps, and the authors suggest its use in real
  time. (That paper is imaginary time and Monte Carlo. Only the propagator form is used here.)
- **Short-time nature of cluster expansions.** Wild, Alhambra, "Classical simulation of short-time quantum dynamics",
  arXiv:2210.11490: the cluster expansion of the evolved operator and of the Loschmidt echo converges below a finite
  time, and for local observables an analytic continuation extends the result beyond the radius of convergence.
  Numerical linked cluster expansions for dynamics (arXiv:1710.07696, arXiv:1901.02909) are reliable up to a maximum
  time that increases with the cluster size.
- **Mapping [mapping].**
  1. The pair-product form is the `K_2` exponent that the repository tested, and the literature agrees with its
     result (an improved short step, limited by three-body correlations).
  2. The cluster form in the Schrödinger picture has not been tested. The bra of `N` pairs is written as the
     antisymmetrized sum over partitions of products of exact connected amplitudes: one pair (two nucleons), two
     connected pairs (the connected part of the exact state of four nucleons), and so on. Every factor is a state
     evolved by an exact unitary, so the sum is bounded at all times, in contrast to the product of rank-truncated
     Heisenberg operators. This is option (2) of the plan ("an exponential of the connected parts") in a concrete
     form. Its error is the connected amplitude of three pairs, which includes a nucleon that interacts with several
     pairs in sequence. I expect that it removes the growth by orders of magnitude at late times and that it is not
     accurate at `epsilon = 1 MeV` for three or four pairs in a small volume. Neither expectation is from the
     literature for this system.
  3. The cures of the density-matrix hierarchies (positivity, purification) apply to density matrices of a many-body
     state and have no direct analog for the vacuum amplitudes. The analog would be a projection of the truncated
     block onto operators that act as an isometry on the sectors up to the retained rank. This is my speculation.
  4. The time-dependent coupled-cluster form with amplitudes that are evolved in the system of `N` pairs (and not
     taken from the isolated two-pair problem) includes disconnected products exactly and is the systematic version
     of item 2. It stores amplitudes of four nucleons for a system of `2N` nucleons. Its equations are nonlinear, the
     norm is not conserved in the standard form, and the papers above report instabilities for strong dynamics.
- **First experiment.** With `rlm3d/pair_powers.py` at `a = 2 fm`, `l_max = 0`, `N_r = 8`, three and four pairs: build
  the cluster form of item 2 from the exact one-pair and two-pair amplitudes and compare with the rank-4 product in the
  same table (largest error up to 4 MeV^-1, and the Fourier error at `epsilon = 8, 4, 2, 1 MeV`). The rank-4 values to
  beat are 0.35 (three pairs) and 76 (four pairs) at 1 MeV. If the cluster form is bounded and inaccurate, the
  nonlinear form of item 4 is the next test at the same size.

### 2.8 Symmetry merging and symmetry-adapted operator bases

- **References.** Teng, Chang, Rudolph, Holmes, "Leveraging Symmetry Merging in Pauli Propagation", arXiv:2512.12094;
  Bhandari et al., arXiv:2610.26222 (propagation in permutation-orbit and translation-cycle coordinates).
- **Technique.** Strings related by a symmetry of the circuit and of the observable have equal coefficients, so only
  one representative of each orbit is propagated. The space is reduced by the size of the orbits, and the meeting
  abstract reports improved stability under truncation.
- **Regime and limits.** Discrete symmetries (translations, permutations) of spin models.
- **Mapping [mapping].** The symmetries here are rotations, spin, isospin, parity, and the exchange of identical
  nucleons. For the dictionary engine the discrete operations (`m -> -m`, exchange of the spin or isospin labels) give
  orbits of size 2 to 8 for an invariant source. For the continuous groups the analog is an operator basis coupled to
  good angular momentum, as in the J-scheme of the in-medium SRG **[memory]**. The repository has the numbers for the
  state of four nucleons (6.4e7 with `M = 0`, 3.9e6 with total angular momentum zero, 3.2e5 with all symmetries at
  `l_max = 6`, wall 12 fm). The untested case is the separately evolved blocks: `(c c)(t)` at rank 4 is a tensor
  operator with fixed `L`, `S`, `T`, and by the Wigner-Eckart theorem only the reduced coefficients are independent.
  The blocks need 100 to 3000 times more coefficients than the state, so a reduction by one to two orders of
  magnitude changes that comparison.
- **First experiment.** A count only (as `scripts/count_four_nucleons.py`): the number of reduced coefficients of the
  rank-3 and rank-4 parts of `(c c)(t)` at `l_max = 1` and 2 for `N_r = 3` to 5, compared with the uncoupled counts of
  `data/explore_pair_blocks.csv`.

### 2.9 Integrators without Trotter steps in operator space

- **References.** Hagan, "Simulating Quantum Dynamics with GPU-Accelerated Pauli Propagation Beyond Trotter",
  arXiv:2612.15253. Loizeau, Peacock, Sels, PauliStrings.jl, arXiv:2410.09654 (taken from the list in
  `PROPAGATION_OPTIMIZATIONS.md`, not verified in this session).
- **Technique.** The Trotter circuit is replaced by a Jacobi-Anger (Chebyshev) expansion of the exponential of the
  Liouvillian `L O = [H, O]`. The error decreases as `log(1/eps)` in the number of terms, and the truncation cutoff is
  the only parameter. On a 1D Heisenberg model at `t = 6` the summary reports 2.2 to 6.3 times lower error than
  second-order Trotter at three of five step sizes and up to 2.6 times higher error at the other two.
- **Regime and limits.** Spin chains on a GPU. The gain is mixed.
- **Mapping [mapping].** Stage 3 found that the error depends on `delta/dt`, because the truncation follows each of
  many rotations with angles of order `dt`. With a polynomial of the Liouvillian the truncation follows each
  application of the full commutator, and there is no `dt`. The number of applications is of the order of the
  spectral width times `T`, which is comparable to the number of Trotter steps, so the cost per unit time is similar.
  It removes the Trotter error and the coupling of `delta` and `dt`. It does not change the number of monomials that
  the operator contains, which is the limitation of the Majorana basis.
- **First experiment.** Dictionary engine, `l_max = 0`, `N_r = 2` and 3: Chebyshev propagation of the Majorana operator
  with a cutoff after each commutator, compared with the Trotter runs of `data/stage3_error.csv` at equal peak rows.

### 2.10 Randomized truncation and error bars

- **References.** Rudolph et al., "Pushing beyond the memory barrier in propagation algorithms with randomization",
  arXiv:2610.28845; Angrisani et al., "Classically estimating observables of noiseless quantum circuits",
  arXiv:2409.01706 (Monte Carlo estimate of the mean squared error of a truncation); Rudolph, Jones, Teng, Angrisani,
  Holmes, "Pauli Propagation: A Computational Framework for Simulating Quantum Systems", arXiv:2505.21606 (truncation
  by coefficient, weight, frequency, and number of sine factors; merging of paths).
- **Technique.** Unbiased sampling of paths with resampling to a memory budget, merging, and a small controlled bias.
  The authors report that more memory per run is better than averaging runs, and that the mean squared error of the
  unbiased sampling changes from polynomial to exponential growth with the depth. The sine-count ("small-angle")
  truncation of the review drops a path with more than a given number of sine factors, which for small angles is a
  truncation in the order of `dt`.
- **Regime and limits.** Circuits of moderate depth. The variance grows exponentially for deep circuits.
- **Mapping [mapping].** The circuit here has 200 to 800 steps with thousands of rotations each, and the correlator is
  a sum with cancellations, so a large variance is expected. The use is the one recorded in
  `PROPAGATION_OPTIMIZATIONS.md`, Section 3.3: an error bar for the cutoff. The sine-count truncation is not useful by
  itself, since the evolution to `T` needs all orders in `dt`. It is useful as the measure of the distance from the
  set `u = A` in Section 2.2.
- **First experiment.** Low priority. Stochastic rounding at `l_max = 0`, `N_r = 2`, eight seeds, compared with the
  deterministic error.

### 2.11 Frame changes (brief, the second analyst covers them)

- **References.** Pérez, "State-adapted generalized mean-field projections for Pauli propagation of Heisenberg
  dynamics", arXiv:2609.12840; Pérez, Wójtowicz, Kost, Plenio, arXiv:2610.22069; Pineda-Jiménez et al. (author list not
  verified), "Pauli propagation in adaptive local frames", arXiv:2611.11647; Shrikhande, Bachhar, Rodríguez-Jiménez,
  Valeev, Mayhall, "Pauli propagation enables fast classical simulation of strongly correlated quantum systems",
  arXiv:2511.21651 (PRX Quantum 7, 043022; a double-bracket flow in the Pauli basis); Begušić, Hejazi, Chan,
  "Simulating quantum circuit expectation values by Clifford perturbation theory", arXiv:2306.04797 (Clifford
  interaction picture); Hackl, Kehrein, "Unitary perturbation theory approach to real-time evolution problems",
  arXiv:0809.3524; Thomson et al., "Unraveling long-time quantum dynamics using flow equations", arXiv:2308.13005;
  Morris, Parzuchowski, Bogner, "The Magnus expansion and the in-medium similarity renormalization group",
  arXiv:1507.06725.
- **Points that transfer [mapping].** (i) The adaptive-frame paper separates the complexity into an occupation part
  that no local frame removes and a part that a frame removes, with gains of a factor of 2 to 10. For fermions the
  free frame change is a Gaussian unitary, which both the Majorana and the Dirac papers treat exactly. The eigenbasis
  of the one-body part `H_1` makes the free evolution a phase on each mode, without branching. (ii) Hackl and Kehrein
  avoid errors that grow with time by a truncation of a time-independent unitary transformation in place of the
  evolved operator. The few-body analog is an effective Hamiltonian with induced three-body terms removed. It is
  Hermitian, so the evolution is unitary and bounded, and it is related to the `K_2`, `K_3` exponent of the
  repository. The Magnus form keeps the transformation unitary under truncation.

### 2.12 Operator growth at low density (supporting argument)

- **Reference.** Chen, Gu, Lucas, "Many-body quantum dynamics slows down at low density", arXiv:2007.10352 (SciPost
  Phys. 9, 071).
- **Content.** An operator size defined at finite chemical potential grows at a rate that vanishes algebraically with
  the charge density.
- **Mapping [mapping].** It supports weights that are defined relative to the state (Sections 2.1, 2.2, 2.4) and
  explains why the Majorana length, which is defined at infinite temperature, is the wrong measure for a vacuum
  correlator. No experiment.

## 3. Considered, not applicable (one line each)

- Dissipation-assisted operator evolution and its fermionic form (Rakovszky, von Keyserlingk, Pollmann,
  arXiv:2004.05177; arXiv:2310.16043; Kuo, Ware, Lunts, Hafezi, White, arXiv:2311.17148; backflow, arXiv:2111.09904;
  diameter truncation, Holden-Dye et al., arXiv:2606.28313): built for hydrodynamic transport at infinite temperature,
  where the backflow from long operators is exponentially small. Here the long monomials carry the cancellation, and a
  soft cutoff in the rank stores the same ranks as a hard one.
- Operator-space matrix product states (Sandesara, Decker, Mendl, "MPS Compressed Majorana Propagation",
  arXiv:2612.23522): a tensor-network method. The one transferable remark is that the products of `1 - 2n` that defeat
  the sparse Majorana dictionary are product operators, which is the reason the basis with `c^dag c` as one letter is
  compact.
- Recursion method in operator space (Ermakov, Lychkovskiy, arXiv:2512.23678) and Krylov methods: for a vacuum
  correlator the inner product is that of the state, and the method becomes the Lanczos recursion of the exact
  reference.
- Hybrid Schrödinger-Heisenberg evaluation (review arXiv:2505.21606; Propaq, arXiv:2609.07730; Hu, Ermakov, Talochka,
  Wu, Lychkovskiy, arXiv:2611.30192): the form `half` of the repository already is this split. The Schrödinger part
  of those papers is a state method.
- Equivalence of the Heisenberg and Schrödinger pictures under length truncation (Chakraborty, Miller, et al.,
  arXiv:2603.23444, Appendix C according to the summary): propagating the state as a Majorana sum gives nothing new.
- Thermal and imaginary-time propagation (arXiv:2602.04878, arXiv:2610.01954 as a method): imaginary time is excluded.
- Perturbative sampling for weak interactions (arXiv:2608.19448) and diagrammatic Monte Carlo: Monte Carlo, and the
  wrong regime.
- Cumulant closures of operator averages (QuantumCumulants.jl, arXiv:2105.01657; "The Cumulants Expansion Approach",
  arXiv:2511.20115): closures for expectation values in many-body states, with no rigorous convergence.
- Top-K truncation, operator backpropagation with an error budget (arXiv:2502.01897 **[memory]**), LOWESA
  (arXiv:2308.09109 **[memory]**): variants of the coefficient cutoff that Stage 3 covers.
- Software for speed (monoprop, arXiv:2610.21000; PADO-Pauli, arXiv:2610.17755): for the analyst of the code
  efficiency. They do not change the number of monomials.
- No publication was found that applies Pauli or Majorana propagation to few-nucleon systems, to vacuum correlators
  of a dilute system, or to scattering observables. The nearest items are the time-ordered correlators of spin models
  (arXiv:2607.24924) and a benchmark entry on hadron propagation in an SU(2) lattice gauge theory (not a paper).

## 4. Ranked list of what to test

1. **State-aware truncation of the Majorana engine (Sections 2.2 to 2.4).** Cap on the unpaired count with unlimited
   paired modes, truncation per block, and the closed form of a number-conserving factor. Reasons: it is the rule that
   the published Majorana calculations use and that Stage 3 did not test, it addresses the two open decisions of
   Stage 3, it runs on the existing dictionary engine at `l_max = 0`, and it answers goal 5 (accuracy and cost of
   Majorana propagation) with the best available rule. Expected: a clear gain over `k_max` and `delta`, and no gain
   over the basis `{1, c, c^dag, c^dag c}`.
2. **Extension of the correlator in time (Section 2.6).** Reasons: it is the only technique found that attacks the gap
   between the times at which the products of separately evolved operators are accurate (0.5 MeV^-1) and the time the
   estimator needs (4 MeV^-1), it needs no new propagation code, and the exact correlators for the test exist. Risk:
   the spectrum near the threshold is dense, and the earlier fits at a large `epsilon` failed. The test gives the
   required `t_max` in either case.
3. **Bounded cluster form of the product (Section 2.7, item 2, then item 4).** Reasons: it is the concrete form of the
   open option "exponential of the connected parts", the ingredients (exact amplitudes of one and two pairs) exist,
   and it removes the mechanism of the unbounded error. Risk: bounded and still inaccurate at `epsilon = 1 MeV`.
4. **Symmetry-adapted coefficients of the separately evolved blocks (Section 2.8).** Reasons: a count is sufficient to
   decide, and the blocks are currently 100 to 3000 times larger than the state.
5. **Chebyshev propagation in operator space (Section 2.9).** Reasons: it removes the coupling of `delta` and `dt` and
   the Trotter error, and it is a small change of the dictionary engine. It does not address the number of monomials.
6. **Control run at weak coupling (Section 2.5) and stochastic rounding (Section 2.10).** Reasons: both are cheap and
   document the regime of validity and the error of the cutoff. Neither improves the method.

General conclusion of the search: the published successes of Pauli and Majorana propagation are for local observables,
short or moderate times (a few hopping times), weak interactions or noise, and errors measured in a norm averaged over
states. The present problem has a vacuum matrix element, a non-perturbative interaction, and 5 to 80 hopping times. The
literature supports the state-aware weights that the project already found (the Dirac basis), and it offers no method
that stores fewer coefficients than the state of `A` nucleons with a controlled error at late times.

## 5. Reference list

Level of reading for all entries: **search summary** (see Section 0), with "quoted" where the summary contained a
quoted fragment of the paper. No abstract page or full text was opened, because `arxiv.org` was not reachable with
`WebFetch`.

| # | Authors (as verified) | Title | Identifier and URL | Level |
|---|---|---|---|---|
| 1 | Miller, Holmes, Salehi, Chakraborty, Nykänen, Zimborás, Glos, García-Pérez | Simulation of Fermionic circuits using Majorana Propagation | arXiv:2503.18939, https://arxiv.org/abs/2503.18939 | search summary |
| 2 | D'Anna, Nys, Carrasquilla | Majorana string simulation of nonequilibrium dynamics in two-dimensional lattice fermion systems | arXiv:2511.02809, https://arxiv.org/abs/2511.02809, DOI 10.1103/f6mn-jc3r | search summary, quoted |
| 3 | Facelli, Fawzi, Fawzi | Fast convergence of Majorana Propagation for weakly interacting fermions | arXiv:2601.05226, https://arxiv.org/abs/2601.05226 | search summary, quoted |
| 4 | Chang, Thanasilp, Holmes, Cerezo | The cost of simulating classically tractable quantum circuits and dynamics | arXiv:2609.11847, https://arxiv.org/abs/2609.11847 | search summary (resource comparison of quantum and classical simulation, not a propagation technique) |
| 5 | Naidu, D'Anna, Pérez-Salinas, Nys, Carrasquilla | Dirac Propagation for Simulating Fermionic Observables under Particle-Number-Conserving Unitaries | arXiv:2611.32902, https://arxiv.org/abs/2611.32902 | search summary, quoted |
| 6 | Schultheis, Kaldenbach | Classical Simulation of Fermionic Quantum Circuits using Excitation Propagation | arXiv:2612.19244, https://arxiv.org/abs/2612.19244 | search summary, quoted |
| 7 | Santona et al. (not verified) | Hardware-Efficient Ground-State Preparation using Variational Imaginary-Time Majorana Evolution | arXiv:2610.01954, https://arxiv.org/abs/2610.01954 | search summary |
| 8 | Chakraborty, Miller, Nykänen, Salehi, Tarocco, Pavošević, and three more | Scalable quantum circuit generation for iterative ground state approximation using Majorana Propagation | arXiv:2603.23444, https://arxiv.org/abs/2603.23444 | search summary |
| 9 | Sandesara, Decker, Mendl | MPS Compressed Majorana Propagation | arXiv:2612.23522, https://arxiv.org/abs/2612.23522 | search summary |
| 10 | not verified (Quantinuum collaboration) | Fermionic dynamics on a trapped-ion quantum computer beyond exact classical simulation | arXiv:2510.26300, https://arxiv.org/abs/2510.26300 | search summary, quoted |
| 11 | Hartnett et al. | Fast, accurate, high-resolution simulation of large-scale Fermi-Hubbard models on a digital quantum processor | arXiv:2605.04025, https://arxiv.org/abs/2605.04025 | search summary, quoted |
| 12 | Facelli, Fawzi, Fawzi, Rouzé, Slezak, Stilck França | Fast convergence of propagation algorithms for open quantum systems | arXiv:2610.06769, https://arxiv.org/abs/2610.06769 | search summary, quoted |
| 13 | Zhao, Marvian, Tong | Efficient Classical Simulation of Weakly Interacting Fermion Dynamics | arXiv:2608.19448, https://arxiv.org/abs/2608.19448 | search summary |
| 14 | Chen, Rouzé, et al. (with Chan, Ying, Tong) | Convergence of the Cumulant Expansion and Polynomial-Time Algorithm for Weakly Interacting Fermions | arXiv:2512.12010, https://arxiv.org/abs/2512.12010 | search summary |
| 15 | Rudolph, Jones, Teng, Angrisani, Holmes | Pauli Propagation: A Computational Framework for Simulating Quantum Systems | arXiv:2505.21606, https://arxiv.org/abs/2505.21606 | search summary, quoted |
| 16 | Begušić, Chan | Real-time operator evolution in two and three dimensions via sparse Pauli dynamics | arXiv:2409.03097, https://arxiv.org/abs/2409.03097 | search summary |
| 17 | Begušić, Hejazi, Chan | Simulating quantum circuit expectation values by Clifford perturbation theory | arXiv:2306.04797, https://arxiv.org/abs/2306.04797 | search summary |
| 18 | Angrisani et al. | Classically estimating observables of noiseless quantum circuits | arXiv:2409.01706, https://arxiv.org/abs/2409.01706 | search summary |
| 19 | Rudolph and three coauthors | Pushing beyond the memory barrier in propagation algorithms with randomization | arXiv:2610.28845, https://arxiv.org/abs/2610.28845 | search summary |
| 20 | Teng, Chang, Rudolph, Holmes | Leveraging Symmetry Merging in Pauli Propagation | arXiv:2512.12094, https://arxiv.org/abs/2512.12094 | search summary |
| 21 | Bhandari, Kottmann, Bärligea | A Readout-Aware Theory of Approximate Heisenberg Propagation | arXiv:2610.26222, https://arxiv.org/abs/2610.26222 | search summary |
| 22 | Kemper, Jha, Bachhar, Toga, Guerrero Perez, Mayhall | Efficient computation of real-time correlators using Pauli Propagation | arXiv:2607.24924, https://arxiv.org/abs/2607.24924 | search summary |
| 23 | Bachhar, Jain, Jha, Kemper, Mayhall | Sampling Pauli-Propagated Operators with Neural Quantum States: Real-Time Correlations and Excitation Spectra of 2D Quantum Magnets | arXiv:2612.17286, https://arxiv.org/abs/2612.17286 | search summary |
| 24 | Gambetta, Wang, Santos | Maximum-Entropy Extension of Quantum Correlation Functions from Short Real-Time Dynamics | arXiv:2610.03696, https://arxiv.org/abs/2610.03696 | search summary |
| 25 | Erpenbeck and eight coauthors | Compact representation and long-time extrapolation of real-time data for quantum systems using the ESPRIT algorithm | arXiv:2506.13760, https://arxiv.org/abs/2506.13760, DOI 10.1103/8vzv-y74m | search summary |
| 26 | Hagan | Simulating Quantum Dynamics with GPU-Accelerated Pauli Propagation Beyond Trotter | arXiv:2612.15253, https://arxiv.org/abs/2612.15253 | search summary |
| 27 | Pérez | State-adapted generalized mean-field projections for Pauli propagation of Heisenberg dynamics | arXiv:2609.12840, https://arxiv.org/abs/2609.12840 | search summary |
| 28 | Pérez, Wójtowicz, Kost, Plenio | Generalized m-body mean-field projections for classical simulation of d-dimensional Heisenberg-picture dynamics | arXiv:2610.22069, https://arxiv.org/abs/2610.22069 | search summary |
| 29 | Pineda-Jiménez et al. (not verified) | Pauli propagation in adaptive local frames | arXiv:2611.11647, https://arxiv.org/abs/2611.11647 | search summary |
| 30 | Shrikhande, Bachhar, Rodríguez-Jiménez, Valeev, Mayhall | Pauli propagation enables fast classical simulation of strongly correlated quantum systems | arXiv:2511.21651, https://arxiv.org/abs/2511.21651, DOI 10.1103/kq3v-whcq | search summary |
| 31 | Hu, Ermakov, Talochka, Wu, Lychkovskiy | Combining Schrödinger and Heisenberg Evolution to Extend Quantum Many-Body Simulations | arXiv:2611.30192, https://arxiv.org/abs/2611.30192 | search summary |
| 32 | not verified | Propaq: A Python package for Heisenberg Propagation | arXiv:2609.07730, https://arxiv.org/abs/2609.07730 | search summary |
| 33 | Rakovszky, von Keyserlingk, Pollmann | Dissipation-assisted operator evolution method for capturing hydrodynamic transport | arXiv:2004.05177, https://arxiv.org/abs/2004.05177 (Phys. Rev. B 105, 075131) | search summary |
| 34 | von Keyserlingk, Pollmann, Rakovszky | Operator backflow and the classical simulation of quantum transport | arXiv:2111.09904, https://arxiv.org/abs/2111.09904, DOI 10.1103/PhysRevB.105.245101 | search summary |
| 35 | not verified | The ballistic to diffusive crossover in a weakly-interacting Fermi gas (fermionic DAOE) | arXiv:2310.16043, https://arxiv.org/abs/2310.16043 | search summary |
| 36 | Kuo, Ware, Lunts, Hafezi, White | Energy diffusion in weakly interacting chains with fermionic dissipation-assisted operator evolution | arXiv:2311.17148, https://arxiv.org/abs/2311.17148 | search summary |
| 37 | Holden-Dye, Marvell, Mills, Turner, Pal | Diameter truncated operator evolution | arXiv:2606.28313, https://arxiv.org/abs/2606.28313 | search summary |
| 38 | Chen, Gu, Lucas | Many-body quantum dynamics slows down at low density | arXiv:2007.10352, https://arxiv.org/abs/2007.10352, DOI 10.21468/SciPostPhys.9.5.071 | search summary |
| 39 | Ermakov, Lychkovskiy | Symbolic recursion method for strongly correlated fermions in two and three dimensions | arXiv:2512.23678, https://arxiv.org/abs/2512.23678 | search summary |
| 40 | Vila, Rehr, Kas, Kowalski, Peng | Real-time coupled-cluster approach for the cumulant Green's function | arXiv:2006.07477, https://arxiv.org/abs/2006.07477 | search summary |
| 41 | Peng, Pathak, Panyala, Vila, Rehr, Kowalski | Exploring the exact limits of the real-time equation-of-motion coupled cluster cumulant Green's functions | arXiv:2406.00989, https://arxiv.org/abs/2406.00989 | search summary |
| 42 | Pigg, Hagen, Nam, Papenbrock | Time-dependent coupled-cluster method for atomic nuclei | arXiv:1205.4002, https://arxiv.org/abs/1205.4002 (Phys. Rev. C 86, 014308) | search summary |
| 43 | Bonaiti, Balos, Godbey, Hagen, Papenbrock, Woodward | Computing nuclear response functions with time-dependent coupled-cluster theory | arXiv:2510.19940, https://arxiv.org/abs/2510.19940 | search summary |
| 44 | not verified | Observables and Anti-Hermitian Generators in Time-Dependent Unitary Coupled Cluster Theory | arXiv:2608.20194, https://arxiv.org/abs/2608.20194 | search summary |
| 45 | Kvaal, Pedersen, and coworkers | The time-dependent bivariational principle: Theoretical foundation for real-time propagation methods of coupled-cluster type | arXiv:2410.24192, https://arxiv.org/abs/2410.24192, DOI 10.1021/acs.jpca.4c07417 | search summary |
| 46 | not verified | Time dependent Vibrational Electronic Coupled Cluster (VECC) theory for non-adiabatic nuclear dynamics | arXiv:2312.14164, https://arxiv.org/abs/2312.14164 | search summary |
| 47 | Akbari et al. (not verified) | Challenges in Truncating the Hierarchy of Time-Dependent Reduced Density Matrices Equations: Open Problems | arXiv:1204.4395, https://arxiv.org/abs/1204.4395 | search summary |
| 48 | Krönke, Schmelcher | The BBGKY hierarchy for ultracold bosonic systems (I and II) | arXiv:1712.00819 and 1712.00821, https://arxiv.org/abs/1712.00819 | search summary, quoted |
| 49 | Wang, Principi | A Majorana Formulation of Time-Dependent Two-Particle Reduced-Density-Matrix Dynamics | arXiv:2609.23993, https://arxiv.org/abs/2609.23993 | search summary |
| 50 | Fuchs, Holzmann, Laloë | (Ursell operators, cluster expansions in dense quantum systems) Eur. Phys. J. B 25, 463 (2002) | arXiv:cond-mat/0109265, https://arxiv.org/abs/cond-mat/0109265 | search summary (title not verified) |
| 51 | Yan, Blume | Incorporating exact two-body propagators for zero-range interactions into N-body Monte Carlo simulations | arXiv:1508.00075, https://arxiv.org/abs/1508.00075 (Phys. Rev. A 91, 043607) | search summary, quoted |
| 52 | Wild, Alhambra | Classical simulation of short-time quantum dynamics | arXiv:2210.11490, https://arxiv.org/abs/2210.11490 | search summary, quoted |
| 53 | not verified | Quantum dynamics from a numerical linked cluster expansion | arXiv:1710.07696, https://arxiv.org/abs/1710.07696 | search summary |
| 54 | Hackl, Kehrein | Unitary perturbation theory approach to real-time evolution problems | arXiv:0809.3524, https://arxiv.org/abs/0809.3524 (J. Phys.: Condens. Matter 21, 015601) | search summary |
| 55 | Thomson and a coauthor (not verified) | Unraveling long-time quantum dynamics using flow equations | arXiv:2308.13005, https://arxiv.org/abs/2308.13005 | search summary |
| 56 | Morris, Parzuchowski, Bogner | The Magnus expansion and the in-medium similarity renormalization group | arXiv:1507.06725, https://arxiv.org/abs/1507.06725 | search summary |
| 57 | not verified (Algorithmiq) | monoprop: Scaling Pauli and Majorana propagation via Anticommutation Indices | arXiv:2610.21000, https://arxiv.org/abs/2610.21000 | search summary (title and software only) |
| 58 | not verified | QuantumCumulants.jl: A Julia framework for generalized mean-field equations in open quantum systems | arXiv:2105.01657, https://arxiv.org/abs/2105.01657 | search summary |

Not verified in this session and cited from memory or from the list in `PROPAGATION_OPTIMIZATIONS.md`: arXiv:2410.09654
(PauliStrings.jl), arXiv:2308.09109 (LOWESA), arXiv:2502.01897 (operator backpropagation), arXiv:2610.17755
(PADO-Pauli, the title appeared in a result list), arXiv:2609.18246 (a title "New directions in dynamical expectation
estimation" appeared in one result list and a direct search did not find it, so it is not used), and the J-scheme of
the in-medium SRG.

Searches that returned nothing relevant: operator propagation for few-nucleon or pionless-EFT systems, and operator
propagation for scattering observables or vacuum correlators of dilute systems.
