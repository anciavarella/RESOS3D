# Plan for the speed and memory of the engines on the cubic lattice

This plan is completed, and its branch was merged into `main` and deleted. The results are in `PLAN.md`, "Speed and memory of the engines on the cubic lattice". The text below is the plan as it was written before the work.

This plan is for a cloud session on the branch `cubic-engines-speed-and-memory`. It implements the proposals for speed and memory of `PLAN.md`, "Proposals for the mean field truncation on the cubic lattice" (2026-12-27), for the evolution of the probe (`rlm3d/probe_cubic.py`) and for the separate operators at weight 5 (`rlm3d/separate_sparse.py`).
The truncation and its accuracy are not changed in this work. The proposals for the accuracy and the projection are not part of it.

## Before the work

1. Follow `PLAN.md`, "Rules for every cloud session". The branch exists, so that no new branch is created. Work on this branch, push it, and do not open a pull request.
2. Read the docstrings of `rlm3d/probe_cubic.py` and `rlm3d/separate_sparse.py`, `tests/test_probe_cubic.py`, `tests/test_exact_box.py`, and the tests `test_sparse_operators` and `test_sparse_operators_at_the_full_rank` in `tests/test_cubic.py`.
3. The prototypes of the agents are in `reports/mean_field_truncation/scripts/probe_speed/` and `sparse_speed/`. They were written in a temporary folder, their comments do not follow the `mimic` skill, and they are not part of the package. They are the starting point of the kernels and are kept as the record of the measurements. They are run from their own folder with
   `PYTHONPATH` set to the root of the repository. `kin2.py`, `real4.py`, `real4_direct2.py`, and `uniform4.py` read `nuc_L4.npz`, which is not in the repository (537 MB) and is written by `python nuc.py 4`.
4. Every timing of this plan was measured on a computer with 4 cores and 16 GB with 2 threads, partly with other processes running. The timings are measured again in the session and the measured values are recorded.

## Rules of this work

- **No result changes without an option.** Every new path is selected by an argument, and the present path remains the default until Anthony decides ("Decisions" below). The present functions are kept as the reference of the tests.
- **Exact validation (hard rule 2).** A kernel is compared with the present function on random input at a small size, and the evolution with the present evolution and with the exact reference, before it is used at a larger size.
- **No new package.** Numba and numpy are sufficient.
- **`fastmath`.** The prototypes use `fastmath=True`. Each kernel is first written without it. It is switched on only if the gain is measured to be larger than 20 percent, and the test of the kernel is then repeated.

## Part A. Evolution of the probe

The present profile at `N = 64` sites (`L = 4`), rank 2 with the field, is 16.1 s for one Runge-Kutta step, of which 13.1 s are four calls of `Probe.derivative` (3.27 s each) and 3.2 s are four calls of `Probe.free`. The peak is 13 arrays of `N^4` complex numbers (0.27 GB each).

### A1. Kernel for the derivative that uses the range of `V`

- **Change.** A new module `rlm3d/probe_kernels.py` with Numba kernels that replace `field_two`, `_spectator`, `one_from_two`, and the lines for `dY` of `Probe.derivative` for the rank 2 with the field. Every product of `Y` with `rho` is multiplied by an element of `V`, and `V` has at most 7 nonzero elements for each row, so that only these elements are computed. The kernel writes
  into an array that the caller provides, and a second pass adds the transpose `(1, 0, 3, 2)` in place.
- **Prototype.** `probe_speed/fast.py` (`neighbors`, `pass1`, `symmetrize`, `theta_pass`, and the class `Fast`). The functions `apply_axis`, `free_kron`, and `free2` of that file are not used (A6).
- **Interface.** `Probe` receives an argument `engine` with the values `"numpy"` (default) and `"numba"`. The neighbor lists are built from the nonzero elements of `V`, so that open boxes and `g_0 = 0` are included.
- **Assumptions to state in the docstring and to check at the call.** `V` is real. `rho` is real and symmetric, and the kernel raises an error for a `rho` with an imaginary part above `1e-12` instead of removing it. `Y` has the symmetry `Y[k, l, k', l'] = Y[l, k, l', k']`.
- **Test** (`tests/test_probe_kernels.py`). The derivative against `Probe.derivative` with `engine="numpy"` on a random `theta`, a random symmetric `Y`, and a random real symmetric `rho`, for a periodic box `3 x 3 x 3`, an open box `2 x 2 x 3` with `g_0 = 0`, and an open box `2 x 2 x 2`. The prototype agrees to `1e-15` (`check1.py`). A case with the rank 2 without the field is added.
- **Measured in the prototype.** 0.52 s in place of 3.27 s at `N = 64`, without temporaries of `N^4`. For 8 or 12 sites the compilation makes it slower than numpy, so that `scripts/measure_nucleon_number.py` keeps the default.

### A2. Fixed arrays in the evolution

- **Change.** `Probe.evolve` with `engine="numba"` uses four arrays of `N^4` that are allocated once (`Y`, the sum of the stages, the argument of the stage, and the derivative), with `np.multiply(..., out=)` and additions in place. `Probe.free` writes into a buffer with `np.matmul(..., out=)`. `Expectation.__call__` uses `np.dot(Y.ravel(), two.ravel())` in place of `np.sum(Y*self.two)`.
- **Prototype.** `probe_speed/evolve_fast.py`.
- **The generator yields the arrays of the state and not copies.** The callers in `NucleusResponse.correlators` and in the scripts use the values before the next step, which has to be confirmed for every caller.
- **Test.** `Probe.evolve` with both engines for 60 steps in the open box with 8 sites and the exact state (`check2.py`, `2e-14` in the prototype), and the correlator `data/explore_response_a2_L4_q011_w2_dt0.01_2field.npz` at `L = 4`, which the prototype reproduces to `1.8e-10` of `C(0)`.

### A3. Hopping inside the kernel in place of the interaction picture

- **Change.** A second form of the evolution, selected by an argument `picture` with the values `"interaction"` (default) and `"direct"`. In the direct form the term `i [h, .]` is added in the kernel as a sparse term for the indices `k` and `k'` before the pass of the transpose, which supplies `l` and `l'`. `free` is not called, so that no operation of order `N^5` remains.
- **Prototype.** `probe_speed/direct.py` (first form), `direct2.py` (hopping before the transpose), and `kin2.py` (`kinetic_half2`, the faster kernel). In `direct2.py` the correction of `d theta` still uses numpy `einsum`, which costs 0.47 s for each evaluation. It is moved into a kernel pass.
- **Sparse `h`.** `one_body` returns a dense matrix with elements of `1e-14` from the Fourier sum. The neighbor list of `h` is built from the stencil of the lattice or with a threshold of `1e-9`, and a test compares the sparse and the dense `h`.
- **Integrators.** The Runge-Kutta method of fourth order with four arrays, and the scheme of five stages and fourth order of Carpenter and Kennedy with two registers (coefficients in `direct.py` and `integ3.py`). The prototype of the second uses three arrays. The form with two arrays requires a kernel that adds into the register, and it is written only if the memory of `L = 5` requires it.
- **Stability.** The Runge-Kutta method of fourth order is stable for `dt` times the largest frequency below 2.8. At `a = 2 fm` the largest frequency is about 190 MeV (estimate), so that `dt` is below about 0.014. `evolve` computes a bound of the largest frequency (the bandwidth of `h` for four indices plus the largest differences of `V` and of the field) and raises an error if the step exceeds the limit of
  the scheme.
- **Test.** The total derivative against `Probe.derivative` plus the commutator with `h` from `einsum` (`check3.py`, `2e-13`), and the correlator against the interaction picture at a smaller step in the box with 8 sites (`integ3.py`).
- **Measured in the prototype.** The hopping costs 0.07 s against 0.70 to 0.80 s for one call of `free`. At `L = 4` and `dt = 0.01` the correlator differs from the interaction picture by `4e-4`, `8e-4`, `4e-3`, and `1.6e-2` of `C(0)` at `t` = 0.1, 0.2, 0.3, and 0.4 MeV^-1, and the errors of `S(q, w)` are equal to three digits. This difference is the error of the time step of both forms, and it
  is the reason that the direct form is an option and not the default.

### A4. Single precision

- **Change.** An argument `dtype` of `Probe` for `complex64`, which is passed to the arrays and the kernels. The kernels compute in the precision of the arrays.
- **Test.** The correlator against `complex128` in the box with 8 sites and at `L = 4`. The prototype gives differences of `2.9e-5` and `6.8e-5` of `C(0)`. The comparison is repeated at every new size, and the difference is stored with the result.
- The arrays `two` of `symmetric_state` are two further complex arrays of `N^4` for each state. They receive the same `dtype`.

### A5. Correlations of two nucleons with the range of `V`

- **Change.** A kernel for `one_from_three` and for the arrays `self.left` and `self.right` of `Probe.__init__`. The products with `G`, `self.right`, and `self.left` are multiplied by `V` or contain sums of `V`, so that about `60 N^4` operations replace the products of order `N^5`, and the two stored real arrays of `N^4` are not required.
- **No prototype exists.** The estimate is 2.2 s to below 1 s at `N = 64`. Without this item the form with `lambda` (`pairs`) cannot use `engine="numba"`, and `Probe` raises an error for this combination until the kernel exists.
- **Test.** Against the present `one_from_three` on a random `G` with the symmetry of a density of two nucleons, and `test_contraction_of_two_pairs` in `tests/test_exact_box.py` with both engines.

### A6. Not implemented

The FFT for `free` (slower than BLAS at `L = 4`), `free` as a product of matrices of one direction (a factor of 0.8 to 1.5, and A3 removes the need), a packed storage of `Y`, a larger time step, a symmetric splitting, and the uniform density of the field (it changes the result and is a decision on the method).

### A7. Measurements of Part A

- A script `scripts/benchmark_probe.py` that measures the time of one step and the peak memory for each engine, picture, and `dtype` at `L` = 3 and 4 with a random `Y`, and appends to `data/explore_speed_probe.csv`. The command is added to `scripts/README.md`.
- The run of helium-4 at `L = 4`, `q = (0, 1, 1)`, and the rank 2 with the field with `scripts/measure_response.py` and the new options, compared with the stored correlator and the errors of `PLAN.md` (32, 12.5, and 2.4 percent at `T = 0.3 MeV^-1`). The script receives the options `--engine`, `--picture`, and `--dtype`, and the name of the data file contains them if they are not the defaults, so that
  no existing file is overwritten.
- `L = 5` is run only if the memory of the session permits it (four arrays of 3.9 GB in `complex128`, and the arrays `two`), and only for the time of a step. The exact response of helium-4 at `L = 5` is not part of this work.

## Part B. Separate operators at weight 5

The present profile is 66 to 84 percent of a step in `_links`, since it performs up to 32 additions to a hash table for each product, and 10 to 26 percent in `_derivative`.

### B1. Group of links as a map of blocks with a sort

- **Change.** A kernel `_links_block` in `rlm3d/separate_sparse.py`. In one group every site has at most one partner, so that all products that are created from one product have the same key after every site is replaced by the smaller site of its link. The products are sorted by this key, every block of up to `2^legs` products is rotated in a buffer, and the result is written sequentially.
- **Prototype.** `sparse_speed/blocklinks.py`, with the test `testblock2.py` and the comparison of the two forms of `floor` in `floortest.py`. The variable `fixed` of the prototype is not used and is removed. The prototype rotates all 32 elements also for a block with one product, which is to be avoided.
- **Interface.** `SparseOperators` receives an argument `links` with the values `"hash"` (default) and `"block"`.
- **The two forms differ for `floor > 0`.** `_links` removes every contribution below `floor` times `delta` before the sum, and the block form removes the summed coefficient. With `floor = 0` they are equal. The docstring states this difference, and the recorded results in `data/explore_cubic_sparse.csv` are not reproduced by the block form to all digits.
- **Test.** Equality with `_links` at `floor = 0` for every group at `L` = 2, 3, and 4, in both directions (no product missing in one of the two), and with a state that contains products with two legs on both sites of one link, which the review did not confirm for the test state of the prototype. Then `test_sparse_operators` and `test_sparse_operators_at_the_full_rank` with `links="block"`.
- **Measured in the prototype.** The half step is 9.3, 4.7, and 4.8 times faster at `L` = 2, 3, and 4.
- **Measurement to add.** The error of the correlator against the state with the same Trotter circuit for both forms at `L = 2` and `A = 4` with `floor` = 0.3, 0.1, 0.03, and 0.01 (`python scripts/measure_cubic.py sparse` with a new option `--links`, with the form in a new column of the data file). The prototype measured only one half step of one operator (error `3.7e-3` for the present form and
  `6.0e-5` for the block form at `floor = 0.1`).

### B2. Threads over the operators

- **Change.** `nogil=True` for the kernels, and a thread pool over the operators in `_kinetic`, `_rhs`, `_sum`, and `_exact_interaction`. In `_rhs` the density of the operator `j` depends only on the rank 1 of the preceding operators at the start of the stage, so that the partial sums of `rho` are formed first and the derivatives of one stage are independent. The number of threads is an argument with the
  default 1.
- **Prototype.** `sparse_speed/threads.py`, which uses `copy/sparse_nogil.py`. That file is the module with `nogil=True` and absolute imports and no other change.
- **Test.** Identical correlators with 1 and 4 threads.
- **Measured in the prototype.** 6.9 s to 3.5 s for `L = 2` and `A = 8`, and 10.9 s to 6.8 s for `L = 3` and `A = 4`, with 4 threads. The peak memory increases with the number of threads.

### B3. Size of the tables

- **Change.** `_new` allocates `2 n` in place of `4 n` slots. `_add` already resizes.
- **Test.** Identical results, and the time of a step before and after. The change is kept only if the time does not increase by more than 5 percent.

### B4. Weight 3 at larger `L` with the sparse engine

- **No change of a kernel.** `SparseOperators(rank=2)` is measured for `A = 4` at `L` = 3 to 6 against `SeparateOperators` where the dense arrays fit (`sparse_speed/rank2.py`). The prototype stores about 2e4 products at `L = 5` and 6 for `delta = 1e-5` up to 0.12 MeV^-1, where the dense engine requires 469 MB and 2.4 GB for each copy.
- The two engines differ by the Trotter error of the sparse engine (`1.7e-3` at `dt = 0.01`), which is reported with the comparison.
- The evaluation with coherent states of `separate_cubic.py` for more than four nucleons is not ported in this work.

### B5. Not implemented

The symmetry under permutations of the axes, sorted lists in place of the tables for `_sum` and `_derivative`, and a cutoff of the intermediate states of `vacuum_element`. An index by site and the translations give no gain.

### B6. Measurements of Part B

A script `scripts/benchmark_sparse.py` that measures the time of a step by kernel and the peak number of table slots for `links` and the number of threads at `L` = 2 and 3 with `A = 4`, `a = 4 fm`, `dt = 0.01`, `delta = 1e-4`, and `floor = 0.1`, and appends to `data/explore_speed_sparse.csv` (`sparse_speed/prof1.py` is the model).

## Order of the work

1. A1 with its test. 2. A2 and the reproduction of the stored correlator at `L = 4`. 3. B1 with its tests and the measurement of the error for the two forms of `floor`. 4. A3. 5. B2 and B3. 6. A4. 7. A5. 8. B4. 9. A7 and B6, the results in `PLAN.md`, and the commands in `scripts/README.md`.

Each item is committed separately with its test, so that the branch can be reviewed in parts. If the time of the session ends, the items that are finished are recorded in `PLAN.md` with their measurements and the others are listed as open.

## Results to record

A new section of `PLAN.md` after "Proposals for the mean field truncation on the cubic lattice" with a table of the time of a step and the peak memory before and after each item, the differences between the new and the present paths in every test, the error of the correlator for the two forms of `floor`, and the sizes that are now possible. The file layout in `PLAN.md` receives the new module and
the new tests. `CLAUDE.md` is changed only in "Structure of the calculation" if a statement there on the cost is no longer correct, and the decisions below are not recorded as settled.

## Verification

- `python -m pytest tests/test_probe_kernels.py tests/test_probe_cubic.py tests/test_exact_box.py tests/test_cubic.py`, and all tests before the push.
- With the default arguments, `python scripts/measure_nucleon_number.py` and `python scripts/measure_response.py` give the recorded values, i.e. no default result has changed.
- No file in `data/` or `figures/` is overwritten or deleted. New results are appended or written to new files.

## Decisions for Anthony after the work

- Whether `engine="numba"` becomes the default for `N` above a threshold.
- Whether the direct form of A3 replaces the interaction picture at `a = 2 fm`.
- Whether the block form of B1 becomes the default, which changes the meaning of `floor`.
- Whether `complex64` is used for `L >= 5`.
