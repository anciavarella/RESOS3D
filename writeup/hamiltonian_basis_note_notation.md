# Notation of `hamiltonian_basis_note.tex`

Units are `hbar = c = 1`. Numerical values are quoted in MeV and fm.
Operators carry hats. The symbols differ from `CLAUDE.md` where that file uses one letter for two
quantities (see the last table).

| Symbol | Meaning | Convention | First defined |
|---|---|---|---|
| `m_N` | nucleon mass | isospin averaged | Sec. II |
| `A` | number of nucleons | fixed in each correlator | Sec. II |
| `alpha, beta` | spin-isospin index `(s_z, t_z)` | four values | Sec. II |
| `s_z, t_z` | spin and isospin projections of a nucleon | | Sec. II |
| `H_Kin, H_C, H_pi, H_CM` | kinetic term, contact interaction, one pion exchange, center-of-mass penalty | `H_CM^(1)` is the one-body term of the penalty | Sec. II |
| `psi_alpha(r)` | nucleon field | `{psi_alpha(r), psi^dag_beta(r')} = delta delta^3` | Sec. II |
| `sigma, tau` | Pauli matrices of spin and isospin | vectors of `2 x 2` matrices | Sec. II |
| `C_S, C_T` | couplings of the contact interaction | Wigner form | Sec. II |
| `C_1S0, C_3S1` | channel couplings | `C_S - 3 C_T`, `C_S + C_T` | Sec. II |
| `C_ch` | coupling of the channel of a correlator | one of the two above | Sec. V |
| `V_pi` | one pion exchange potential | local, regulated | Sec. II |
| `v_pi` | prefactor `g_A^2 m_pi^2/(48 pi f_pi^2)` | | Sec. II |
| `g_A, f_pi, m_pi` | axial coupling, pion decay constant, pion mass | 1.27, 92.2 MeV, 138 MeV | Sec. II |
| `Y_pi(r), T_pi(r)` | Yukawa and tensor radial functions | `e^{-m_pi r}/r`, `(1 + 3/(m_pi r) + 3/(m_pi r)^2) e^{-m_pi r}/r` | Sec. II |
| `f_R0(r), R_0` | local regulator and its range | `1 - exp(-(r/R_0)^4)` | Sec. II |
| `S_12` | tensor operator | `3 sigma_1.rhat sigma_2.rhat - sigma_1.sigma_2` | Sec. II |
| `omega` | frequency of the center-of-mass penalty | | Sec. II |
| `R_CM` | center-of-mass position | `(1/A) sum_i r_i` | Sec. II |
| `b` | width of the center-of-mass ground state | `(A m_N omega)^(-1/2)` | Sec. II |
| `a` | radial lattice spacing | | Sec. III |
| `r_n` | radial lattice point | `n a`, `n = 1, 2, ...` | Sec. III |
| `u(r)` | reduced radial wavefunction | `r` times the radial wavefunction, `u_n` at `r_n` | Sec. III |
| `N_r` | number of radial points up to the wall | | Sec. III |
| `l, m` | orbital angular momentum and projection | `l <= l_max` | Sec. III |
| `l_max` | angular cutoff | one value at all radii | Sec. III |
| `ell` | shorthand for the pair `(l, m)` | `ell_i = (l_i, m_i)` | Sec. III |
| `Y_lm` | spherical harmonic | Condon-Shortley phase | Sec. III |
| `c_{n ell alpha}` | annihilation operator of a mode | `{c, c^dag} = delta` | Sec. III |
| `j, j'` | mode index | `0, ..., N-1` | Sec. VI |
| `N` | number of modes | `4 N_r (l_max+1)^2` | Sec. III |
| `e_nl` | diagonal one-body energy | | Sec. IV |
| `H_V, V^{nn'}` | general two-body term and its matrix element between product states | not antisymmetrized | Sec. IV |
| `P_lambda` | Legendre polynomial | | Sec. IV |
| `G^{lambda mu}_{ell ell'}` | Gaunt coefficient | `int Y*_ell Y_{lambda mu} Y_ell'` | Sec. IV |
| `lambda, mu` | multipole order and projection | | Sec. IV |
| `z` | cosine of the angle between two particles | `rhat_1 . rhat_2` | Sec. IV |
| `Pi^lambda` | two-particle matrix element of `P_lambda(z)` | | Sec. IV |
| `D` | integral of four spherical harmonics | | Sec. IV |
| `L, M_L` | angular momentum of a pair about the origin | `L <= 2 l_max` | Sec. IV |
| `G^{lm}_{L M_L, ell'}` | Eq. (Gaunt) with `(lambda, mu) -> (l, m)` and `ell -> (L, M_L)` | | Sec. IV |
| `r_12` | distance between two nucleons | `sqrt(r^2 + r'^2 - 2 r r' z)` | Sec. IV |
| `nu` | spherical component of a vector | `-1, 0, 1` | Sec. IV |
| `q` | projection of the rank-2 tensors | `-2, ..., 2` | Sec. IV |
| `x` | integration variable at equal radii | `z = 1 - 2 x^2` | Sec. IV |
| `w^Y_lambda, w^T_lambda` | Legendre coefficients of the regulated radial functions | functions of `r_n, r_n'` | Sec. IV |
| `[sigma x sigma]^(2)_q` | rank-2 spin tensor | spherical components | Sec. IV |
| `Theta^{q,nn'}` | spatial matrix element of the tensor force | | Sec. IV |
| `S, T` (with `S_z, T_z`) | spin and isospin of a pair | channel labels | Sec. V |
| `P_ST(R)` | local pair operator | factor `1/sqrt(2)` | Sec. V |
| `R` | position of the pair | equal to `R_CM` for `A = 2` | Sec. V |
| `phi_0s(R)` | oscillator ground state of the center of mass | mass `M = 2 m_N` | Sec. V |
| `M` | mass of the pair | `2 m_N` | Sec. V |
| `O_ST` | interpolating operator | | Sec. V |
| `C(t)` | correlator | `<0| O(t) O^dag(0) |0>` | Sec. V |
| `calG(E)` | Fourier transform of the correlator | | Sec. V |
| `epsilon` | RESOS regulator | | Sec. V |
| `E, p` | relative energy and momentum | `E = p^2/m_N` | Sec. V |
| `calT(E)` | scattering amplitude estimator | `C_ch + C_ch^2 calG(E)` for a constant coupling, Eq. (amplitudeProfile) for `C_ch(r_n)` | Sec. V |
| `delta(p)` | phase shift | | Sec. V |
| `gamma_kappa` | Majorana operator, `kappa = 0, ..., 2N-1` | `c_j = (gamma_{2j} + i gamma_{2j+1})/2` | Sec. VI |
| `calA, calQ` | sets of Majorana indices | | Sec. VI |
| `Gamma_calA` | Hermitian Majorana monomial | `i^{|A|(|A|-1)/2} prod gamma` | Sec. VI |
| `h_calQ` | real coefficient of `Gamma_calQ` in `H` | | Sec. VI |
| `h_0` | constant term of `H` in Majorana form | drops out of `O(t)` | Sec. VI |
| `U_calQ(theta)` | rotation `exp(-i theta Gamma_calQ)` | | Sec. VI |
| `H_1, H_2` | quadratic and quartic parts of `H` | in the Trotter step, the one-body and the two-body terms | Sec. VI |
| `o_calA(t)` | coefficient of `Gamma_calA` in `O(t)` | complex | Sec. VI |
| `theta` | rotation angle | `h_calQ` times the time of the factor | Sec. VI |
| `s_{calQ calA}` | sign of the partner in a rotation | `+1` or `-1` | Sec. VI |
| `dt` | Trotter step | | Sec. VI |
| `delta_c` | coefficient cutoff | | Sec. VI |
| `k_max` | maximum Majorana length | not used in the settled truncation | Sec. VI |
| `W` | discarded Hilbert-Schmidt weight | sum of `|o|^2` of dropped monomials | Sec. VI |
| `N_calQ^(0), N_calQ^(1)` | number of quartic monomials at one radial point and for one pair of different radial points | Table I | Sec. VII |
| `K` | operator of a fermion term with coefficient `v` | `v K` is one Hermitian term of `H` | App. A |
| `w_max` | maximum number of modes with an operator other than `1` | second operator basis | App. A |

## Differences from `CLAUDE.md`

The symbols of the two files differ as follows.

| `CLAUDE.md` | note | reason |
|---|---|---|
| `m` (nucleon mass) | `m_N` | `m` is the projection of `l` |
| `Y, T` (radial functions) | `Y_pi, T_pi` | `Y_lm` is the spherical harmonic, `T` is the isospin |
| `f(r)` | `f_R0(r)` | distinct from `f_pi` |
| `T(E)` | `calT(E)` | `T` is the isospin |
| `G(E)` | `calG(E)` | `G` is the integral of three spherical harmonics |
| `delta` (cutoff) | `delta_c` | `delta` is the phase shift |
| `(spin, isospin)` | `alpha = (s_z, t_z)` | `t` is the time |
| `k` (multipole) | `lambda` | distinct from `k_max` |
| `H_pen` | `H_CM` | |
