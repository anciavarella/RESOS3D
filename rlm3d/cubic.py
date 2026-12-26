"""Leading order pionless EFT on a periodic cubic lattice, in the form that the propagation engines use.

The modes are labeled by (x, y, z, spin, isospin) on L^3 sites with the spacing a, in place of (r, l, m, spin, isospin). The Hamiltonian is

    H = t sum_x sum_i [2 n_x - (c^dag_x c_{x+i} + h.c.)] + a^-3 sum_x [(C_S/2) (c^dag c)^2 + (C_T/2) (c^dag sigma c)^2]
        + (D/a^6) sum_x sum_{a<b<c} n_a n_b n_c,      t = 1/(2 m a^2),

with normal ordered interactions. The contact interaction is diagonal in the modes apart from the exchange of the spins of a proton and a neutron at one
site, which is proportional to C_T. The two-body couplings do not depend on the site. The total momentum is conserved, so that the center of mass
separates exactly and no penalty is used. The infrared regulator is the length L a.

The functions of this module return fermion terms, Trotter steps, and sources in the formats of hamiltonian.py, trotter.py, and sources.py. They are
used with prop_mean_field.py, prop_rows.py, separate_field.py, and NucleonBasis of prop_numba.py without a change of these engines.
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np

from .basis import HBARC, M_N
from .hamiltonian import FermionTerm, assemble, same_radius_terms, spin_operators
from .sources import CHANNELS, _pair_projections
from .trotter import Step, make_factor, symmetric_order, two_body_groups

# Integral of 1/(2 sum_i (1 - cos k_i)) over the Brillouin zone divided by (2 pi)^3.
WATSON = 0.252731009858663
# Components of a site, in the order of basis.py.
P_UP, P_DOWN, N_UP, N_DOWN = 0, 2, 1, 3


@dataclass(frozen=True)
class CubicParams:
    """Parameters of the Hamiltonian on the cubic lattice."""
    a: float            # lattice spacing in fm
    L: int              # number of sites in each direction
    c_s: float          # C_S in MeV fm^3
    c_t: float          # C_T in MeV fm^3
    d_3: float = 0.0    # three-body coupling D in MeV fm^6
    m_n: float = M_N    # nucleon mass in MeV

    def __post_init__(self):
        if self.a <= 0 or self.L < 2:
            raise ValueError(f"invalid parameters {self}")

    @property
    def n_sites(self):
        return self.L**3

    @property
    def n_modes(self):
        """N = 4 L^3."""
        return 4*self.n_sites

    @property
    def hopping(self):
        """t = 1/(2 m a^2) in MeV."""
        return HBARC**2/(2*self.m_n*self.a**2)

    def site(self, x):
        """Index of the site with the integer coordinates x, which are periodic."""
        return ((x[0] % self.L)*self.L + x[1] % self.L)*self.L + x[2] % self.L

    def mode(self, x, component):
        """Index of a mode. The component is 0, 1, 2, 3 for p up, n up, p down, n down."""
        if not 0 <= component < 4:
            raise ValueError("the component has to be between 0 and 3")
        return 4*self.site(x) + component

    def coordinates(self):
        return list(itertools.product(range(self.L), repeat=3))


def contact_coupling(a, a_s, m_n=M_N):
    """The coupling C_ch in MeV fm^3 with the scattering length a_s in fm on the infinite lattice.

    The condition is T^-1 = 1/C - I(0) = m/(4 pi a_s), where I(0) = -m WATSON/a is the loop at the threshold.
    """
    return HBARC**2/m_n/(1/(4*math.pi*a_s) - WATSON/a)


def lattice_params(a, L, a_1s0=-23.7, a_3s1=5.42, d_3=0.0, m_n=M_N):
    """CubicParams with C_S and C_T fitted to the two scattering lengths in fm."""
    c0, c1 = contact_coupling(a, a_1s0, m_n), contact_coupling(a, a_3s1, m_n)
    return CubicParams(a, L, (3*c1 + c0)/4, (c1 - c0)/4, d_3, m_n)


# Hamiltonian and Trotter step

def one_body_terms(p):
    """Kinetic term. The diagonal terms come first, followed by the links in groups that share no site.

    The groups are given by the direction and the parity of the coordinate, with one additional group for the last link if L is odd. For L = 2
    the two links between a pair of sites are separate terms.
    """
    t = p.hopping
    terms = [FermionTerm(6*t, (j,), (j,)) for j in range(p.n_modes)]
    for i in range(3):
        groups = [[], [], []]
        for x in p.coordinates():
            y = list(x)
            y[i] += 1
            g = 2 if p.L % 2 and x[i] == p.L - 1 else x[i] % 2
            for s in range(4):
                j, k = sorted((p.mode(x, s), p.mode(y, s)))
                groups[g].append(FermionTerm(-t, (j,), (k,)))
        terms += sum(groups, [])
    return terms


def site_terms(p):
    """For every site the list of the terms of the two-body and three-body interactions."""
    one, ss = spin_operators()
    V = assemble(np.ones((1, 1, 1, 1))/p.a**3, p.c_s*one + p.c_t*ss, one)
    out = []
    for n in range(p.n_sites):
        terms = same_radius_terms(V, 4*n)
        if p.d_3:
            terms += [FermionTerm(p.d_3/p.a**6, m, m) for m in itertools.combinations(range(4*n, 4*n + 4), 3)]
        out.append(terms)
    return out


def hamiltonian_terms(p):
    """All Hermitian fermion terms, with the one-body terms first."""
    return one_body_terms(p) + sum(site_terms(p), [])


def trotter_terms(p, dt):
    """The symmetric step as pairs (list of fermion terms, time).

    The densities of one site form one factor. A single factor for the densities of all sites would be the same operator, and it would
    require a test of every monomial for the rotations of all sites. All interaction terms commute, so that the interaction is applied without a Trotter error.
    """
    h2 = [g for terms in site_terms(p) for g in two_body_groups(terms)]
    return symmetric_order([[t] for t in one_body_terms(p)], h2, dt)


def trotter_step(p, dt):
    """The symmetric step with the rotations of the Majorana monomials, for prop_dict.compile_step."""
    made = {}
    out = []
    for terms, tau in trotter_terms(p, dt):
        key = tuple(terms)
        if key not in made:
            made[key] = make_factor(terms)
        out.append((made[key], tau))
    return Step(out)


def quantum_number_codes(p):
    """One integer per mode that contains (2 s_z, 2 t_z), for NucleonBasis. The momentum is not used, since the Trotter factors do not conserve it."""
    j = np.arange(p.n_modes)
    return (1 - 2*((j//2) % 2) + 1000*(1 - 2*(j % 2))).astype(np.int64)


# Sources

def _translated(p, terms, projected):
    """Normalized operator O^dag from products (coefficient, [(site, component), ...]), summed over all translations if projected."""
    out = {}
    for shift in p.coordinates() if projected else [(0, 0, 0)]:
        for x, nucleons in terms:
            modes = [p.mode([u + v for u, v in zip(site, shift)], s) for site, s in nucleons]
            if len(set(modes)) < len(modes):
                raise ValueError("two nucleons are in the same mode")
            order = sorted(modes)
            swaps = sum(m > n for m, n in itertools.combinations(modes, 2))
            key = tuple(order)
            out[key] = out.get(key, 0.0) + (-1)**swaps*x
    norm = math.sqrt(sum(x*x for x in out.values()))
    if norm < 1e-12:
        raise ValueError("the operator vanishes after the sum over the translations")
    return {k: x/norm for k, x in out.items() if abs(x) > 1e-14*norm}


def pair_source(p, channel, projected=True):
    """O^dag for a pair in the channel "1S0" or "3S1" at one site, with C(0) = 1.

    With projected the pair has the total momentum zero. Without it the pair is at the origin. In continuous time the correlator of the projected
    operator is L^(3/2) times that of the operator at the origin with the projected sink, which requires fewer monomials in O(t).
    """
    ch = CHANNELS[channel]
    o = (0, 0, 0)
    terms = [(c1*c2, [(o, 1 - s1 + (1 - t1)//2), (o, 1 - s2 + (1 - t2)//2)])
             for s1, s2, c1 in _pair_projections(ch.S, ch.S_z) for t1, t2, c2 in _pair_projections(ch.T, ch.T_z)]
    return _translated(p, terms, projected)


def product_source(p, nucleons, projected=True):
    """O^dag for the product of c^dag at the given pairs (site, component), for any number of nucleons."""
    return _translated(p, [(1.0, list(nucleons))], projected)


def point_nucleons(A):
    """Up to eight nucleons for product_source, with four at the origin and the others at the next site."""
    order = (P_UP, N_UP, N_DOWN, P_DOWN)
    if not 1 <= A <= 8:
        raise ValueError("A has to be between 1 and 8")
    return [((0, 0, k//4), order[k % 4]) for k in range(A)]


# Exact solution for two nucleons

def relative_levels(p):
    """Energies 2 epsilon(k) of two free nucleons with total momentum zero in MeV, and the number of momenta k with each energy."""
    e = 2*p.hopping*(1 - np.cos(2*np.pi*np.arange(p.L)/p.L))
    total = 2*(e[:, None, None] + e[None, :, None] + e[None, None, :])
    x, n = np.unique(np.round(total.ravel()/p.hopping, 9), return_counts=True)
    return x*p.hopping, n


def loop(p, z):
    """I(z) = (L a)^-3 sum_k 1/(z - 2 epsilon(k)) in 1/(MeV fm^3) at the complex energies z."""
    e, n = relative_levels(p)
    return np.sum(n/(np.asarray(z, complex)[..., None] - e), axis=-1)/(p.L*p.a)**3


def pair_spectrum(p, channel):
    """Energies E_n and weights w_n of the correlator sum_n w_n exp(-i E_n t) of pair_source, in continuous time.

    The interaction has rank one in the relative motion. Therefore, the matrix has one row for each energy of the free nucleons, and large L can be used.
    """
    e, n = relative_levels(p)
    v = np.sqrt(n/p.n_sites)
    E, u = np.linalg.eigh(np.diag(e) + CHANNELS[channel].coupling(p)/p.a**3*np.outer(v, v))
    return E, (v @ u)**2


def pair_correlator(p, channel, times):
    """Exact correlator of pair_source at the given times, with C(0) = 1."""
    E, w = pair_spectrum(p, channel)
    return np.exp(-1j*np.outer(times, E)) @ w


def inverse_amplitude(p, channel, G):
    """T^-1 in 1/(MeV fm^3) from the Fourier transform G(E) of the correlator with C(0) = 1 (fourier in estimator.py).

    The operator of the estimator is the pair density, for which C(0) = a^-3. Therefore, T = C + C^2 G/a^3.
    """
    c = CHANNELS[channel].coupling(p)
    return 1/(c + c**2*np.asarray(G)/p.a**3)


def p_cot_delta_lattice(p, T_inv, z):
    """p cot(delta) in fm^-1 at the complex energies z with the loop of the lattice in place of i p.

    p_cot_delta_complex of estimator.py subtracts the loop of the continuum, and the difference to the loop of the lattice is an error that does not depend on the coupling and increases with the
    imaginary part of z. Here it is removed. For the contact interaction, 1/T + I(z) = 1/C at all energies, so that the exact result is -1/a_s without an effective range. The correlator then contains no
    information that is not in C, and only the effect of errors of the correlator is tested.
    """
    return -4*math.pi*HBARC**2/p.m_n*(np.asarray(T_inv) + loop(p, z)) - 4*math.pi*WATSON/p.a
