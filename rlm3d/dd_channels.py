"""Channels of two deuterons on the periodic cubic lattice for inelastic scattering (DD_SCATTERING_PLAN.md).

channel  S    clusters                       open
dd       2    two deuterons with spin up     at the threshold
dpn      2    deuteron, proton, neutron      above the binding energy of the deuteron
dd0      0    two deuterons                  at the threshold
tp       0    triton and proton, minus 3He and neutron, divided by sqrt(2) (isospin 0)    at the threshold, with about 4.0 MeV released

All states have the total momentum zero and the full symmetry of the cube, and their functions are real. A shell is the set of the momenta q that are related by the symmetries of the cube, and the state of a channel and a shell has the norm 1
without the exchange of nucleons between the clusters.

A state is an array x[component, x_2, x_3, x_4] with the first nucleon at the origin. The components are listed in COMPONENTS, and the operators have the order proton, proton, neutron, neutron. For the amplitude
psi of the operators c^dag(x_1) c^dag(x_2) c^dag(x_3) c^dag(x_4) the stored element is psi (L^3/s)^(1/2), where s = 4 if the protons and the neutrons are equal and 1 otherwise, so that the norm is the sum of the squares.
The common sign of the states of two deuterons is that of DeuteronPair in dd_cubic.py.

The energies of the shells are relative to the threshold 2 E_d in the same box.
"""
import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.fft as fft
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh

from .basis import HBARC
from .cubic import N_DOWN, N_UP, P_DOWN, P_UP, lattice_params
from .dd_cubic import coupling_for_binding, deuteron_energy, pair_energies
from .sources import CHANNELS as PAIR_CHANNELS

CHANNELS = {"dd": 2, "dpn": 2, "dd0": 0, "tp": 0}           # total spin
# Coefficients of D^dag_m D^dag_m' for two deuterons with the spin components m and m'
SPIN_COUPLING = {2: {(1, 1): 1.0}, 0: {(1, -1): 3**-0.5, (0, 0): -3**-0.5, (-1, 1): 3**-0.5}}
COMPONENTS = {2: ((P_UP, P_UP, N_UP, N_UP),), 0: ((P_UP, P_DOWN, N_UP, N_DOWN), (P_UP, P_UP, N_DOWN, N_DOWN), (P_DOWN, P_DOWN, N_UP, N_UP))}
# Products (coefficient, component of the proton, component of the neutron) of a pair with the spin component m
PAIR_SPIN = {1: ((1.0, P_UP, N_UP),), 0: ((2**-0.5, P_UP, N_DOWN), (2**-0.5, P_DOWN, N_UP)), -1: ((1.0, P_DOWN, N_DOWN),)}
# Directions and weights of the average over the angles, which is exact for polynomials of degree 7
DIRECTIONS = [(np.array(x)/np.sqrt(sum(np.array(x)**2)), w) for x, w in (((1, 0, 0), 6/21), ((1, 1, 0), 12*4/105), ((1, 1, 1), 8*9/280))]
E_DEUTERON, E_TRITON = -2.2246, -8.48                       # MeV, on the infinite lattice and in the box


@dataclass(frozen=True)
class Shell:
    """One shell of relative momenta."""
    q: tuple            # one momentum in units of 2 pi/(L a)
    n: int              # number of momenta
    energy: float       # energy of the two clusters in MeV relative to the threshold of two deuterons


@lru_cache(maxsize=None)
def scattering_params(a, L, S):
    """CubicParams with the deuteron at -2.2246 MeV on the infinite lattice, and for S = 0 with D fitted to the triton at -8.48 MeV in the box (tune_three_body).

    In the smallest boxes (L = 2 for a = 2 and 3 fm, and L = 3 for a = 2 fm) the triton has a lower energy for every D, since the box increases the binding. D of the next larger box is used there."""
    if S not in SPIN_COUPLING:
        raise ValueError("S has to be 0 or 2")
    a_t = coupling_for_binding(a, -E_DEUTERON)
    p = lattice_params(a, L, a_3s1=a_t)
    if S == 2:
        return p
    try:
        d = tune_three_body(p)
    except ValueError:
        if L > 4:
            raise
        d = scattering_params(a, L + 1, 0).d_3
    return lattice_params(a, L, a_3s1=a_t, d_3=d)


# Symmetries of the box

@lru_cache(maxsize=None)
def cube(L):
    """The images of all sites under the 48 symmetries of the cube, as an array [symmetry, site]. The momenta have the same images."""
    c, w = np.array(list(itertools.product(range(L), repeat=3))), np.array([L*L, L, 1])
    out = []
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            out.append(((c[:, axes]*np.array(signs)) % L) @ w)
    return np.array(out)


@lru_cache(maxsize=None)
def differences(L):
    """The site of x - y for all pairs of sites."""
    c = np.array(list(itertools.product(range(L), repeat=3)))
    return ((c[:, None] - c[None]) % L) @ np.array([L*L, L, 1])


def momentum_orbits(L):
    """The representative (q_1 <= q_2 <= q_3 <= L/2) and the sites of all momenta for each set that is related by the symmetries of the cube."""
    images, out, seen = cube(L), [], set()
    for q in itertools.combinations_with_replacement(range(L//2 + 1), 3):
        s = (q[0]*L + q[1])*L + q[2]
        if s not in seen:
            members = np.unique(images[:, s])
            seen.update(members.tolist())
            out.append((q, members))
    return out


def nucleon_energy(p, q):
    """Kinetic energy in MeV for the momentum q in units of 2 pi/(L a)."""
    return 2*p.hopping*sum(1 - np.cos(2*np.pi*np.asarray(x)/p.L) for x in q)


# Triton

def _triton(p, d, K):
    """Lowest energy in MeV and state for d = D/a^6, as in reports/dd_inelastic/triton_check.py. The positions of the two neutrons are relative to the proton."""
    L, N = p.L, p.n_sites
    g_1, g_0 = (PAIR_CHANNELS[c].coupling(p)/p.a**3 for c in ("3S1", "1S0"))
    e = 2*p.hopping*(1 - np.cos(2*np.pi*np.arange(L)/L))
    k = np.ogrid[tuple(slice(L) for _ in range(6))]
    T = sum(e[q] for q in k) + sum(e[(K[i] - k[i] - k[i + 3]) % L] for i in range(3))
    kinetic = lambda x: fft.ifftn(T*fft.fftn(x.reshape((L,)*6))).reshape(N, N)
    zero = 1.0*(np.arange(N) == 0)
    V_a = g_1*zero[:, None] + (g_1 + g_0)/2*zero[None, :] + g_0*np.eye(N) + d*np.outer(zero, zero)
    V_b = (g_1 + g_0)/2*(zero[:, None] + zero[None, :])
    off = (g_1 - g_0)/2

    def apply(v):
        a, b = v.reshape(2, N, N)
        b = (b - b.T)/2
        x, y = kinetic(a) + V_a*a, kinetic(b) + V_b*b
        x[:, 0] += off*np.sqrt(2)*b[:, 0]
        y[:, 0] += off/np.sqrt(2)*a[:, 0]
        y[0, :] -= off/np.sqrt(2)*a[:, 0]
        return np.concatenate([x.ravel(), y.ravel()])
    start = np.concatenate([np.exp(zero[:, None] + zero[None, :]).ravel(), np.zeros(N*N)]).astype(complex)
    E, v = eigsh(LinearOperator((2*N*N,)*2, matvec=apply, dtype=complex), k=1, which="SA", v0=start, tol=1e-10)
    return float(E[0]), v[:, 0].reshape(2, N, N)


def tune_three_body(p, energy=E_TRITON):
    """The coupling D in MeV fm^6 for which the triton with total momentum zero has the energy in the box of p. The values of reports/dd_inelastic/triton_check.txt have to be reproduced."""
    return brentq(lambda x: _triton(p, x, (0, 0, 0))[0] - energy, -10, 200, xtol=1e-7)*p.a**6


@lru_cache(maxsize=16)
def triton_state(p, K=(0, 0, 0)):
    """Energy in MeV and the functions a[x_1, x_2] and b[x_1, x_2] of the triton with spin up and the total momentum K, with sum |a|^2 + |b|^2 = 1.

    x_1 and x_2 are the positions relative to the proton in the first function and relative to the proton with spin down in the second one. The phase is that for which a[0, 0] is positive."""
    E, v = _triton(p, p.d_3/p.a**6, K)
    v = v*abs(v[0, 0, 0])/v[0, 0, 0]
    b = (v[1] - v[1].T)/2
    v = np.array([v[0], b])/np.sqrt(np.sum(np.abs(v[0])**2) + np.sum(np.abs(b)**2))
    if not np.any(K):
        v = v.real
    return E, v[0], v[1]


@lru_cache(maxsize=None)
def triton_energy(p, K=(0, 0, 0)):
    """The energy of triton_state, which is stored without the functions."""
    return triton_state(p, K)[0]


# Shells and states

@lru_cache(maxsize=None)
def shells(p, channel):
    """The list of the Shell of a channel with two clusters, in the order of the energies of the clusters in the box."""
    _two_clusters(channel)
    out, threshold = [], 2*deuteron_energy(p)
    for q, members in momentum_orbits(p.L):
        if channel == "tp":
            E = triton_energy(p, q) + nucleon_energy(p, q)
        else:
            E = 2*deuteron_energy(p, 2*np.pi*np.array(q)/p.L)
        out.append(Shell(q, len(members), float(E - threshold)))
    return sorted(out, key=lambda x: x.energy)


@lru_cache(maxsize=None)
def deuteron_wave(p, P):
    """The wavefunction of the deuteron with the total momentum P (in units of 2 pi/(L a)) for all momenta k of the proton, with the norm 1."""
    phi = 1/(pair_energies(p, 2*np.pi*np.array(P)/p.L).ravel() - deuteron_energy(p, 2*np.pi*np.array(P)/p.L))
    return phi/np.linalg.norm(phi)


@lru_cache(maxsize=None)
def breakup_states(p, P):
    """Energies in MeV relative to the threshold and wavefunctions chi[state, k] of the channel dpn, for a pair with the total momentum P and a deuteron with -P. k is the momentum of the proton of the pair.

    The states have the symmetry of the momentum P in the box and are even in the exchange of the proton and the neutron of the pair. The odd ones have the isospin 1 and are not coupled to two deuterons.
    """
    L, N = p.L, p.n_sites
    images, site = cube(L), (P[0]*L + P[1])*L + P[2]
    little = images[images[:, site] == site]
    swap = differences(L)[site]                         # P - k
    label = np.minimum(little.min(axis=0), little[:, swap].min(axis=0))     # orbits of k
    label = np.unique(label, return_inverse=True)[1].ravel()
    size = np.bincount(label)
    e = np.bincount(label, pair_energies(p, 2*np.pi*np.array(P)/L).ravel())/size
    g = PAIR_CHANNELS["3S1"].coupling(p)/p.a**3
    E, u = np.linalg.eigh(np.diag(e) + g/N*np.sqrt(np.outer(size, size)))
    chi = (u/np.sqrt(size)[:, None]).T[1:][:, label]    # the lowest state is the deuteron
    return E[1:] + deuteron_energy(p, 2*np.pi*np.array(P)/L) - 2*deuteron_energy(p), chi


def breakup_energies(p):
    """The keys (total momentum of the pair, number of its state) and energies of all states of the channel dpn, for the momenta in the order of momentum_orbits."""
    keys, energies = [], []
    for P, _ in momentum_orbits(p.L):
        E = breakup_states(p, P)[0]
        keys += [(P, i) for i in range(len(E))]
        energies.append(E)
    return keys, np.concatenate(energies)


def _pair_product(p, P, first, second, members):
    """G[x_2, x_3, x_4] = sum_P f_P(x_1, x_3) h_(-P)(x_2, x_4) for x_1 = 0 and the momenta P of an orbit. first and second are the wavefunctions f_P(k) and h_(-P)(k) for the representative P."""
    L, N = p.L, p.n_sites
    c = np.array(list(itertools.product(range(L), repeat=3)))
    minus, images = differences(L)[0], cube(L)
    site = (P[0]*L + P[1])*L + P[2]
    out = np.zeros((N,)*3)
    plane = np.exp(2j*np.pi*c @ c.T/L)                  # exp(i k x)
    D = differences(L)
    for Q in members:
        g = images[np.nonzero(images[:, site] == Q)[0][0]]
        f, h = np.zeros(N), np.zeros(N)
        f[g], h[g] = first, second
        # the neutrons have the momenta Q - k and -Q - k
        a = plane[D[Q]].T @ f/N                         # f_Q(0, x_3)
        b = (plane.T*h) @ plane[D[minus[Q]]]/N          # h_(-Q)(x_2, x_4)
        out += (a[None, :, None]*b[:, None, :]).real
    return out


def _two_pairs(p, G, spin):
    """The state sum_mm' c_mm' of two pairs with the function G[x_2, x_3, x_4] of _pair_product, which is symmetrized in the two pairs here."""
    S = max(sum(m) for m in spin)
    N, D = p.n_sites, differences(p.L)
    minus = D[0]
    i, j, k = np.ogrid[:N, :N, :N]
    swapped = G[minus[i], D[k, i], D[j, i]]             # exchange of the pairs
    chi = {}
    for (m, n), c in spin.items():
        for c1, a1, b1 in PAIR_SPIN[m]:
            for c2, a2, b2 in PAIR_SPIN[n]:
                chi[a1, b1, a2, b2] = chi.get((a1, b1, a2, b2), 0) + c*c1*c2
    out = []
    for a1, a2, b1, b2 in COMPONENTS[2 if S == 2 else 0]:
        x = np.zeros((N,)*3)
        for weight, H in ((chi.get((a1, b1, a2, b2), 0), G), (chi.get((a2, b2, a1, b1), 0), swapped)):
            x += weight*H
        for weight, H in ((chi.get((a1, b2, a2, b1), 0), G), (chi.get((a2, b1, a1, b2), 0), swapped)):
            x -= weight*H.transpose(0, 2, 1)
        out.append(x*np.sqrt(N)*(0.5 if a1 == a2 else 1.0))
    return np.array(out)


def _triton_nucleon(p, q, members):
    """The state n^(-1/2) sum_q [t^dag(q) p^dag(-q) - 3He^dag(q) n^dag(-q)]/2^(1/2) with the spin 0.

    A rotation of all spins (all isospins) by pi exchanges the components without a sign for the total spin (isospin) 0, so that the state is (1 + U)(1 + W) t^dag p^dag/2 for the flips U of the spin and W of the isospin.
    """
    L, N = p.L, p.n_sites
    c, D = np.array(list(itertools.product(range(L), repeat=3))), differences(L)
    images, site = cube(L), (q[0]*L + q[1])*L + q[2]
    _, a, b = triton_state(p, q)
    A, B = np.zeros((N,)*3), np.zeros((N,)*3)           # [w - x, y, z] for the proton of the triton at x and the other nucleon at w
    for Q in members:
        g = images[np.nonzero(images[:, site] == Q)[0][0]]
        phase = np.exp(-2j*np.pi*(c @ c[Q])/L)/N
        for f, out in ((a, A), (b, B)):
            r = np.zeros((N, N), complex)
            r[np.ix_(g, g)] = f
            out += (phase[:, None, None]*r[None]).real
    A, B = A/(2*np.sqrt(len(members))), B/(2*np.sqrt(len(members)))
    minus = D[0]
    x2, x3, x4 = np.ogrid[:N, :N, :N]
    up_down = A + A[minus[x2], D[x4, x2], D[x3, x2]] + A[D[x4, x3], minus[x3], D[x2, x3]] + A[D[x3, x4], D[x2, x4], minus[x4]]
    equal = np.sqrt(2)*(B - B[minus[x2], D[x3, x2], D[x4, x2]] + B[D[x4, x3], minus[x3], D[x2, x3]] - B[D[x3, x4], minus[x4], D[x2, x4]])
    return np.array([up_down, equal/2, equal/2])*np.sqrt(N)


def channel_state(p, channel, shell):
    """The normalized state of a channel and a shell as the amplitudes of dd_exact.FourNucleons. For dpn the shell is a pair (total momentum of the pair, number of its state)."""
    _known(channel)
    q = tuple(shell[0]) if channel == "dpn" else shell.q
    members = dict(momentum_orbits(p.L))[q]
    if channel == "tp":
        return _triton_nucleon(p, q, members)
    phi = deuteron_wave(p, q)                           # equal to the wavefunction for -q with k -> -k
    minus = differences(p.L)[0]
    if channel == "dpn":
        return _two_pairs(p, _pair_product(p, q, breakup_states(p, q)[1][shell[1]], phi[minus], members)/np.sqrt(len(members)), SPIN_COUPLING[2])
    return _two_pairs(p, _pair_product(p, q, phi, phi[minus], members)/np.sqrt(2*len(members)), SPIN_COUPLING[CHANNELS[channel]])


# Local pairs

def local_pairs(p, S, R):
    """The operator of two local pairs at the origin and at R, as a list of (coefficient, [(site, component), ...]) with one entry for each product of four operators c.

    The products have the order proton, neutron, proton, neutron of c^dag. For R = 0 all products are the four nucleons at one site and are added."""
    if S not in SPIN_COUPLING:
        raise ValueError("S has to be 0 or 2")
    o, R = (0, 0, 0), tuple(x % p.L for x in R)
    out = []
    for (m, n), c in SPIN_COUPLING[S].items():
        for c1, a1, b1 in PAIR_SPIN[m]:
            for c2, a2, b2 in PAIR_SPIN[n]:
                out.append((c*c1*c2, [(o, a1), (o, b1), (R, a2), (R, b2)]))
    if R != o:
        return out
    total, order = 0.0, (P_UP, N_UP, P_DOWN, N_DOWN)
    for c, nucleons in out:
        x = [order.index(s) for _, s in nucleons]
        if len(set(x)) == 4:
            total += c*(-1)**sum(u > v for u, v in itertools.combinations(x, 2))
    return [(total, [(o, s) for s in order])] if abs(total) > 1e-14 else []


def product_state(p, S, products):
    """The state L^(-3/2) sum_x O^dag(x) |0> for a list of products (coefficient, [(site, component), ...]) in any order of the operators c^dag, with the sign of channel_state."""
    N, D = p.n_sites, differences(p.L)
    out = np.zeros((len(COMPONENTS[S]),) + (N,)*3)
    for c, nucleons in products:
        sites, spins = [p.site(x) for x, _ in nucleons], [s for _, s in nucleons]
        for n, component in enumerate(COMPONENTS[S]):
            for perm in itertools.permutations(range(4)):
                if tuple(spins[i] for i in perm) != component:
                    continue
                sign = (-1)**sum(u > v for u, v in itertools.combinations(perm, 2))
                x = [sites[i] for i in perm]
                # the operators p n p n of the pairs differ by a sign from p p n n
                out[n][tuple(D[y, x[0]] for y in x[1:])] -= sign*c*(0.5 if component[0] == component[1] else 1.0)
    return out


def local_state(p, S, R):
    """The state O^dag |0> of local_pairs with total momentum zero as the amplitudes of dd_exact.FourNucleons, which is the fixed state for the comparison with the exact evolution."""
    return product_state(p, S, local_pairs(p, S, R))


# Dispersion

@lru_cache(maxsize=None)
def _harmonics(p, channel):
    """Coefficients of the energy of the clusters in the functions of the lattice, sum_j c_j [mean of cos(K x) over the orbit of x], for the relative momentum q. The deuteron uses 24 sites and the triton the box of p."""
    L = p.L if channel == "tp" else 24
    orbits = momentum_orbits(L)
    c = np.array(list(itertools.product(range(L), repeat=3)))
    if channel == "tp":
        E = np.array([triton_energy(p, q) for q, _ in orbits])
    else:
        E = np.array([2*deuteron_energy(p, 2*np.pi*np.array(q)/L, 48) for q, _ in orbits])
    n = np.array([len(m) for _, m in orbits])
    star = np.array([[np.mean(np.cos(2*np.pi*c[m] @ np.array(q)/L)) for q, _ in orbits] for _, m in orbits])      # [x, q]
    coefficient = (star*n) @ E/L**3*n                   # Fourier series of the energy
    keep = [j for j, (x, _) in enumerate(orbits) if 2*max(x) < L or channel == "tp"]
    order = sorted(keep, key=lambda j: -abs(coefficient[j]))[:60]
    points = [np.where(c[orbits[j][1]] > L/2, c[orbits[j][1]] - L, c[orbits[j][1]]) for j in order]
    return [(coefficient[j], x) for j, x in zip(order, points)]


@lru_cache(maxsize=None)
def _series(p, channel):
    """The lengths x in fm and the coefficients c of the averaged dispersion sum_j c_j [cos(q x_j) - 1], with equal lengths combined."""
    x, c = [], []
    for n, w in DIRECTIONS:
        for coefficient, points in _harmonics(p, channel):
            x.append(np.abs(points @ n)*p.a)
            c.append(np.full(len(points), w*coefficient/len(points)))
        if channel == "tp":
            x.append(np.abs(n)*p.a)
            c.append(np.full(3, -w*2*p.hopping))
    x, index = np.unique(np.round(np.concatenate(x), 10), return_inverse=True)
    return x, np.bincount(index.ravel(), np.concatenate(c))


def dispersion(p, channel, q):
    """Energy of the clusters in MeV relative to its value at q = 0, averaged over the angles, and its derivative in MeV fm for complex relative momenta q in fm^-1."""
    x, c = _series(p, channel)
    y = np.asarray(q, complex)[..., None]*x
    return (np.cos(y) - 1) @ c, -np.sin(y) @ (c*x)


@lru_cache(maxsize=None)
def band_top(p, channel):
    """The first maximum of the dispersion in MeV relative to its value at q = 0, and the momentum in fm^-1."""
    q = np.linspace(0, 1.8*np.pi/p.a, 721)
    E = dispersion(p, channel, q)[0].real
    down = np.nonzero(np.diff(E) <= 0)[0]
    i = down[0] if len(down) else len(q) - 1
    return float(E[i]), float(q[i])


def density_of_states(p, channel, E):
    """rho_c(E) = int d^3q/(2 pi)^3 delta(E - E_c(q)) in 1/(MeV fm^3) and the momentum q in fm^-1 from the measured dispersion of the clusters, for complex E relative to the threshold of two deuterons.

    The momentum is followed from small real energies. For real energies outside of the band and for complex energies for which the solution is not found the result is nan.
    """
    _two_clusters(channel)
    E = np.asarray(E, complex)
    return tuple(np.array(x).reshape(E.shape)[()] for x in zip(*[_momentum(p, channel, z) for z in E.ravel()]))


@lru_cache(maxsize=None)
def _momentum(p, channel, z):
    release = shells(p, channel)[0].energy if channel == "tp" else 0.0
    z = z - release                                     # relative to the threshold of the channel
    top, q_top = band_top(p, channel)
    if (z.imag == 0 and not 0 < z.real < top) or z == 0:
        return complex(np.nan), complex(np.nan)
    if z.imag == 0:
        x = np.linspace(0, q_top, 400)
        q = np.interp(z.real, dispersion(p, channel, x)[0].real, x) + 0j
        path = [z]
    else:
        q0 = 0.02/p.a
        start = dispersion(p, channel, np.array([q0]))[0][0]
        q, path = q0 + 0j, start + (z - start)*np.linspace(0, 1, 201)[1:]**2
    for w in path:
        for _ in range(30):
            e, s = (v[0] for v in dispersion(p, channel, np.array([q])))
            step = (e - w)/s
            q -= step
            if not np.isfinite(q) or abs(q) > 20/p.a:
                return complex(np.nan), complex(np.nan)
            if abs(step) < 1e-12:
                break
        else:
            return complex(np.nan), complex(np.nan)
    return q**2/(2*np.pi**2*dispersion(p, channel, np.array([q]))[1][0]), q


def _known(channel):
    if channel not in CHANNELS:
        raise ValueError(f"the channel has to be one of {tuple(CHANNELS)}")


def _two_clusters(channel):
    _known(channel)
    if channel == "dpn":
        raise ValueError("the channel dpn contains three clusters")
