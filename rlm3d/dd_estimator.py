"""LSZ reduction for two deuterons with S = 2 from the correlators of exact4b.py, which are used only as a reference.

With the operators "deuteron" the pair at one point is replaced by the wavefunction of the deuteron with the center at this point (TwoDeuterons.deuterons).

The operator i creates two pairs at the points x and y with the function phi_0s(R) g_i(rho), where R is the center of the pairs and rho their distance.
D_ij and D0_ij are the correlators at a complex energy with and without the exchange of nucleons between the pairs. With u_i(k) = <g_i|j_0(k rho)>
the amputated amplitude is

    T(k', k; E) = u(k')^T D0^-1 (D - D0) D0^-1 u(k) .

The propagator of the two pairs is <f|D0^-1|f> = (E - e_0 - s k^2/(2 m))/Z near its zero, which gives the threshold e_0, the factor s of the kinetic energy (s = 1 in
the continuum), and the overlap Z. The scattering amplitude is f = -(m/(2 pi)) Z T at the momentum of the energy, which is complex. T is computed at real
momenta and interpolated in the variable

    x = (w - kappa)/(w + kappa),    w^2 = k^2 + kappa^2,    kappa^2 = 2 m (B - E),

where B is the binding energy of the deuteron. The singularity at k^2 = -kappa^2 from the breakup of one pair is at |x| = 1. The mass in these
formulas is that of the continuum also if s differs from one.
"""
import numpy as np
from numba import njit, prange

from .basis import HBARC, M_N
from .nd_estimator import resolvent
from .tuning import E_DEUTERON


@njit(parallel=True, cache=True)
def _update(w, q, last, b):
    a = 0.0
    for i in prange(len(w)):
        w[i] -= b*last[i]
        a += w[i]*q[i]
    s = 0.0
    for i in prange(len(w)):
        w[i] -= a*q[i]
        s += w[i]*w[i]
    return a, np.sqrt(s)


@njit(parallel=True, cache=True)
def _scale(w, x):
    for i in prange(len(w)):
        w[i] *= x


@njit(parallel=True, cache=True)
def _gather(q, rows, out):
    for i in prange(len(rows)):
        out[i] = q[rows[i]]


def recursion(apply, v, rows, values, n_steps):
    """The coefficients of nd_estimator.lanczos for the sinks (rows, values) of TwoDeuterons.points. apply(x, out) writes H x to out.

    With rows = None the sinks are the rows of values with all amplitudes.
    """
    norm = np.linalg.norm(v)
    q, last, w = v/norm, np.zeros_like(v), np.zeros_like(v)
    alpha, beta, overlap, b, part = [], [], [], 0.0, None if rows is None else np.empty(len(rows))
    for _ in range(n_steps):
        if rows is not None:
            _gather(q, rows, part)
        overlap.append(values @ (q if rows is None else part))
        apply(q, w)
        a, b = _update(w, q, last, b)
        alpha.append(a)
        beta.append(b)
        _scale(w, 1/b)
        last, q, w = q, w, last
    return norm, np.array(alpha), np.array(beta), np.array(overlap)


def run(T, centers, width, n_steps, operators="point"):
    """The recursions of the full and of the disconnected correlator for the distances centers of the pairs.

    operators is "point" for two pairs at one point each and "deuteron" for the wavefunction of the deuteron.
    """
    p, b2 = T.p, HBARC**2/(4*T.p.m_n*T.p.omega)
    F_K = []
    for c in centers:
        def F(x, y, z, c=c):
            rho = np.sqrt(np.maximum(x**2 + y**2 - 2*x*y*z, 0))
            return (np.pi*b2)**-0.75*np.exp(-(x**2 + y**2 + 2*x*y*z)/(8*b2) - (rho - c)**2/(2*width**2))
        F_K.append(T.multipoles(F))
    m = p.a*T.r**2
    weight = (2*np.arange(2*p.l_max + 1) + 1)[:, None, None]*np.outer(m, m)
    out = dict(centers=np.array(centers), width=width, overlap=np.einsum('iKxy,jKxy,Kxy->ij', F_K, F_K, weight, optimize=True))
    if operators == "point":
        rows, values = T.points(F_K)
    else:
        pairs = T.deuterons()
        rows, values = None, np.array([T.deuteron_source(F, pairs) for F in F_K])
    for name in ("full", "disc"):
        parts = []
        for x in values:
            v = np.zeros(T.dim)
            v[slice(None) if rows is None else rows] = x
            v = T.project(v, name == "full")
            parts.append(recursion(lambda y, out: T.apply(y, name == "disc", out), v, rows, values, n_steps))
        out |= {f"{name}_{q}": np.array([c[k] for c in parts]) for k, q in enumerate(("norm", "alpha", "beta", "left"))}
    return out


RHO = np.linspace(0, 80, 8001)[1:]
STEP = RHO[1] - RHO[0]


def waves(centers, width):
    """The functions g_i on the grid RHO."""
    return np.exp(-(RHO - np.asarray(centers)[:, None])**2/(2*width**2))


def project(g, f):
    """<g_i|f> for a function f of the distance on the grid RHO."""
    return 4*np.pi*(g*RHO**2*f).sum(1)*STEP


def spherical(k):
    return np.sin(k*RHO)/(k*RHO)


def momentum(E, m_n=M_N):
    """The relative momentum in fm^-1 at the energy E = k^2/(2 m) above the threshold. The reduced mass is m."""
    return np.sqrt(2*m_n*np.asarray(E) + 0j)/HBARC


class Correlators:
    """D and D0 as functions of the energy relative to 2 E_d + 3 omega/2 from the output of run."""

    def __init__(self, data):
        self.g = waves(data["centers"], float(data["width"]))
        self.largest = float(data["centers"][-1])
        self.offset = 2*E_DEUTERON + 1.5*float(data["omega"])
        self.parts = {q: list(zip(*[data[f"{q}_{x}"] for x in ("norm", "alpha", "beta", "left")])) for q in ("full", "disc")}

    def __call__(self, E, n=None):
        out = []
        for name, factor in (("full", 2), ("disc", 1)):     # the projector on antisymmetric states is one half of 1 - P_12
            x = factor*np.array([resolvent(c, E + self.offset, n) for c in self.parts[name]]).T
            out.append((x + x.T)/2)
        return out


def threshold(correlators, g, length, m_n=M_N, degree=3):
    """e_0, s, and Z from <f|D0^-1|f>/<f|f> for two smooth functions f that are zero at the distance length.

    The zero in the energy is obtained from a polynomial through energies below the threshold and at Im E > 0. The dependence on the kinetic energy is
    linear, and the values are extrapolated to zero kinetic energy.
    """
    energies = np.array([-2, -1.5, -1, -0.5, -1 + 1j, -0.5 + 1j, 1j, 0.5 + 1j])
    inverse = [np.linalg.inv(correlators(E)[1]) for E in energies]
    rows = []
    for j in (1, 2):
        y = np.where(RHO < length, np.sin(j*np.pi*RHO/length)*np.cos(np.pi*RHO/(2*length)), 0)
        kinetic = HBARC**2/(2*m_n)*np.sum(np.gradient(y, STEP)**2)/np.sum(y**2)
        u = project(g, y/RHO)
        t = np.array([u @ d @ u for d in inverse])/(4*np.pi*np.sum(y**2)*STEP)
        A = np.vander(energies - kinetic, degree + 1, increasing=True)
        c = np.linalg.lstsq(np.concatenate([A.real, A.imag]), np.concatenate([t.real, t.imag]), rcond=None)[0]
        roots = np.roots(c[::-1])
        x = roots[np.argmin(np.abs(roots))].real
        rows.append((kinetic, x, 1/np.polynomial.polynomial.polyval(x, np.polynomial.polynomial.polyder(c))))
    (k1, x1, z1), (k2, x2, z2) = rows
    slope = (x2 - x1)/(k2 - k1)
    return x1 - slope*k1, 1 + slope, z1 - (z2 - z1)/(k2 - k1)*k1


def variable(k, E, m_n=M_N, binding=-E_DEUTERON):
    kappa = np.sqrt(2*m_n*(binding - E) + 0j)/HBARC
    w = np.sqrt(np.asarray(k)**2 + kappa**2 + 0j)
    return (w - kappa)/(w + kappa)


def interpolate(k, T, E, degree, m_n=M_N):
    """T at the momentum of the energy E from a polynomial of the given degree in x and x' fitted to the momenta k."""
    x, x0 = variable(k, E, m_n), variable(momentum(E, m_n), E, m_n)
    w = x0**np.arange(degree + 1) @ np.linalg.pinv(np.vander(x, degree + 1, increasing=True))
    return w @ T @ w


def k_cot_delta(correlators, g, k, E, e_0, Z, degree, m_n=M_N, n=None):
    """k cot(delta) in fm^-1 at the complex energy E above the threshold e_0 of the lattice."""
    D, D0 = correlators(E + e_0, n)
    q = np.linalg.solve(D0, np.array([project(g, spherical(x)) for x in k]).T)
    f = -m_n/(2*np.pi*HBARC**2)*Z*interpolate(k, q.T @ (D - D0) @ q, E, degree, m_n)
    return 1/f + 1j*momentum(E, m_n)


def effective_range(E, values, m_n=M_N):
    """The scattering length and the effective range in fm from k cot(delta) = -1/a + r k^2/2 at complex energies."""
    x = momentum(E, m_n)**2/2
    A = np.stack([np.ones(len(x)), x], axis=1)
    c = np.linalg.lstsq(np.concatenate([A.real, A.imag]), np.concatenate([np.real(values), np.imag(values)]), rcond=None)[0]
    return -1/c[0], c[1]
