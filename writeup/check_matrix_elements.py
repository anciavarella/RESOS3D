# Numerical checks of the formulas of hamiltonian_basis_note.tex and the monomial counts of its Table I.
# Run with the stateprep environment. The run takes about 20 seconds.
import numpy as np, math, itertools, time, sys
from numpy.polynomial.legendre import leggauss, legval
try:
    from scipy.special import sph_harm_y
    def Y(l, m, th, ph): return sph_harm_y(l, m, th, ph)
except ImportError:
    from scipy.special import sph_harm
    def Y(l, m, th, ph): return sph_harm(m, l, ph, th)

f = math.factorial
def cg(j1, m1, j2, m2, J, M):
    if m1 + m2 != M or J < abs(j1 - j2) or J > j1 + j2 or abs(m1) > j1 or abs(m2) > j2 or abs(M) > J:
        return 0.0
    pre = math.sqrt((2*J+1) * f(J+j1-j2) * f(J-j1+j2) * f(j1+j2-J) / f(j1+j2+J+1))
    pre *= math.sqrt(f(J+M) * f(J-M) * f(j1-m1) * f(j1+m1) * f(j2-m2) * f(j2+m2))
    s = 0.0
    for k in range(0, j1 + j2 - J + 1):
        d = [k, j1+j2-J-k, j1-m1-k, j2+m2-k, J-j2+m1+k, J-j1-m2+k]
        if min(d) < 0: continue
        s += (-1)**k / np.prod([float(f(x)) for x in d])
    return pre * s
def w3j(j1, j2, j3, m1, m2, m3):
    if m1 + m2 + m3 != 0: return 0.0
    return (-1)**(j1-j2-m3) / math.sqrt(2*j3+1) * cg(j1, m1, j2, m2, j3, -m3)
def gaunt(l, m, k, q, lp, mp):          # int Y*_lm Y_kq Y_lpmp
    return (-1)**m * math.sqrt((2*l+1)*(2*k+1)*(2*lp+1)/(4*math.pi)) * w3j(l, k, lp, 0, 0, 0) * w3j(l, k, lp, -m, q, mp)

def orbs(L): return [(l, m) for l in range(L+1) for m in range(-l, l+1)]
_ycache = {}
def Ymat(k, q, L):
    key = (k, q, L)
    if key not in _ycache:
        o = orbs(L)
        _ycache[key] = np.array([[gaunt(l, m, k, q, lp, mp) for (lp, mp) in o] for (l, m) in o])
    return _ycache[key]
def Ymat_conj(k, q, L): return (-1)**q * Ymat(k, -q, L)

def sphere(nth):
    x, w = leggauss(nth); nph = 2*nth
    ph = 2*np.pi*np.arange(nph)/nph
    TH, PH = np.meshgrid(np.arccos(x), ph, indexing='ij')
    W = np.outer(w, np.full(nph, 2*np.pi/nph))
    return TH.ravel(), PH.ravel(), W.ravel()

rng = np.random.default_rng(1)
print("== A. Gaunt coefficient against quadrature")
th, ph, w = sphere(16)
err = 0
for l in range(4):
    for lp in range(4):
        for k in range(5):
            for m in range(-l, l+1):
                for mp in range(-lp, lp+1):
                    for q in range(-k, k+1):
                        num = np.sum(w*np.conj(Y(l, m, th, ph))*Y(k, q, th, ph)*Y(lp, mp, th, ph))
                        err = max(err, abs(num - gaunt(l, m, k, q, lp, mp)))
print("   max error", err)

print("== B. contact: integral of four harmonics as a sum over pair L")
def gpair(l, m, lp, mp, L, M):   # int Y*_LM Y_lm Y_lpmp, closed form
    return math.sqrt((2*l+1)*(2*lp+1)/(4*math.pi*(2*L+1))) * cg(l, 0, lp, 0, L, 0) * cg(l, m, lp, mp, L, M)
err = 0; err2 = 0
o = orbs(2)
for _ in range(400):
    (l1, m1), (l2, m2), (l3, m3), (l4, m4) = [o[i] for i in rng.integers(0, len(o), 4)]
    num = np.sum(w*np.conj(Y(l1, m1, th, ph)*Y(l2, m2, th, ph))*Y(l3, m3, th, ph)*Y(l4, m4, th, ph))
    s = sum(gpair(l1, m1, l2, m2, L, M)*gpair(l3, m3, l4, m4, L, M) for L in range(0, 5) for M in range(-L, L+1))
    err = max(err, abs(num - s))
    L = int(rng.integers(0, 5)); M = int(rng.integers(-L, L+1))
    err2 = max(err2, abs(gpair(l1, m1, l2, m2, L, M) - gaunt(L, M, l1, m1, l2, m2)))
print("   max error", err, " closed form vs gaunt", err2)
# source: int Y*_l1m1 Y*_l2m2 = (-1)^m1 delta
num = np.sum(w*np.conj(Y(2, 1, th, ph)*Y(2, -1, th, ph))); print("   int Y*_21 Y*_2-1 =", num.real.round(12))

print("== C. pointwise identities for S12 and the solid harmonic")
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0+0j, -1])
I2 = np.eye(2)
sig = [sx, sy, sz]
sph = {1: -(sx + 1j*sy)/np.sqrt(2), 0: sz, -1: (sx - 1j*sy)/np.sqrt(2)}
def Sig2(q): return sum(cg(1, mu, 1, nu, 2, q)*np.kron(sph[mu], sph[nu]) for mu in (-1, 0, 1) for nu in (-1, 0, 1))
s1s2 = sum(np.kron(s, s) for s in sig)
def ang(v):
    r = np.linalg.norm(v); return r, np.arccos(v[2]/r), np.arctan2(v[1], v[0])
err = 0; err2 = 0
for _ in range(20):
    v1 = rng.normal(size=3); v2 = rng.normal(size=3); v = v1 - v2
    r, t_, p_ = ang(v); n = v/r
    S12 = 3*np.kron(sum(n[i]*sig[i] for i in range(3)), I2) @ np.kron(I2, sum(n[i]*sig[i] for i in range(3))) - s1s2
    rhs = np.sqrt(24*np.pi/5)*sum((-1)**q*Y(2, q, t_, p_)*Sig2(-q) for q in range(-2, 3))
    err = max(err, np.abs(S12 - rhs).max())
    r1, t1, p1 = ang(v1); r2, t2, p2 = ang(v2)
    for q in range(-2, 3):
        lhs = r**2*Y(2, q, t_, p_)
        bip = sum(cg(1, mu, 1, nu, 2, q)*Y(1, mu, t1, p1)*Y(1, nu, t2, p2) for mu in (-1, 0, 1) for nu in (-1, 0, 1))
        rhs = r1**2*Y(2, q, t1, p1) + r2**2*Y(2, q, t2, p2) - np.sqrt(40*np.pi/3)*r1*r2*bip
        err2 = max(err2, abs(lhs - rhs))
print("   S12 identity", err, " solid harmonic addition", err2)

# radial functions (fm units)
hc = 197.327; mpi = 138.0/hc; fpi = 92.2/hc; gA = 1.27; R0 = 1.0
V0 = gA**2*mpi**2/(48*np.pi*fpi**2)
def freg(r): return -np.expm1(-(r/R0)**4)
def WY(r): return np.exp(-mpi*r)/r*freg(r)
def WT(r): x = mpi*r; return (1 + 3/x + 3/x**2)*np.exp(-x)/r*freg(r)
def tfun(r): return WT(r)/r**2
sg, wg = leggauss(400); sg = 0.5*(sg+1); wg = 0.5*wg
def legcoef(F, r1, r2, kmax):
    x = 1 - 2*sg**2; r12 = np.sqrt((r1-r2)**2 + 4*r1*r2*sg**2)
    Fx = F(r12)*4*sg*wg
    return np.array([(2*k+1)/2*np.sum(Fx*legval(x, [0]*k+[1])) for k in range(kmax+1)])

def spatial_ops(lmax, r1, r2):
    """Two-particle orbital operators (index o1,o2,o1',o2') of the three interactions."""
    Lb = lmax + 2; nb = (Lb+1)**2; nt = (lmax+1)**2
    def tr(A): return A[:nt, :nt]
    def two(A, B): return np.einsum('ac,bd->abcd', tr(A), tr(B))
    one = np.eye(nb)
    # penalty: r1.r2
    pen = sum(r1*r2*4*np.pi/3*two(Ymat_conj(1, mu, Lb), Ymat(1, mu, Lb)) for mu in (-1, 0, 1))
    # central
    vk = legcoef(WY, r1, r2, 2*lmax)
    cen = sum(vk[k]*4*np.pi/(2*k+1)*two(Ymat_conj(k, kap, Lb), Ymat(k, kap, Lb))
              for k in range(2*lmax+1) for kap in range(-k, k+1))
    # tensor, one operator per q
    tk = legcoef(tfun, r1, r2, 2*lmax+2)
    ten = {}
    for q in range(-2, 3):
        S = 0
        for k in range(2*lmax+3):
            for kap in range(-k, k+1):
                A = Ymat_conj(k, kap, Lb); B = Ymat(k, kap, Lb); c = tk[k]*4*np.pi/(2*k+1)
                S = S + c*r1**2*two(A @ Ymat(2, q, Lb), B) + c*r2**2*two(A, B @ Ymat(2, q, Lb))
                for mu in (-1, 0, 1):
                    nu = q - mu
                    if abs(nu) > 1: continue
                    S = S - c*np.sqrt(40*np.pi/3)*r1*r2*cg(1, mu, 1, nu, 2, q)*two(A @ Ymat(1, mu, Lb), B @ Ymat(1, nu, Lb))
        ten[q] = S
    # contact angular delta: sum over pair L (same radius only)
    o = orbs(lmax)
    con = np.zeros((nt,)*4)
    for L in range(2*lmax+1):
        for M in range(-L, L+1):
            g = np.array([[gpair(l, m, lp, mp, L, M) for (lp, mp) in o] for (l, m) in o])
            con += np.einsum('ab,cd->abcd', g, g)
    return pen, cen, ten, con

print("== D. two-particle angular matrix elements against 4D quadrature (lmax=1, r1=1.0, r2=1.5)")
r1, r2 = 1.0, 1.5
pen, cen, ten, con = spatial_ops(1, r1, r2)
th, ph, w = sphere(24)
n1 = np.stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)], 1)
D = r1*n1[:, None, :] - r2*n1[None, :, :]
R12 = np.linalg.norm(D, axis=2)
TH12 = np.arccos(D[:, :, 2]/R12); PH12 = np.arctan2(D[:, :, 1], D[:, :, 0])
o = orbs(1); Yv = [Y(l, m, th, ph) for (l, m) in o]
fpen = r1*r2*(n1 @ n1.T); fcen = WY(R12)
ften = {q: WT(R12)*Y(2, q, TH12, PH12) for q in range(-2, 3)}
def me(F, a, b, c, d):
    return np.conj(Yv[a]*w) @ (F*Yv[d][None, :]*np.conj(Yv[b])[None, :]*w[None, :]).sum(1)*0 + \
           np.einsum('i,ij,j->', np.conj(Yv[a])*Yv[c]*w, F, np.conj(Yv[b])*Yv[d]*w)
ep = ec = et = 0
for _ in range(40):
    a, b, c, d = rng.integers(0, 4, 4); q = int(rng.integers(-2, 3))
    ep = max(ep, abs(me(fpen, a, b, c, d) - pen[a, b, c, d]))
    ec = max(ec, abs(me(fcen, a, b, c, d) - cen[a, b, c, d]))
    et = max(et, abs(me(ften[q], a, b, c, d) - ten[q][a, b, c, d]))
print("   penalty", ep, " central", ec, " tensor", et)

print("== F. Majorana identities on 4 modes with dense matrices")
def jw(N):
    X = np.array([[0, 1], [1, 0]], complex); Yp = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0+0j, -1])
    g = []
    for j in range(N):
        for P in (X, Yp):
            m = np.eye(1)
            for i in range(N): m = np.kron(m, Z if i < j else (P if i == j else np.eye(2)))
            g.append(m)
    return g
N = 4; g = jw(N); Id = np.eye(2**N)
cop = [(g[2*j] + 1j*g[2*j+1])/2 for j in range(N)]
vac = np.zeros(2**N); vac[0] = 1.0
assert all(np.allclose(c @ vac, 0) for c in cop)
def Gam(A):
    A = sorted(A); m = Id.copy()
    for a in A: m = m @ g[a]
    return 1j**(len(A)*(len(A)-1)//2 % 4)*m
print("   n_j = (1+Gamma)/2:", np.allclose(cop[1].conj().T @ cop[1], (Id + Gam([2, 3]))/2))
hop = cop[0].conj().T @ cop[2]; hop = hop + hop.conj().T
print("   hop 0-2 = (Gamma_{0,5} - Gamma_{1,4})/2:", np.allclose(hop, (Gam([0, 5]) - Gam([1, 4]))/2))
bad = 0
for _ in range(300):
    a = int(rng.integers(1, 7)); A = sorted(rng.choice(8, a, replace=False).tolist())
    qn = int(rng.choice([2, 4])); Q = sorted(rng.choice(8, qn, replace=False).tolist())
    if len(set(A) & set(Q)) % 2 == 0:
        if not np.allclose(Gam(A) @ Gam(Q), Gam(Q) @ Gam(A)): bad += 1
        continue
    B = sorted(set(A) ^ set(Q)); k = len(B)
    e = (qn*(qn-1)//2 + a*(a-1)//2 - k*(k-1)//2) % 4
    inv = sum(1 for i in Q for j in A if i > j)
    s = (1j**(e+1)*(-1)**inv)
    thh = 0.37
    R = np.cos(thh)*Id - 1j*np.sin(thh)*Gam(Q)
    if abs(s.imag) > 1e-12 or not np.allclose(R.conj().T @ Gam(A) @ R, np.cos(2*thh)*Gam(A) + s.real*np.sin(2*thh)*Gam(B)): bad += 1
print("   rotation rule failures:", bad)
# vacuum rule for <0| Gamma_M c^dag_a c^dag_b |0>
bad = 0
for M in itertools.chain.from_iterable(itertools.combinations(range(8), k) for k in range(0, 9)):
    occ = [(2*j in M) + (2*j+1 in M) for j in range(N)]
    for a in range(N):
        for b in range(a+1, N):
            val = vac @ Gam(M) @ cop[a].conj().T @ cop[b].conj().T @ vac
            pred = occ[a] == 1 and occ[b] == 1 and all(occ[j] != 1 for j in range(N) if j not in (a, b))
            if (abs(val) > 1e-12) != pred or (pred and abs(abs(val) - 1) > 1e-12): bad += 1
print("   vacuum rule failures:", bad)

def expand(coef, cre, ann, out):
    """coef * prod c^dag_cre * prod c_ann (in the given order) into Gamma monomials."""
    ops = [(j, -1j) for j in cre] + [(j, 1j) for j in ann]
    for bits in itertools.product((0, 1), repeat=len(ops)):
        c = coef/2**len(ops); idx = []
        for (j, ph_), b in zip(ops, bits):
            idx.append(2*j + b)
            if b: c = c*ph_
        # sort with sign, cancel pairs
        sgn = 1; lst = []
        for x in idx:
            pos = len(lst)
            while pos > 0 and lst[pos-1] > x: pos -= 1
            sgn *= (-1)**(len(lst) - pos)
            if pos > 0 and lst[pos-1] == x: lst.pop(pos-1)
            else: lst.insert(pos, x)
        k = len(lst)
        c = c*sgn*(-1j)**(k*(k-1)//2 % 4)      # prod gamma = i^{-k(k-1)/2} Gamma
        key = tuple(lst); out[key] = out.get(key, 0) + c
out = {}; ref = 0
for _ in range(30):
    a, b, c, d = rng.integers(0, N, 4); co = rng.normal()
    expand(co, [a, b], [d, c], out)
    ref = ref + co*cop[a].conj().T @ cop[b].conj().T @ cop[d] @ cop[c]
print("   Majorana expansion of c+c+cc:", np.allclose(ref, sum(v*Gam(k) for k, v in out.items())))

print("== E. full two-body operators: symmetry checks and term counts")
tt = sum(np.kron(s, s) for s in sig)                       # tau1.tau2, (t1 t2),(t1' t2')
def r4(M): return M.reshape(2, 2, 2, 2)
def Lops(lmax):
    o = orbs(lmax); n = len(o); Lz = np.diag([m for (l, m) in o]).astype(complex); Lp = np.zeros((n, n), complex)
    for i, (l, m) in enumerate(o):
        if m < l: Lp[o.index((l, m+1)), i] = math.sqrt(l*(l+1) - m*(m+1))
    return Lz, (Lp + Lp.conj().T)/2
def assemble(S, Sp, T):   # S[o1,o2,o1',o2'], Sp, T likewise -> V[(o1 s1 t1),(o2 s2 t2),(..),(..)]
    n = S.shape[0]
    V = np.einsum('abcd,efgh,ijkl->aeibfjcgkdhl', S, Sp, T)
    return V.reshape(4*n, 4*n, 4*n, 4*n)
CS, CT = -1.3, 0.4; A_ = 2; mN = 938.92/hc; om = 0.02
for lmax in (0, 1, 2):
    t0 = time.time()
    nt = (lmax+1)**2; d = 4*nt
    one_s = r4(np.eye(4)); ss = r4(s1s2); ttr = r4(tt)
    res = {}
    for label, (ra, rb) in (("same radius", (1.0, 1.0)), ("different radii", (1.0, 1.5))):
        pen, cen, ten, con = spatial_ops(lmax, ra, rb)
        Vpen = assemble(mN*om**2/A_*pen, one_s, one_s)       # (m w^2/2A) sum_{i!=j} -> factor 2 with the 1/2 of H
        Vope = assemble(V0*cen, ss, ttr) + sum(assemble(V0*np.sqrt(24*np.pi/5)*(-1)**q*ten[q], r4(Sig2(-q)), ttr) for q in range(-2, 3))
        parts = {"penalty": Vpen, "OPE": Vope}
        if label == "same radius":
            a_ = 0.5
            parts["contact"] = assemble(con/(a_*ra**2), CS*one_s + CT*ss, one_s)
        # symmetry checks
        Lz, Lx = Lops(lmax)
        Jz1 = np.kron(np.kron(Lz, np.eye(2)), np.eye(2)) + np.kron(np.kron(np.eye(nt), sz/2), np.eye(2))
        Jx1 = np.kron(np.kron(Lx, np.eye(2)), np.eye(2)) + np.kron(np.kron(np.eye(nt), sx/2), np.eye(2))
        Jz = np.kron(Jz1, np.eye(d)) + np.kron(np.eye(d), Jz1); Jx = np.kron(Jx1, np.eye(d)) + np.kron(np.eye(d), Jx1)
        for name, V in parts.items():
            M = V.reshape(d*d, d*d)
            herm = np.abs(M - M.conj().T).max(); cz = np.abs(M @ Jz - Jz @ M).max(); cx = np.abs(M @ Jx - Jx @ M).max()
            nz = int((np.abs(M) > 1e-12).sum())
            # Majorana form
            out = {}
            ia, ib, ic, idd = np.nonzero(np.abs(V) > 1e-12)
            for a, b, c, dd in zip(ia, ib, ic, idd):
                if label == "same radius": expand(0.5*V[a, b, c, dd], [a, b], [dd, c], out)
                else: expand(V[a, b, c, dd], [a, d+b], [d+dd, c], out)
            out = {k: v for k, v in out.items() if abs(v) > 1e-12}
            im = max([abs(v.imag) for v in out.values()] + [0.0])
            cnt = {k: sum(1 for key in out if len(key) == k) for k in (0, 2, 4)}
            vacE = sum(v.real*(-1)**(len(k)//2) for k, v in out.items() if all((k[i] % 2 == 0 and k[i+1] == k[i]+1) for i in range(0, len(k), 2)))
            res[(label, name)] = cnt
            print(f"   lmax={lmax} {label:16s} {name:8s} herm {herm:.1e} [V,Jz] {cz:.1e} [V,Jx] {cx:.1e} nonzero V {nz:7d}"
                  f" | Gamma: quartic {cnt[4]:6d} quadratic {cnt[2]:4d} const {cnt[0]} max imag {im:.1e} vacuum energy {vacE:.1e}")
            sys.stdout.flush()
    print(f"   (lmax={lmax} took {time.time()-t0:.0f} s)")

print("== G. extra checks")
for lmax in (1, 2):
    nt = (lmax+1)**2; d = 4*nt; Lb = lmax
    pen, cen, ten, con = spatial_ops(lmax, 1.0, 1.0)
    # contact as a sum of multipoles
    D = 0
    for lam in range(2*lmax+1):
        for mu in range(-lam, lam+1):
            D = D + np.einsum('ac,bd->abcd', Ymat_conj(lam, mu, Lb), Ymat(lam, mu, Lb))
    print(f"   lmax={lmax} contact = sum_lambda (2 lambda+1)/(4 pi) Pi^lambda:", np.abs(D - con).max())
    V = assemble(mN*om**2/A_*pen, one_s, one_s) + assemble(con/(0.5*1.0), CS*one_s + CT*ss, one_s)
    out = {}
    for a, b, c, dd in zip(*np.nonzero(np.abs(V) > 1e-12)):
        expand(0.5*V[a, b, c, dd], [a, b], [dd, c], out)
    out = {k: v for k, v in out.items() if abs(v) > 1e-12}
    quad = [k for k in out if len(k) == 2]
    print(f"   lmax={lmax} contact+penalty same radius: quartic", sum(1 for k in out if len(k) == 4),
          " quadratic all of the form (2j,2j+1):", all(k[0] % 2 == 0 and k[1] == k[0]+1 for k in quad), len(quad))
