"""Prototype of the derivative with the finite range of V and of the free evolution as a product of matrices of one direction (scratch, not part of the repository)."""
import numpy as np
from numba import njit, prange

def neighbors(V):
    N = len(V)
    z = max(int(np.count_nonzero(np.delete(V[k], k))) for k in range(N)) + 1
    nb = np.zeros((N, z), np.int64); vnb = np.zeros((N, z))
    for k in range(N):
        others = [o for o in np.flatnonzero(V[k]) if o != k]
        row = [k] + others
        nb[k] = row + [k]*(z - len(row)); vnb[k, :len(row)] = V[k, row]
    return nb, vnb

@njit(parallel=True, fastmath=True, cache=True)
def pass1(Y, D, r, V, n, nb, vnb, theta, rj, rr, left1, right1, left2, right2):
    N = Y.shape[0]; z = nb.shape[1]
    for l in prange(N):
        row = np.empty(N, Y.dtype); acc = np.empty(N, Y.dtype); T = np.empty((z, N, N), Y.dtype); Tq = np.empty((z, N, N), Y.dtype)
        right1[:, l, :] = 0; right2[:, l, :] = 0
        for k in range(N):
            M = Y[k, l]; Dk = D[k, l]; vkl = V[k, l]
            c0 = 0.5*vkl + 2*(n[k] + n[l])
            for q in range(N):
                cq = c0 - 2*n[q]
                for p in range(N):
                    Dk[q, p] = 1j*(cq - 2*n[p])*M[q, p]
            for q in range(N):
                for j in range(z):
                    p = nb[q, j]
                    Dk[q, p] -= 0.5j*vnb[q, j]*M[q, p]
            for q in range(N):
                Dk[q, l] += 0.5j*theta[k, q]*(vkl - V[q, l])
            for p in range(N):
                Dk[k, p] += 0.5j*theta[l, p]*(vkl - V[k, p])
            # T1, rows q near k and near l
            for side in range(2):
                c = np.int64(k) if side == 0 else np.int64(l)
                for j in range(z):
                    v = vnb[c, j]
                    if v == 0.0 and not (side == 0 and j == 0):
                        continue
                    q = nb[c, j]
                    row[:] = 0
                    for o in range(N):
                        x = r[q, o]
                        for p in range(N):
                            row[p] += x*M[o, p]
                    if side == 0 and j == 0:
                        left1[k, l, :] = row
                    for p in range(N):
                        Dk[q, p] -= 1j*v*row[p]
            # T1, q near p
            for j in range(z):
                acc[:] = 0
                R = rj[j]
                for o in range(N):
                    for p in range(N):
                        acc[p] += R[o, p]*M[o, p]
                for p in range(N):
                    Dk[nb[p, j], p] += 1j*vnb[p, j]*acc[p]
            # B1
            for q in range(N):
                for j in range(z):
                    o = nb[q, j]
                    x = 1j*vnb[q, j]*r[q, o]
                    if x != 0:
                        for p in range(N):
                            Dk[q, p] += x*M[o, p]
            # parts of the spectator
            for p in range(N):
                s = 0j
                for o in range(N):
                    s += M[p, o]*r[k, o]
                left2[k, l, p] = s
            for o in range(N):
                x = r[k, o]
                for p in range(N):
                    right1[o, l, p] += x*M[o, p]
                    right2[o, l, p] += x*M[p, o]
        # T2, the index k of Y is contracted
        T[:] = 0; Tq[:] = 0
        for o in range(N):
            Yo = Y[o, l]
            for j in range(z):
                k = nb[o, j]
                x = vnb[o, j]*r[o, k]
                if x != 0:
                    Dk = D[k, l]
                    for q in range(N):
                        for p in range(N):
                            Dk[q, p] -= 1j*x*Yo[q, p]
            for j in range(z):
                k = nb[l, j]
                x = vnb[l, j]*r[o, k]
                if x != 0:
                    Dk = D[k, l]
                    for q in range(N):
                        for p in range(N):
                            Dk[q, p] -= 1j*x*Yo[q, p]
            for j in range(z):
                for q in range(N):
                    x = r[o, nb[q, j]]
                    for p in range(N):
                        Tq[j, q, p] += x*Yo[q, p]
                        T[j, q, p] += rr[j, o, p]*Yo[q, p]
        for j in range(z):
            for q in range(N):
                k = nb[q, j]; v = vnb[q, j]
                if v != 0:
                    for p in range(N):
                        D[k, l, q, p] += 1j*v*Tq[j, q, p]
                for p in range(N):
                    D[nb[p, j], l, q, p] += 1j*vnb[p, j]*T[j, q, p]

@njit(parallel=True, cache=True)
def symmetrize(D):
    N = D.shape[0]
    for k in prange(N):
        for l in range(k, N):
            A = D[k, l]; B = D[l, k]
            for q in range(N):
                for p in range(N):
                    if l > k or p >= q:
                        s = A[q, p] + B[p, q]
                        A[q, p] = s; B[p, q] = s

@njit(parallel=True, fastmath=True, cache=True)
def theta_pass(Y, D, r, V, nb, vnb, theta, out):
    N = Y.shape[0]; z = nb.shape[1]
    for k in prange(N):
        t1 = np.empty(N, Y.dtype); t2 = np.empty(N, Y.dtype)
        out[k, :] = 0
        for a in range(N):
            M = Y[k, a]; Dk = D[k, a]; vka = V[k, a]
            t1[:] = 0; t2[:] = 0
            for q in range(N):
                s = 0j; x = r[a, q]
                for b in range(N):
                    w = Dk[q, b] - 1j*vka*M[q, b]
                    s += w*r[a, b]
                    t2[b] += w*x
                for j in range(z):
                    b = nb[q, j]
                    w = 1j*vnb[q, j]*M[q, b]
                    s += w*r[a, b]
                    t2[b] += w*x
                t1[q] += s
            for q in range(N):
                w = -1j*theta[k, q]*(vka - V[q, a])
                t1[q] += w*r[a, a]; t2[a] += w*r[a, q]
            for b in range(N):
                w = -1j*theta[a, b]*(vka - V[k, b])
                t1[k] += w*r[a, b]; t2[b] += w*r[a, k]
            for q in range(N):
                out[k, q] -= 0.5*(4*t1[q] - t2[q])

class Fast:
    def __init__(self, V, rho, dtype=np.complex128):
        self.V = np.ascontiguousarray(V, float); self.r = np.ascontiguousarray(rho, float); self.N = N = len(V)
        self.n = self.V @ np.diag(self.r)
        self.nb, self.vnb = neighbors(self.V)
        self.rj = np.ascontiguousarray(np.array([self.r[self.nb[:, j]].T for j in range(self.nb.shape[1])]))   # rj[j][o, p] = r[nb[p, j], o]
        self.rr = np.ascontiguousarray(np.array([self.r[:, self.nb[:, j]] for j in range(self.nb.shape[1])]))   # rr[j][o, p] = r[o, nb[p, j]]
        self.small = [np.empty((N, N, N), dtype) for _ in range(4)]
        self.dtype = dtype
    def derivative(self, theta, Y, D):
        V, N = self.V, self.N
        l1, r1, l2, r2 = self.small
        pass1(Y, D, self.r, V, self.n, self.nb, self.vnb, theta, self.rj, self.rr, l1, r1, l2, r2)
        X = 4j*(np.tensordot(V, l1 - r1, axes=(0, 0)) + l1.sum(axis=0)[None]*(V[:, :, None] - V[:, None, :]))
        X -= 1j*(np.tensordot(V, l2 - r2, axes=(0, 0)) + l2.sum(axis=0)[None]*(V[:, :, None] - V[:, None, :]))
        s = np.arange(N)
        D[:, s, :, s] += X.astype(self.dtype)
        symmetrize(D)
        dtheta = np.empty((N, N), self.dtype)
        theta_pass(Y, D, self.r, V, self.nb, self.vnb, theta, dtheta)
        return dtheta, D

@njit(parallel=True, fastmath=True, cache=True)
def apply_axis(x, U, stride):
    """x (flat) -> U applied along the axis with the given stride and the length len(U), in place."""
    La = U.shape[0]; block = La*stride; nblocks = x.size//block; chunk = min(stride, 2048)
    for b in prange(nblocks):
        tmp = np.empty((La, chunk), x.dtype)
        base = b*block
        for i0 in range(0, stride, chunk):
            c = min(chunk, stride - i0)
            for m in range(La):
                for i in range(c):
                    tmp[m, i] = x[base + m*stride + i0 + i]
            for j in range(La):
                o = base + j*stride + i0
                for i in range(c):
                    x[o + i] = U[j, 0]*tmp[0, i]
                for m in range(1, La):
                    u = U[j, m]
                    for i in range(c):
                        x[o + i] += u*tmp[m, i]

@njit(parallel=True, fastmath=True, cache=True)
def apply_last(x, U):
    """The same for the last axis (stride 1)."""
    La = U.shape[0]; n = x.size//La
    for b in prange(n):
        tmp = np.empty(La, x.dtype)
        for m in range(La):
            tmp[m] = x[b*La + m]
        for j in range(La):
            s = U[j, 0]*tmp[0]
            for m in range(1, La):
                s += U[j, m]*tmp[m]
            x[b*La + j] = s

def free_kron(Y, us, shape):
    """In place. us are the matrices u of the three directions, with u = kron(u_x, u_y, u_z)."""
    x = Y.reshape(-1); stride = x.size
    for index in range(4):
        for d in range(3):
            stride //= shape[d]
            U = np.ascontiguousarray(us[d].conj().T.T if index < 2 else us[d].T)      # creation: sum_a conj(u)[a, k] Y[a] ; annihilation: sum_a Y[a] u[a, k]
            if index < 2:
                U = np.ascontiguousarray(us[d].conj().T)
            if stride == 1:
                apply_last(x, U.astype(Y.dtype))
            else:
                apply_axis(x, U.astype(Y.dtype), stride)
    return Y


@njit(fastmath=True, cache=True)
def _axis(x, U, stride, tmp):
    """Serial form of apply_axis for a block x that is in the cache; tmp has the shape (len(U), >= stride)."""
    La = U.shape[0]; block = La*stride
    for base in range(0, x.size, block):
        for m in range(La):
            for i in range(stride):
                tmp[m, i] = x[base + m*stride + i]
        for j in range(La):
            o = base + j*stride
            u = U[j, 0]
            for i in range(stride):
                x[o + i] = u*tmp[0, i]
            for m in range(1, La):
                u = U[j, m]
                for i in range(stride):
                    x[o + i] += u*tmp[m, i]

@njit(parallel=True, fastmath=True, cache=True)
def free_two_pass(Y, Uc, Ua, c):
    """Uc and Ua are the matrices of the three directions for the indices of c^dag and of c. The directions may have different lengths."""
    N = Y.shape[0]; NN = N*N
    x = Y.reshape(NN, NN)
    n0, n1, n2 = Uc[0].shape[0], Uc[1].shape[0], Uc[2].shape[0]
    big = max(n0, n1, n2)
    # the indices k' and l', for which a slice Y[k, l] is contiguous
    for kl in prange(NN):
        tmp = np.empty((big, NN), Y.dtype)
        B = x[kl]
        s = NN
        for index in range(2):
            for d in range(3):
                s //= Ua[d].shape[0]
                _axis(B, Ua[d], s, tmp)
    # the indices k and l, in blocks of c values of (k', l')
    for ib in prange((NN + c - 1)//c):
        i0 = ib*c; w = min(c, NN - i0)
        buf = np.empty(NN*w, Y.dtype); tmp = np.empty((big, NN*w), Y.dtype)
        for kl in range(NN):
            for i in range(w):
                buf[kl*w + i] = x[kl, i0 + i]
        s = NN*w
        for index in range(2):
            for d in range(3):
                s //= Uc[d].shape[0]
                _axis(buf, Uc[d], s, tmp)
        for kl in range(NN):
            for i in range(w):
                x[kl, i0 + i] = buf[kl*w + i]

def free2(Y, us, c=16):
    Uc = tuple(np.ascontiguousarray(u.conj().T).astype(Y.dtype) for u in us)
    Ua = tuple(np.ascontiguousarray(u.T).astype(Y.dtype) for u in us)
    free_two_pass(Y, Uc, Ua, c)
    return Y
