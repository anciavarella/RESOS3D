"""Numba kernels for the derivative of the rank 2 in probe_cubic.py that use the range of V.

Every product of Y with rho in Probe.derivative is multiplied by an element of V. On the lattice V has at most 7 nonzero elements in each row, so that about 60 N^4 operations replace the products of order N^5, and no temporary
array of N^4 elements is required.

With the one-body Hamiltonian h the kernels also compute the hopping (hopping), so that the interaction picture and its products of order N^5 are not required.

The derivative is dY = i (H + H^T), where the transpose exchanges the two nucleons, H^T[k, l, k', l'] = H[l, k, l', k']. The function half computes H, and symmetrize forms dY in place. All coefficients of H are real. Therefore, the
complex arrays are passed as real arrays with twice the length in the last index (function real), and the products are products of real numbers in the precision of the arrays.

The kernels field_three, symmetrize_three, leading_three, and pair_from_three compute the derivative of the rank 3 in probe_rank3.py. They have the same cost N^7 as the form with numpy for the products with rho. However, all work arrays belong to
one pair of indices (k, l), so that no temporary array of N^6 elements is required.

Assumptions, which are checked in Kernels except for the last one:

- V and h are real and symmetric.
- rho is real and symmetric. An imaginary part above 1e-12 is an error, since it is not used.
- The density G of two nucleons is real, and G[k, l, k', l'] = G[l, k, l', k'].
- Y[k, l, k', l'] = Y[l, k, l', k']. This is conserved by the evolution, and it is checked only in the tests.
"""
import numpy as np
from numba import njit, prange

TOLERANCE = 1e-12
HOPPING = 1e-9          # elements of h below this value in MeV are errors of rounding in the sum over the momenta (one_body in probe_cubic.py)


def neighbors(V, threshold=0.0):
    """The indices and the values of the elements of each row with a magnitude above the threshold, as arrays (N, z). The first element is the diagonal one, and shorter rows are filled with zeros at the diagonal index."""
    N = len(V)
    rows = [[k] + [o for o in np.flatnonzero(np.abs(V[k]) > threshold) if o != k] for k in range(N)]
    z = max(map(len, rows))
    index, value = np.repeat(np.arange(N)[:, None], z, axis=1), np.zeros((N, z))
    for k, row in enumerate(rows):
        index[k, :len(row)], value[k, :len(row)] = row, V[k, row]
    return index, value


def real(x):
    """View of a complex array as a real one with the real and imaginary parts at the positions 2 p and 2 p + 1 of the last index."""
    return x.view(x.real.dtype)


@njit(parallel=True, cache=True)
def half(Y, H, theta, V, V_half, near, v, field, r, n2, r_row, r_col, left, right, left_x, right_x):
    """H of the interaction, for real views Y, H, and theta.

    near, v       neighbors of V, and V_half = V/2
    r, n2         rho and 2 V rho_diagonal
    r_row, r_col  r[near[p, j], o] and r[o, near[p, j]] with the index (j, o, p), where every p is repeated for the two parts of the complex number
    left, ...     sums for the terms in which both indices of one nucleon of Y are contracted (Kernels.derivative)
    """
    N, z = Y.shape[0], near.shape[1]
    for l in prange(N):
        row, acc, zero = np.empty(2*N, Y.dtype), np.empty(2*N, Y.dtype), np.zeros(1, Y.dtype)[0]
        T, U = np.zeros((z, N, 2*N), Y.dtype), np.zeros((z, N, 2*N), Y.dtype)
        if field:
            right[:, l], right_x[:, l] = 0, 0
        for k in range(N):
            M, D, v_kl = Y[k, l], H[k, l], V[k, l]
            # the terms of rank 2 of the commutator and the products of Y with the density at the sites
            for q in range(N):
                c = V_half[k, l] + n2[k] + n2[l] - n2[q]
                for p in range(N):
                    x = c - n2[p] - V_half[q, p]
                    D[q, 2*p] = x*M[q, 2*p]
                    D[q, 2*p + 1] = x*M[q, 2*p + 1]
            for q in range(N):
                x = V_half[k, l] - V_half[q, l]
                D[q, 2*l] += x*theta[k, 2*q]
                D[q, 2*l + 1] += x*theta[k, 2*q + 1]
            for p in range(N):
                x = V_half[k, l] - V_half[k, p]
                D[k, 2*p] += x*theta[l, 2*p]
                D[k, 2*p + 1] += x*theta[l, 2*p + 1]
            if not field:
                continue
            # the index k' of Y is replaced, a[q, p] = sum_o r[q, o] Y[k, l, o, p], for q near k and near l
            for first in (True, False):
                site = np.int64(k) if first else np.int64(l)
                for j in range(z):
                    x = v[site, j]
                    if x == 0 and not (first and j == 0):
                        continue
                    q = near[site, j]
                    row[:] = 0
                    for o in range(N):
                        y = r[q, o]
                        for p in range(2*N):
                            row[p] += y*M[o, p]
                    if first and j == 0:
                        left[k, l] = row
                    for p in range(2*N):
                        D[q, p] -= x*row[p]
            for j in range(z):                              # q near p
                acc[:] = 0
                for o in range(N):
                    for p in range(2*N):
                        acc[p] += r_row[j, o, p]*M[o, p]
                for p in range(N):
                    q, x = near[p, j], v[p, j]
                    D[q, 2*p] += x*acc[2*p]
                    D[q, 2*p + 1] += x*acc[2*p + 1]
            for q in range(N):                              # the sum with V[q, o] r[q, o]
                for j in range(z):
                    o = near[q, j]
                    x = v[q, j]*r[q, o]
                    if x != 0:
                        for p in range(2*N):
                            D[q, p] += x*M[o, p]
            for p in range(N):
                a, b = zero, zero
                for o in range(N):
                    a += M[p, 2*o]*r[k, o]
                    b += M[p, 2*o + 1]*r[k, o]
                left_x[k, l, 2*p], left_x[k, l, 2*p + 1] = a, b
            for o in range(N):
                x = r[k, o]
                for p in range(2*N):
                    right[o, l, p] += x*M[o, p]
                for p in range(N):
                    right_x[o, l, 2*p] += x*M[p, 2*o]
                    right_x[o, l, 2*p + 1] += x*M[p, 2*o + 1]
        if not field:
            continue
        # the index k of Y is replaced, a[k, l, q, p] = sum_o r[o, k] Y[o, l, q, p]
        for o in range(N):
            M = Y[o, l]
            for j in range(z):
                k = near[o, j]                              # the sum with V[o, k] r[o, k]
                x = v[o, j]*r[o, k]
                if x != 0:
                    D = H[k, l]
                    for q in range(N):
                        for p in range(2*N):
                            D[q, p] -= x*M[q, p]
                k = near[l, j]                              # k near l
                x = v[l, j]*r[o, k]
                if x != 0:
                    D = H[k, l]
                    for q in range(N):
                        for p in range(2*N):
                            D[q, p] -= x*M[q, p]
                for q in range(N):                          # k near q in T and k near p in U
                    x = r[o, near[q, j]]
                    for p in range(2*N):
                        T[j, q, p] += x*M[q, p]
                        U[j, q, p] += r_col[j, o, p]*M[q, p]
        for j in range(z):
            for q in range(N):
                x = v[q, j]
                if x != 0:
                    D = H[near[q, j], l]
                    for p in range(2*N):
                        D[q, p] += x*T[j, q, p]
                for p in range(N):
                    k, x = near[p, j], v[p, j]
                    H[k, l, q, 2*p] += x*U[j, q, 2*p]
                    H[k, l, q, 2*p + 1] += x*U[j, q, 2*p + 1]


@njit(parallel=True, cache=True)
def symmetrize(H):
    """H -> i (H + H^T) for a real view."""
    N = H.shape[0]
    for k in prange(N):
        for l in range(k, N):
            A, B = H[k, l], H[l, k]
            for q in range(N):
                for p in range(q if k == l else 0, N):
                    x, y = A[q, 2*p] + B[p, 2*q], A[q, 2*p + 1] + B[p, 2*q + 1]
                    A[q, 2*p], A[q, 2*p + 1] = -y, x
                    B[p, 2*q], B[p, 2*q + 1] = -y, x


@njit(parallel=True, cache=True)
def contract(Y, dY, theta, V, r, direct, exchange):
    """The two sums of Probe.one_from_two for W, which is dY without the terms of the commutator [V, Theta] of rank 2, i.e. direct[k, q] = sum W[k, a, q, b] r[a, b] and exchange[k, b] = sum W[k, a, q, b] r[a, q]."""
    N = Y.shape[0]
    for k in prange(N):
        w, zero = np.empty(2*N, Y.dtype), np.zeros(1, Y.dtype)[0]
        direct[k], exchange[k] = 0, 0
        for a in range(N):
            for q in range(N):
                M, D = Y[k, a, q], dY[k, a, q]
                for b in range(N):                          # W = dY - i (V[k, a] - V[q, b]) Y
                    x = V[k, a] - V[q, b]
                    w[2*b], w[2*b + 1] = D[2*b] + x*M[2*b + 1], D[2*b + 1] - x*M[2*b]
                x = V[k, a] - V[q, a]                       # the term with theta of the first nucleon
                w[2*a] += x*theta[k, 2*q + 1]
                w[2*a + 1] -= x*theta[k, 2*q]
                if q == k:                                  # and of the second one
                    for b in range(N):
                        x = V[k, a] - V[k, b]
                        w[2*b] += x*theta[a, 2*b + 1]
                        w[2*b + 1] -= x*theta[a, 2*b]
                s, t, y = zero, zero, r[a, q]
                for b in range(N):
                    s += w[2*b]*r[a, b]
                    t += w[2*b + 1]*r[a, b]
                    exchange[k, 2*b] += y*w[2*b]
                    exchange[k, 2*b + 1] += y*w[2*b + 1]
                direct[k, 2*q] += s
                direct[k, 2*q + 1] += t


@njit(parallel=True, cache=True)
def hopping(Y, H, near, h):
    """Add the hopping of the indices k and k', sum_a (h[k, a] Y[a, l, k', l'] - Y[k, l, a, l'] h[a, k']), to H. That of l and l' is given by the transpose. near and h are the neighbors of the one-body Hamiltonian."""
    N, z = Y.shape[0], near.shape[1]
    for l in prange(N):
        for k in range(N):
            M, D = Y[k, l], H[k, l]
            for q in range(N):
                x = h[k, 0] - h[q, 0]
                for p in range(2*N):
                    D[q, p] += x*M[q, p]
            for j in range(1, z):
                x = h[k, j]
                if x != 0:
                    A = Y[near[k, j], l]
                    for q in range(N):
                        for p in range(2*N):
                            D[q, p] += x*A[q, p]
            for q in range(N):
                for j in range(1, z):
                    x, a = h[q, j], near[q, j]
                    if x != 0:
                        for p in range(2*N):
                            D[q, p] -= x*M[a, p]


@njit(parallel=True, cache=True)
def traces(Y, m, direct, exchange):
    """direct[k, q] = sum Y[k, a, q, b] m[a, b] and exchange[k, b] = sum Y[k, a, q, b] m[a, q] for a real matrix m."""
    N = Y.shape[0]
    for k in prange(N):
        zero = np.zeros(1, Y.dtype)[0]
        direct[k], exchange[k] = 0, 0
        for a in range(N):
            for q in range(N):
                M, y, s, t = Y[k, a, q], m[a, q], zero, zero
                for b in range(N):
                    s += M[2*b]*m[a, b]
                    t += M[2*b + 1]*m[a, b]
                    exchange[k, 2*b] += y*M[2*b]
                    exchange[k, 2*b + 1] += y*M[2*b + 1]
                direct[k, 2*q] += s
                direct[k, 2*q + 1] += t


@njit(parallel=True, cache=True)
def add_scaled(out, A, x, B):
    """out = x[1] A + x[0] B for real views, where out can be A or B. x is in the precision of the others."""
    y, z = x
    for k in prange(A.shape[0]):
        a, b, c = A[k], B[k], out[k]
        for l in range(a.shape[0]):
            for q in range(a.shape[1]):
                for p in range(a.shape[2]):
                    c[l, q, p] = z*a[l, q, p] + y*b[l, q, p]


def combine(out, A, x, B, factor=1.0):
    """out = factor A + x B"""
    add_scaled(real(out), real(A), np.array([x, factor], real(A).dtype), real(B))


def free_in_place(Y, buffer, u):
    """Y -> exp(i h tau) Y exp(-i h tau) for all nucleons (two or three) with u = exp(-i h tau). The buffer is overwritten."""
    N, R, a, b = len(Y), Y.ndim//2, Y, buffer
    for v in (u.conj(),)*R + (u,)*R:            # each product moves the first index to the end, and the result of the last one is in Y, since their number is even
        np.matmul(a.reshape(N, -1).T, v, out=b.reshape(-1, N))
        a, b = b, a


@njit(parallel=True, cache=True)
def two_pairs(Y, G, V, near, v, M, M_turned, own, one, mixed, cross, weight):
    """The sums of Probe.one_from_three. M is Probe.near, M_turned[l, o, p] = M[p, l, o], and own is defined there.

    one[k, o]       the operators that remain belong to the same nucleon, without the diagonal part, for which weight[k, q] contains the sum of Y G for q = k'
    mixed[k, x]     different nucleons, with the first index k from Y
    cross[k, x, o]  the terms with the index x from G and o from Y before the sum over k

    The elements of G at the site x are multiplied by the sum of V[x, .] for the sites of their other indices. If x is near one of the two sites that are fixed in the loops, all elements of the matrix contribute, and otherwise only those in
    the rows and columns near x.
    """
    N, z = Y.shape[0], near.shape[1]
    for k in prange(N):
        T, acc, C = np.empty((N, 2*N), Y.dtype), np.empty(2*N, Y.dtype), cross[k]
        one[k], mixed[k], cross[k], weight[k] = 0, 0, 0, 0
        for l in range(N):
            A = Y[k, l]
            for o in range(N):
                for p in range(N):
                    T[p, 2*o], T[p, 2*o + 1] = A[o, 2*p], A[o, 2*p + 1]
            for o in range(N):
                for p in range(N):
                    a, b = A[o, 2*p], A[o, 2*p + 1]
                    x = M[k, l, p] - M[o, l, p] + own[l, p]
                    one[k, 2*o] += x*a
                    one[k, 2*o + 1] += x*b
                    x = M[k, l, o] - M_turned[l, o, p] + own[l, o]
                    mixed[k, 2*p] += x*a
                    mixed[k, 2*p + 1] += x*b
                    x = G[k, l, o, p]
                    weight[k, 2*o] += x*a
                    weight[k, 2*o + 1] += x*b
            # the operator c of the third nucleon at the site x
            for x in range(N):
                B, fixed = G[x, l], V[x, l] + V[k, x]
                acc[:] = 0
                if V[x, l] != 0 or V[k, x] != 0:
                    for o in range(N):
                        c = fixed - V[x, o]
                        for p in range(N):
                            y = (c - V[x, p])*B[o, p]
                            acc[2*p] += y*A[o, 2*p]
                            acc[2*p + 1] += y*A[o, 2*p + 1]
                else:
                    for j in range(z):
                        o, c = near[x, j], v[x, j]
                        if c != 0:
                            for p in range(N):
                                y = c*B[o, p]
                                acc[2*p] -= y*A[o, 2*p]
                                acc[2*p + 1] -= y*A[o, 2*p + 1]
                            for p in range(N):
                                y = c*B[p, o]
                                acc[2*p] -= y*T[o, 2*p]
                                acc[2*p + 1] -= y*T[o, 2*p + 1]
                for p in range(N):
                    mixed[k, 2*x] += acc[2*p]
                    mixed[k, 2*x + 1] += acc[2*p + 1]
            # the operator c^dag of the third nucleon at the site x
            B = G[k, l]
            for x in range(N):
                fixed, R = V[x, k] + V[x, l], C[x]
                if V[x, k] != 0 or V[x, l] != 0:
                    for p in range(N):
                        y = (fixed - V[x, p])*B[x, p]
                        for o in range(2*N):
                            R[o] += y*T[p, o]
                else:
                    for j in range(z):
                        p = near[x, j]
                        y = v[x, j]*B[x, p]
                        if y != 0:
                            for o in range(2*N):
                                R[o] -= y*T[p, o]
                for j in range(z):
                    o, c = near[x, j], v[x, j]
                    if c != 0:
                        for p in range(N):
                            acc[2*p] = B[x, p]*A[o, 2*p]
                            acc[2*p + 1] = B[x, p]*A[o, 2*p + 1]
                        for p in range(N):
                            R[2*o] -= c*acc[2*p]
                            R[2*o + 1] -= c*acc[2*p + 1]


# Rank 3 ------------------------------------------------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def field_three(Z, H, V, near, v, r, n, components):
    """H for the replacement C z of the terms of rank 4 (probe_rank3.py), for real views Z and H. The derivative is i times the sum of H over the six permutations of the nucleons (symmetrize_three).

    near, v   neighbors of V
    r, n      rho and V rho_diagonal
    """
    N, z = Z.shape[0], near.shape[1]
    for pair in prange(N*N):
        k, l = pair//N, pair % N
        A, D = Z[k, l], H[k, l]
        a, b = np.empty((N, N, 2*N)), np.empty((N, N, 2*N))
        c, trace = np.zeros((N, N, 2*N)), np.zeros((N, 2*N))                    # for the terms in which both indices of the third nucleon are contracted
        for m in range(N):
            # the index m of c^dag is replaced, a = sum_o r[o, m] Z[k, l, o], and b with V[o, m] r[o, m]
            a[:], b[:] = 0, 0
            for o in range(N):
                x, y, B = r[o, m], V[o, m]*r[o, m], A[o]
                for q in range(N):
                    for p in range(N):
                        for s in range(2*N):
                            a[q, p, s] += x*B[q, p, s]
                        if y != 0:
                            for s in range(2*N):
                                b[q, p, s] += y*B[q, p, s]
            for q in range(N):
                for p in range(N):
                    x, w = V[m, k] + V[m, l] - V[m, q] - V[m, p], components/2*(n[k] - n[q])
                    for s in range(N):
                        y = 0.5*(x - V[m, s])
                        D[m, q, p, 2*s] = w*A[m, q, p, 2*s] - 0.5*b[q, p, 2*s] - y*a[q, p, 2*s]
                        D[m, q, p, 2*s + 1] = w*A[m, q, p, 2*s + 1] - 0.5*b[q, p, 2*s + 1] - y*a[q, p, 2*s + 1]
            # the index k' of c is replaced, a = sum_o r[q, o] Z[k, l, m, o]
            B = A[m]
            for q in range(N):
                w, C = V[k, q] + V[l, q] + V[m, q], a[q]
                C[:] = 0
                for o in range(N):
                    x = r[q, o]
                    for p in range(N):
                        for s in range(2*N):
                            C[p, s] += x*B[o, p, s]
                for p in range(N):
                    x = w - V[q, p]
                    for s in range(N):
                        y = 0.5*(x - V[q, s])
                        D[m, q, p, 2*s] -= y*C[p, 2*s]
                        D[m, q, p, 2*s + 1] -= y*C[p, 2*s + 1]
                for j in range(z):
                    o = near[q, j]
                    x = 0.5*v[q, j]*r[q, o]
                    if x != 0:
                        for p in range(N):
                            for s in range(2*N):
                                D[m, q, p, s] += x*B[o, p, s]
            # c[m] = L[m] - R[m], where L is summed over the index of c with rho[m, .] and R over that of c^dag, and trace is the sum of L. The factors are components/2 for c of the third nucleon and -1 for c of the second one
            for q in range(N):
                for p in range(N):
                    for s in range(N):
                        x, y = B[q, p, 2*s], B[q, p, 2*s + 1]
                        w = components/2*r[m, s]
                        c[m, q, 2*p] += w*x
                        c[m, q, 2*p + 1] += w*y
                        trace[q, 2*p] += w*x
                        trace[q, 2*p + 1] += w*y
                        c[s, q, 2*p] -= w*x
                        c[s, q, 2*p + 1] -= w*y
                        w = r[m, p]
                        c[m, q, 2*s] -= w*x
                        c[m, q, 2*s + 1] -= w*y
                        trace[q, 2*s] -= w*x
                        trace[q, 2*s + 1] -= w*y
                        c[p, q, 2*s] += w*x
                        c[p, q, 2*s + 1] += w*y
        # the fourth nucleon is at the site x
        for x in range(N):
            for q in range(N):
                w = V[k, x] + V[l, x] - V[x, q]
                for p in range(N):
                    y = w - V[x, p]
                    s, t = y*trace[q, 2*p], y*trace[q, 2*p + 1]
                    for j in range(z):
                        o = near[x, j]
                        s += v[x, j]*c[o, q, 2*p]
                        t += v[x, j]*c[o, q, 2*p + 1]
                    D[x, q, p, 2*x] += s
                    D[x, q, p, 2*x + 1] += t


@njit(parallel=True, cache=True)
def symmetrize_three(H):
    """H -> i times the sum of H over the six permutations of the nucleons for a real view."""
    N = H.shape[0]
    for pair in prange(N*N):
        k, l = pair//N, pair % N
        if l < k:
            continue
        S = np.empty((N, N, 2*N))
        for m in range(l, N):
            A, B, C, D, E, F = H[k, l, m], H[l, k, m], H[m, l, k], H[k, m, l], H[l, m, k], H[m, k, l]
            for q in range(N):
                for p in range(N):
                    for s in range(N):
                        x = A[q, p, 2*s] + B[p, q, 2*s] + C[s, p, 2*q] + D[q, s, 2*p] + E[p, s, 2*q] + F[s, q, 2*p]
                        y = A[q, p, 2*s + 1] + B[p, q, 2*s + 1] + C[s, p, 2*q + 1] + D[q, s, 2*p + 1] + E[p, s, 2*q + 1] + F[s, q, 2*p + 1]
                        S[q, p, 2*s], S[q, p, 2*s + 1] = -y, x
            # all blocks are read before they are written, since some of them are equal if two of the sites are equal
            for q in range(N):
                for p in range(N):
                    for s in range(N):
                        x, y = S[q, p, 2*s], S[q, p, 2*s + 1]
                        A[q, p, 2*s], A[q, p, 2*s + 1] = x, y
                        B[p, q, 2*s], B[p, q, 2*s + 1] = x, y
                        C[s, p, 2*q], C[s, p, 2*q + 1] = x, y
                        D[q, s, 2*p], D[q, s, 2*p + 1] = x, y
                        E[p, s, 2*q], E[p, s, 2*q + 1] = x, y
                        F[s, q, 2*p], F[s, q, 2*p + 1] = x, y


@njit(parallel=True, cache=True)
def leading_three(Z, Y, dZ, V, add):
    """The terms of rank 3 of i [V, Y] and i [V, Z] for real views, which are added to dZ if add is True and written into it otherwise."""
    N = Z.shape[0]
    for pair in prange(N*N):
        k, l = pair//N, pair % N
        for m in range(N):
            A, D, first = Z[k, l, m], dZ[k, l, m], V[k, l] + V[k, m] + V[l, m]
            if not add:
                D[:] = 0
            for q in range(N):
                for p in range(N):
                    w = first - V[q, p]
                    for s in range(N):
                        x = w - V[q, s] - V[p, s]
                        D[q, p, 2*s] -= x*A[q, p, 2*s + 1]
                        D[q, p, 2*s + 1] += x*A[q, p, 2*s]
            # one nucleon is at one site, and the two others have the indices of Y
            for q in range(N):
                for p in range(N):
                    x = V[m, k] + V[m, l] - V[m, q] - V[m, p]
                    D[q, p, 2*m] -= x*Y[k, l, q, 2*p + 1]
                    D[q, p, 2*m + 1] += x*Y[k, l, q, 2*p]
                    x = V[l, k] + V[l, m] - V[l, q] - V[l, p]
                    D[q, l, 2*p] -= x*Y[k, m, q, 2*p + 1]
                    D[q, l, 2*p + 1] += x*Y[k, m, q, 2*p]
                    x = V[k, l] + V[k, m] - V[k, q] - V[k, p]
                    D[k, q, 2*p] -= x*Y[l, m, q, 2*p + 1]
                    D[k, q, 2*p + 1] += x*Y[l, m, q, 2*p]


@njit(parallel=True, cache=True)
def pair_from_three(Z, r, direct, exchange):
    """direct[k, l, k', l'] = sum Z[k, l, m, k', l', s] r[m, s] and exchange[k, l, k', s] = sum Z[k, l, m, k', p, s] r[m, p]."""
    N = Z.shape[0]
    for pair in prange(N*N):
        k, l = pair//N, pair % N
        S, T = direct[k, l], exchange[k, l]
        S[:], T[:] = 0, 0
        for m in range(N):
            for q in range(N):
                for p in range(N):
                    A, w, x, y = Z[k, l, m, q, p], r[m, p], 0.0, 0.0
                    for s in range(N):
                        x += r[m, s]*A[2*s]
                        y += r[m, s]*A[2*s + 1]
                    S[q, 2*p] += x
                    S[q, 2*p + 1] += y
                    for s in range(2*N):
                        T[q, s] += w*A[s]


class Kernels:
    """The derivative of the rank 2 for fixed V and rho. rho is None if no field is used. If the one-body Hamiltonian h is given, the derivative contains the hopping. dtype is that of Y, and the kernels compute in its precision. pairs is the density G of two
    nucleons, or None if their correlations are neglected."""

    def __init__(self, V, rho=None, components=4, h=None, dtype=complex, pairs=None):
        if np.iscomplexobj(V) or np.abs(V - V.T).max() > TOLERANCE*max(1, np.abs(V).max()):
            raise ValueError("V has to be real and symmetric")
        if rho is not None and (np.abs(np.imag(rho)).max() > TOLERANCE or np.abs(rho - rho.T).max() > TOLERANCE):
            raise ValueError("rho has to be real and symmetric")
        if h is not None and (np.abs(np.imag(h)).max() > TOLERANCE or np.abs(h - h.T).max() > TOLERANCE*np.abs(h).max()):
            raise ValueError("h has to be real and symmetric")
        self.N, self.field, self.components = len(V), rho is not None, components
        self.dtype = np.dtype(dtype)
        single = self.dtype.type(0).real.dtype
        N, convert = self.N, lambda x: np.ascontiguousarray(x, single)
        r = np.zeros((N, N)) if rho is None else np.real(rho)
        self.V, self.r, self.V_half = convert(V), convert(r), convert(V/2)
        self.near, v = neighbors(V)
        self.v = convert(v)
        self.n2 = convert(components/2*(V @ np.diag(r)))
        self.r_row = convert(np.repeat(r[self.near].transpose(1, 2, 0), 2, axis=2))
        self.r_col = convert(np.repeat(r[:, self.near].transpose(2, 0, 1), 2, axis=2))
        self.h = None
        if h is not None:
            self.near_h, value = neighbors(np.real(h), HOPPING)
            dense = np.zeros((N, N))
            np.add.at(dense, (np.arange(N)[:, None], self.near_h), value)
            self.value_h, self.h, self.commutator = convert(value), convert(dense), convert(dense @ r - r @ dense)
        self.G = None
        if pairs is not None:
            scale = np.abs(pairs).max()
            if np.abs(np.imag(pairs)).max() > TOLERANCE*scale or np.abs(pairs - pairs.transpose(1, 0, 3, 2)).max() > 1e-10*scale:
                raise ValueError("the density of two nucleons has to be real and symmetric under the exchange of the nucleons")
            G, s = np.real(pairs), np.arange(N)
            M = np.tensordot(V, G[:, s, :, s], axes=(1, 0))                 # sum over a of V[x, a] G[l, a, l', a]
            own = M[s, s] - M[s, :, s].T
            self.G, self.M, self.M_turned, self.own = (convert(x) for x in (G, M, M.transpose(1, 2, 0), own))
        self.sums = [np.zeros((N, N, N), self.dtype) for _ in range(4)]

    def contraction(self, kernel, Y, *args):
        """components*direct - exchange for one of the kernels contract and traces."""
        direct, exchange = np.empty((self.N,)*2, Y.dtype), np.empty((self.N,)*2, Y.dtype)
        kernel(real(Y), *args, real(direct), real(exchange))
        return self.components*direct - exchange

    def one_from_three(self, Y):
        """Probe.one_from_three."""
        N, s = self.N, np.arange(self.N)
        one, mixed, weight = (np.empty((N, N), self.dtype) for _ in range(3))
        cross = np.empty((N, N, N), self.dtype)
        two_pairs(real(Y), self.G, self.V, self.near, self.v, self.M, self.M_turned, self.own, *map(real, (one, mixed, cross, weight)))
        one[s, s] += self.V @ (weight.sum(axis=1) - weight.sum(axis=0))
        return 1j*(one - (mixed + cross.sum(axis=0))/self.components)

    def derivative(self, theta, Y, out):
        """The derivative of theta from the interaction, and from the hopping if h is given. That of Y is written into out."""
        N, V, h, s = self.N, self.V, self.h, np.arange(self.N)
        if Y.dtype != self.dtype or out.dtype != self.dtype:
            raise ValueError(f"the arrays have to be of the type {self.dtype}")
        theta = np.ascontiguousarray(theta, self.dtype)
        half(real(Y), real(out), real(theta), V, self.V_half, self.near, self.v, self.field, self.r, self.n2, self.r_row, self.r_col, *map(real, self.sums))
        if self.field:
            left, right, left_x, right_x = self.sums
            # the third nucleon is at the site x (Probe._spectator)
            spectator = lambda a, b: np.tensordot(V, a - b, axes=(0, 0)) + a.sum(axis=0)[None]*(V[:, :, None] - V[:, None, :])
            out[s, :, s, :] += self.components*spectator(left, right) - spectator(left_x, right_x)
        if h is not None:
            hopping(real(Y), real(out), self.near_h, self.value_h)
        symmetrize(real(out))
        new = np.zeros_like(theta)
        share = 0.5 if self.G is None else 1.0          # C z - C^2 z/2, or C z - C^2 z and the contraction with G
        if self.field:
            new -= share*self.contraction(contract, Y, real(out), real(theta), V, self.r)
        if self.G is not None:
            new += self.one_from_three(Y)
        if h is None:
            return new
        if self.field:
            # the replacement contains only the terms of rank 3, so that the contraction of the hopping of Y is subtracted
            x = self.contraction(traces, Y, self.r)
            new += share*1j*(h @ x - x @ h + self.contraction(traces, Y, self.commutator))
        return new + 1j*(h @ theta - theta @ h)
