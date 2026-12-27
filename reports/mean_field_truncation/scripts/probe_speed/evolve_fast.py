import numpy as np
from fast import Fast

def free_inplace(Y, B, u):
    """Y -> u^dag u^dag Y u u with the buffer B, result in Y."""
    N = Y.shape[0]
    a, b = Y, B
    for v in (u.conj(), u.conj(), u, u):
        np.matmul(a.reshape(N, -1).T, v, out=b.reshape(-1, N))
        a, b = b, a
    return Y

def evolve_fast(h, V, rho, theta0, dt, n_steps, dtype=np.complex128, every=1):
    N = len(h)
    F = Fast(V, rho, dtype)
    e, w = np.linalg.eigh(h)
    u = ((w*np.exp(-1j*e*dt/2)) @ w.conj().T).astype(dtype)
    ud = u.conj().T
    th = theta0.astype(dtype)
    Y, ACC, S, K = (np.zeros((N,)*4, dtype) for _ in range(4))
    for i in range(n_steps + 1):
        if i % every == 0:
            yield th, Y
        if i == n_steps:
            return
        k1t, _ = F.derivative(th, Y, K)
        k1t = ud @ k1t @ u; free_inplace(K, S, u)
        yt = ud @ th @ u; free_inplace(Y, S, u)
        np.multiply(K, dt/6, out=ACC); ACC += Y
        np.multiply(K, dt/2, out=S); S += Y
        k2t, _ = F.derivative(yt + dt/2*k1t, S, K)
        np.multiply(K, dt/2, out=S); S += Y
        K *= dt/3; ACC += K
        k3t, _ = F.derivative(yt + dt/2*k2t, S, K)
        np.multiply(K, dt, out=S); S += Y
        K *= dt/3; ACC += K
        st = ud @ (yt + dt*k3t) @ u; free_inplace(S, Y, u)
        k4t, _ = F.derivative(st, S, K)
        free_inplace(ACC, S, u)
        np.multiply(K, dt/6, out=Y); Y += ACC
        th = ud @ (yt + dt/6*k1t + dt/3*k2t + dt/3*k3t) @ u + dt/6*k4t
