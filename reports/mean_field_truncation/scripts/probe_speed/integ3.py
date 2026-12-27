import sys, time
import numpy as np
from rlm3d.exact_box import ExactNucleus, OpenBox
from rlm3d.probe_cubic import Probe
shape = tuple(int(x) for x in sys.argv[1:4]); n = int(sys.argv[4])
box = OpenBox(shape, float(sys.argv[5]), (20.0, -15.654)); X = ExactNucleus(box, n); N = box.N
E, psi = X.ground_state(); theta, right, J = box.probe((0, 0, 1.12*2.0/float(sys.argv[5]))); rho = X.density(psi)
ex = X.expectation(psi, X.act(X.one_body(right), psi) - 4*np.sum(right*rho)*psi)
h = box.h.astype(float)
T = 0.6
def total(P):
    def f(th, Y):
        a, b = P.derivative(th, Y)
        a = a + 1j*(h @ th - th @ h)
        b = b + 1j*(np.einsum("ka,alqp->klqp", h, Y) + np.einsum("la,kaqp->klqp", h, Y) - np.einsum("klap,aq->klqp", Y, h) - np.einsum("klqa,ap->klqp", Y, h))
        return a, b
    return f
add = lambda a, b, z: tuple(q + z*p for q, p in zip(a, b))
def rk4(f, x, dt, steps):
    out = [ex(*x)]
    for _ in range(steps):
        k1 = f(*x); k2 = f(*add(x, k1, dt/2)); k3 = f(*add(x, k2, dt/2)); k4 = f(*add(x, k3, dt))
        x = add(add(add(add(x, k1, dt/6), k2, dt/3), k3, dt/3), k4, dt/6); out.append(ex(*x))
    return np.array(out)
A = [0, -567301805773/1357537059087, -2404267990393/2016746695238, -3550918686646/2091501179385, -1275806237668/842570457699]
B = [1432997174477/9575080441755, 5161836677717/13612068292357, 1720146321549/2090206949498, 3134564353537/4481467310338, 2277821191437/14882151754819]
def ck45(f, x, dt, steps):
    out = [ex(*x)]; d = tuple(np.zeros_like(q) for q in x)
    for _ in range(steps):
        for a, b in zip(A, B):
            k = f(*x); d = tuple(a*p + dt*q for p, q in zip(d, k)); x = add(x, d, b)
        out.append(ex(*x))
    return np.array(out)
def strang(P, x, dt, steps):
    """exp(dt/2 free) and RK4 of the interaction for dt, i.e. the interaction picture replaced by a symmetric splitting."""
    e, w = P.levels; u = (w*np.exp(-1j*e*dt/2)) @ w.conj().T; f = P.derivative
    out = [ex(*x)]
    for _ in range(steps):
        x = P.free(*x, u)
        k1 = f(*x); k2 = f(*add(x, k1, dt/2)); k3 = f(*add(x, k2, dt/2)); k4 = f(*add(x, k3, dt))
        x = add(add(add(add(x, k1, dt/6), k2, dt/3), k3, dt/3), k4, dt/6)
        x = P.free(*x, u); out.append(ex(*x))
    return np.array(out)
for label, r, pairs in (("field", rho, None), ("no field", None, None)):
    P = Probe(h, box.V, r, 2, pairs)
    x0 = (theta.astype(complex), np.zeros((N,)*4, complex))
    ip = lambda dt: np.array([ex(*y) for y in P.evolve(theta, dt, round(T/dt))])
    ref = ip(0.0025); c0 = abs(ref[0])
    print(shape, 4*n, label)
    for dt in (0.005, 0.01, 0.02, 0.03):
        k = round(dt/0.0025); print("  interaction picture RK4 dt", dt, "error", np.abs(ip(dt) - ref[::k]).max()/c0, "evaluations", 4*round(T/dt))
    for dt in (0.0025, 0.005, 0.01, 0.015):
        k = round(dt/0.0025)
        print("  RK4 without the interaction picture dt", dt, "error", np.abs(rk4(total(P), x0, dt, round(T/dt)) - ref[::k]).max()/c0, "evaluations", 4*round(T/dt))
        print("  2 register RK4(5 stages) without the interaction picture dt", dt, "error", np.abs(ck45(total(P), x0, dt, round(T/dt)) - ref[::k]).max()/c0, "evaluations", 5*round(T/dt))
