import numpy as np
W = np.arange(0, 80.1, 1.0)
lor = lambda e, w, eps: np.array([np.sum(w*eps/np.pi/((x - e)**2 + eps**2)) for x in W])
for name, shape, A in (("proj_2x2x2_4_exact", (2,2,2), 4), ("proj_2x2x2_8_exact", (2,2,2), 8), ("proj_2x2x2_16_exact", (2,2,2), 16)):
    d = np.load(name + ".npz"); S, K, e_ex, w_ex = d["S"], d["K"], d["e_ex"], d["w_ex"]
    N = 8; M = 64
    x = np.array([(i, j, k) for i in range(2) for j in range(2) for k in range(2)])
    ph = np.exp(1j*2.0*(x @ np.array([0, 0.79, 0.79])))
    diag = [l*N + l for l in range(N)]
    one = np.zeros(M); one[diag] = 1/A; thd = np.zeros(M, complex); thd[diag] = ph
    rng = np.random.default_rng(0)
    for noise in (3e-4, 1e-3, 3e-3):
        res = []
        for rep in range(8):
            n1 = rng.normal(size=S.shape); n2 = rng.normal(size=S.shape)
            Sn = S + noise*np.abs(S).max()*(n1 + n1.T)/2; Kn = K + noise*np.abs(K).max()*(n2 + n2.T)/2
            s2, U2 = np.linalg.eigh(Sn); keep = s2 > 1e-5*s2[-1]; B = U2[:, keep]/np.sqrt(s2[keep])
            cn = thd - (one @ Sn @ thd)/(one @ Sn @ one)*one
            w, V = np.linalg.eigh(B.T @ Kn @ B); f = np.abs(V.conj().T @ (B.T @ (Sn @ cn)))**2
            res.append([np.abs(lor(w, f, eps) - lor(e_ex, w_ex, eps)).max()/lor(e_ex, w_ex, eps).max()*100 for eps in (5, 10, 20)])
        res = np.array(res)
        print(f"{name} additive noise {noise:g} x largest element, cut 1e-5 (rank {keep.sum()}): eps 5/10/20 mean " + "/".join(f"{v:.1f}" for v in res.mean(axis=0)) + " max " + "/".join(f"{v:.1f}" for v in res.max(axis=0)))
