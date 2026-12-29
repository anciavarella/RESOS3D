import sys, numpy as np
W = np.arange(0, 80.1, 1.0)
lor = lambda e, w, eps: np.array([np.sum(w*eps/np.pi/((x - e)**2 + eps**2)) for x in W])
for name, shape, A in (("proj_2x2x2_4_exact", (2,2,2), 4), ("proj_2x2x2_8_exact", (2,2,2), 8), ("proj_2x2x2_16_exact", (2,2,2), 16), ("proj_3x2x2_4_exact", (3,2,2), 4), ("proj_2x2x2_4_correlated", (2,2,2), 4)):
    d = np.load(name + ".npz"); S, K, e_ex, w_ex = d["S"], d["K"], d["e_ex"], d["w_ex"]
    N = int(np.prod(shape)); M = N*N
    x = np.array([(i, j, k) for i in range(shape[0]) for j in range(shape[1]) for k in range(shape[2])])
    ph = np.exp(1j*2.0*(x @ np.array([0, 0.79, 0.79])))
    diag = [l*N + l for l in range(N)]
    one = np.zeros(M); one[diag] = 1/A; thd = np.zeros(M, complex); thd[diag] = ph
    c = thd - (one @ S @ thd)/(one @ S @ one)*one
    s, U = np.linalg.eigh(S)
    print(name, "S eigenvalues rel: smallest", " ".join(f"{v:.1e}" for v in s[:6]/s[-1]))
    for cut in (1e-6, 1e-5, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3):
        keep = s > cut*s[-1]; B = U[:, keep]/np.sqrt(s[keep])
        w, V = np.linalg.eigh(B.T @ K @ B); f = np.abs(V.conj().T @ (B.T @ (S @ c)))**2
        print(f"   cut {cut:g} rank {keep.sum()} " + "/".join(f"{np.abs(lor(w, f, eps) - lor(e_ex, w_ex, eps)).max()/lor(e_ex, w_ex, eps).max()*100:.2f}" for eps in (5, 10, 20)))
    # noise sensitivity: relative Gaussian noise on S and K (as from sampled densities), cut at 10x noise
    rng = np.random.default_rng(0)
    for noise in (1e-4, 1e-3, 1e-2):
        res = []
        for rep in range(5):
            n1 = rng.normal(size=S.shape); n2 = rng.normal(size=S.shape)
            Sn = S + noise*np.abs(S).max()*(n1 + n1.T)/2; Kn = K + noise*np.abs(K).max()*(n2 + n2.T)/2
            s2, U2 = np.linalg.eigh(Sn); keep = s2 > 10*noise*s2[-1]*np.sqrt(M)/np.sqrt(M); B = U2[:, keep]/np.sqrt(s2[keep])
            cn = thd - (one @ Sn @ thd)/(one @ Sn @ one)*one
            w, V = np.linalg.eigh(B.T @ Kn @ B); f = np.abs(V.conj().T @ (B.T @ (Sn @ cn)))**2
            res.append([np.abs(lor(w, f, eps) - lor(e_ex, w_ex, eps)).max()/lor(e_ex, w_ex, eps).max()*100 for eps in (5, 10, 20)])
        res = np.array(res)
        print(f"   noise {noise:g} of the largest element, cut 10 noise (rank {keep.sum()}): eps 5/10/20 mean " + "/".join(f"{v:.1f}" for v in res.mean(axis=0)) + " max " + "/".join(f"{v:.1f}" for v in res.max(axis=0)))
