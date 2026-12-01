"""Planted-support study. d=128, m=1024 unit atoms, support S of s=8 atoms drives a c=4 class label.
Feature splitting: each support atom has 3 near-duplicates with cosine mu. Nuisance: q atoms outside S whose
means differ between task and baseline inputs but are independent of the label (they dominate the task-vs-baseline contrast)."""
import numpy as np, json
def unit(X): return X / np.linalg.norm(X, axis=0, keepdims=True)
def ridge_acc(Xtr, ytr, Xte, yte, c):
    if Xtr.shape[1] == 0: return np.mean(yte == np.bincount(ytr).argmax())
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; A, Bt = (Xtr - mu) / sd, (Xte - mu) / sd
    Y = np.eye(c)[ytr]; n = len(A); i = np.arange(n); va = i % 5 == 0; best, bl = -1, 1.0
    for lam in [1e-2, 1e-1, 1, 10, 100]:
        W = np.linalg.solve(A[~va].T @ A[~va] + lam * np.eye(A.shape[1]), A[~va].T @ Y[~va]); a = np.mean((A[va] @ W).argmax(1) == ytr[va])
        if a > best: best, bl = a, lam
    W = np.linalg.solve(A.T @ A + bl * np.eye(A.shape[1]), A.T @ Y); return np.mean((Bt @ W).argmax(1) == yte)
def somp(D, T, k):
    T = T / np.linalg.norm(T); R = T.copy(); Q = np.zeros((D.shape[0], 0)); S = []
    for _ in range(k):
        Rw = D - Q @ (Q.T @ D); nr = (Rw ** 2).sum(0); sc = ((R.T @ Rw) ** 2).sum(0) / np.maximum(nr, 1e-12); sc[nr < 1e-10] = -1; sc[S] = -1
        i = int(sc.argmax()); S.append(i); q = Rw[:, i] / np.sqrt(nr[i]); Q = np.c_[Q, q]; R = R - np.outer(q, q @ R)
    return S
def ols(D, H, Y, k):
    A = H @ D; A = A - A.mean(0); R = Y - Y.mean(0); Qd = np.zeros((len(A), 0)); S = []
    for _ in range(k):
        Ar = A - Qd @ (Qd.T @ A); nr = (Ar ** 2).sum(0); sc = ((R.T @ Ar) ** 2).sum(0) / np.maximum(nr, 1e-12); sc[nr < 1e-10 * nr.max()] = -1; sc[S] = -1
        i = int(sc.argmax()); S.append(i); q = Ar[:, i] / np.sqrt(nr[i]); Qd = np.c_[Qd, q]; R = R - np.outer(q, q @ R)
    return S
def run(mu, q, seed, d=128, m=1024, s=8, c=4, n=3000, split=3):
    rng = np.random.default_rng(seed); D = unit(rng.standard_normal((d, m)))
    S = list(range(s)); nuis = list(range(s * (split + 1), s * (split + 1) + q))
    for j in S:   # near-duplicate split atoms with cosine mu to support atom j
        for t in range(split):
            idx = s + j * split + t; g = rng.standard_normal(d); g -= D[:, j] * (D[:, j] @ g); g /= np.linalg.norm(g)
            D[:, idx] = mu * D[:, j] + np.sqrt(1 - mu ** 2) * g
    Wy = rng.standard_normal((s, c))
    def sample(nn, task):
        a = np.zeros((nn, m)); a[:, S] = rng.exponential(1.0, (nn, s)) * (rng.random((nn, s)) < 0.5)
        if task and q: a[:, nuis] = rng.exponential(3.0, (nn, q))          # task-only nuisance features
        bg = rng.choice(np.arange(s * (split + 1) + q, m), (nn, 20)); np.put_along_axis(a, bg, rng.exponential(0.5, (nn, 20)), 1)
        H = a @ D.T + 0.05 * rng.standard_normal((nn, d)); y = (a[:, S] @ Wy + 0.3 * rng.standard_normal((nn, c))).argmax(1)
        return H, y
    H, y = sample(n, True); Hb, _ = sample(n, False)
    tr, te = np.arange(n) < 0.8 * n, np.arange(n) >= 0.8 * n
    Z, Zb = np.maximum(H[tr] @ D, 0), np.maximum(Hb @ D, 0)
    Y = np.eye(c)[y[tr]]; Hc = H[tr] - H[tr].mean(0); Sxy = Hc.T @ (Y - Y.mean(0)) / tr.sum()
    F = []
    for j in range(m):
        zj = Z[:, j]; grp = [zj[y[tr] == g] for g in range(c)]; mb = zj.mean()
        ssb = sum(len(gg) * (gg.mean() - mb) ** 2 for gg in grp if len(gg)); ssw = sum(((gg - gg.mean()) ** 2).sum() for gg in grp if len(gg)); F.append(ssb / (ssw + 1e-9))
    sel = dict(md=list(np.argsort(-np.abs(Z.mean(0) - Zb.mean(0)))[:s]), anova=list(np.argsort(-np.array(F))[:s]), cert=somp(D, Sxy, s), ols=ols(D, H[tr], Y, s))
    full = ridge_acc(H[tr], y[tr], H[te], y[te], c); maj = np.mean(y[te] == np.bincount(y[tr]).argmax()); out = {}
    for k, Ssel in sel.items():
        Q, _ = np.linalg.qr(D[:, Ssel]); ai = ridge_acc(H[tr] @ Q, y[tr], H[te] @ Q, y[te], c)
        P = np.eye(d) - Q @ Q.T; ao = ridge_acc(H[tr] @ P, y[tr], H[te] @ P, y[te], c)
        out[k] = ((ai - maj) / (full - maj), (ao - maj) / (full - maj), len(set(Ssel) & set(S)) / s)
    return out
res = {}
for mu, q in [(0.9, 0), (0.7, 2), (0.5, 4), (0.3, 8)]:
    R = [run(mu, q, sd) for sd in range(5)]
    res[f'{mu},{q}'] = {k: [float(np.mean([r[k][i] for r in R])) for i in range(3)] for k in R[0]}
    print(mu, q, {k: [round(v, 2) for v in res[f'{mu},{q}'][k]] for k in res[f'{mu},{q}']}, flush=True)
json.dump(res, open('synth.json', 'w'), indent=1)
