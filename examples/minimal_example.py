"""Minimal working example (NumPy only, runs on a laptop CPU in a few seconds).

A toy network reads a d-dimensional activation h through a low-dimensional linear map and
predicts one of c classes. From activations and predictions alone we compute

  * the readout subspace       col(Sigma^{-1} Sigma_hy)   (sufficient for linear decoding),
  * the cross-covariance subspace col(Sigma_hy)           (necessary: erasing it removes the target),

and check the statements of the paper on this example:

  1. decoding: a linear probe restricted to the readout subspace matches the full probe, and
     erasing the cross-covariance subspace leaves no linear trace of the target;
  2. causality: erasing either closed-form subspace changes the toy network's predictions far
     more often than erasing a random subspace of the same rank (in the language models of the
     paper the readout is causally inert; that contrast needs the LLM scripts to reproduce);
  3. Stein identity: col(Sigma_hy) coincides with col(Sigma G^T), G the mean Jacobian of the logits;
  4. Cert-SAE: greedy selection of dictionary atoms captures the cross-covariance target with a
     certificate eta_k, and beats ranking atoms by class-mean difference.

Usage:  python minimal_example.py
"""
import numpy as np

rng = np.random.default_rng(0)
d, q, c, n, m = 64, 8, 4, 20000, 256      # activation dim, read dim, classes, samples, dictionary atoms


def orth(M, tol=1e-6):
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > s[0] * tol]


def principal_cosines(A, B):
    return np.linalg.svd(orth(A).T @ orth(B), compute_uv=False)


# ---------------------------------------------------------------- toy network and data
evals = 1.0 / (1.0 + np.arange(d)) ** 1.5                      # anisotropic activation covariance
U0 = orth(rng.standard_normal((d, d)))
Sigma_half = U0 * np.sqrt(evals)
M = rng.standard_normal((q, d)) / np.sqrt(d)                   # the directions the network reads
M = M @ (U0 * (evals ** -0.25)) @ U0.T                         # reads lean toward low-variance directions
W2 = rng.standard_normal((c, q)) * 3.0


def logits(H):
    return np.tanh(H @ M.T) @ W2.T


def sample(k):
    return rng.standard_normal((k, d)) @ Sigma_half.T


H, Hte = sample(n), sample(5000)
pred, pred_te = logits(H).argmax(1), logits(Hte).argmax(1)
Y = np.eye(c)[pred]

# ---------------------------------------------------------------- the two closed-form subspaces
Hc, Yc = H - H.mean(0), Y - Y.mean(0)
Sigma = Hc.T @ Hc / n
Sxy = Hc.T @ Yc / n                                            # cross-covariance  (d x c, rank c-1)
B = np.linalg.solve(Sigma + 1e-6 * np.trace(Sigma) / d * np.eye(d), Sxy)   # least-squares readout
Q_cov, Q_read = orth(Sxy), orth(B)
Q_rand = orth(rng.standard_normal((d, c - 1)))
print(f"rank of both subspaces: {Q_cov.shape[1]} (= c - 1)")
print("principal cosines between readout and cross-covariance subspaces:",
      np.round(principal_cosines(Q_read, Q_cov), 3))


# ---------------------------------------------------------------- 1. decoding
def probe_acc(Xtr, Xte):
    Xtr1 = np.c_[Xtr, np.ones(len(Xtr))]; Xte1 = np.c_[Xte, np.ones(len(Xte))]
    Wp = np.linalg.lstsq(Xtr1, Y, rcond=None)[0]
    return float(((Xte1 @ Wp).argmax(1) == pred_te).mean())


def erase(X, Q):
    mu = H.mean(0)
    return X - ((X - mu) @ Q) @ Q.T


print("\n1. linear decoding of the predicted class (held-out accuracy, chance = %.2f)" % (np.bincount(pred_te).max() / len(pred_te)))
print(f"   full activation                       {probe_acc(H, Hte):.3f}")
print(f"   projected onto the readout subspace   {probe_acc(H @ Q_read, Hte @ Q_read):.3f}   (sufficient)")
print(f"   projected onto the covariance subspace {probe_acc(H @ Q_cov, Hte @ Q_cov):.3f}")
print(f"   after erasing the covariance subspace {probe_acc(erase(H, Q_cov), erase(Hte, Q_cov)):.3f}   (necessary: back to chance)")
print(f"   after erasing the readout subspace    {probe_acc(erase(H, Q_read), erase(Hte, Q_read)):.3f}")
res = (erase(H, Q_cov) - erase(H, Q_cov).mean(0)).T @ Yc / n
print(f"   residual cross-covariance after covariance erasure: {np.linalg.norm(res) / np.linalg.norm(Sxy):.1e} of the original")

# ---------------------------------------------------------------- 2. causal effect on the network itself
print("\n2. fraction of the network's own predictions that change after erasure")
for name, Q in [("covariance subspace", Q_cov), ("readout subspace", Q_read), ("random subspace", Q_rand)]:
    flip = float((logits(erase(Hte, Q)).argmax(1) != pred_te).mean())
    var = float(np.trace(Q.T @ Sigma @ Q) / np.trace(Sigma))
    print(f"   {name:<20} flip rate {flip:.3f}   variance removed {var:.3f}")

# ---------------------------------------------------------------- 3. Stein identity
Z = H @ M.T
G = np.einsum('ck,nk,kd->cd', W2, 1.0 - np.tanh(Z) ** 2, M) / n          # mean Jacobian of the logits (c x d)
G = G - G.mean(0)
print("\n3. Stein identity: principal cosines between col(Sigma_hy) and")
print("   col(Sigma G^T)  (predicted to coincide):", np.round(principal_cosines(Sxy, Sigma @ G.T), 3))
print("   col(G^T)        (the raw gradient)     :", np.round(principal_cosines(Sxy, G.T), 3))

# ---------------------------------------------------------------- 4. Cert-SAE: sparse selection from a dictionary
D = rng.standard_normal((d, m)); D /= np.linalg.norm(D, axis=0)          # unit-norm atoms
T = Sxy / np.linalg.norm(Sxy)                                            # target, unit Frobenius norm


def cert_sae(T, D, k):
    """Greedy selection: at each step add the atom that captures the most residual target energy."""
    R, Qs, sel = T.copy(), np.zeros((D.shape[0], 0)), []
    for _ in range(k):
        Dr = D - Qs @ (Qs.T @ D); nr = (Dr ** 2).sum(0)
        score = ((R.T @ Dr) ** 2).sum(0) / np.maximum(nr, 1e-12); score[nr < 1e-8] = -1; score[sel] = -1
        i = int(score.argmax()); sel.append(i)
        qv = Dr[:, i] / np.sqrt(nr[i]); Qs = np.c_[Qs, qv]; R = R - np.outer(qv, qv @ R)
    return sel, 1.0 - float((R ** 2).sum())                              # atoms, certificate eta_k


Zs = np.maximum(Hc @ D, 0)                                               # a stand-in for SAE codes
md = np.abs(np.stack([Zs[pred == j].mean(0) for j in range(c)]) - Zs.mean(0)).max(0)
print("\n4. Cert-SAE selection from a %d-atom dictionary (flip rate after erasing the selected span)" % m)
for k in (5, 10, 20):
    sel, eta = cert_sae(T, D, k)
    top = list(np.argsort(-md)[:k]); Qt = orth(D[:, top])
    eta_md = float(((Qt.T @ T) ** 2).sum())
    f_cert = float((logits(erase(Hte, orth(D[:, sel]))).argmax(1) != pred_te).mean())
    f_md = float((logits(erase(Hte, Qt)).argmax(1) != pred_te).mean())
    print(f"   k={k:<3} Cert-SAE: eta_k={eta:.2f} flip={f_cert:.3f}   |   mean-difference ranking: eta_k={eta_md:.2f} flip={f_md:.3f}")
