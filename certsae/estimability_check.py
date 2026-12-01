"""Numerical check of the estimability theorem.
(a) covariance-direction error ~ sqrt(r(Sigma)/n) via Wedin, finite for n < d;
(b) readout error lower bound sigma^2 tr(Sigma^{-1})/n (Bayes/Jensen), OLS attains sigma^2 tr(Sigma^{-1})/(n-d-1)."""
import numpy as np, json
rng = np.random.default_rng(0)
def sin_theta(U, V):
    Qu, _ = np.linalg.qr(U); Qv, _ = np.linalg.qr(V)
    return np.linalg.norm(Qu - Qv @ (Qv.T @ Qu), 2)
d, c = 256, 3
ev = 1.0 / np.arange(1, d + 1) ** 1.2          # power-law spectrum, lambda_min ~ 1e-3
U0, _ = np.linalg.qr(rng.standard_normal((d, d))); Sig = (U0 * ev) @ U0.T; Sh = (U0 * np.sqrt(ev)) @ U0.T
B = U0[:, :40] @ rng.standard_normal((40, c - 1)) / 3     # readout weights b (d x (c-1)), y = B^T h + noise
noise = 0.5; Sxy = Sig @ B
r_eff = ev.sum() / ev.max(); sr = np.linalg.svd(Sxy, compute_uv=False)[-1]
rows = []
for n in [64, 128, 256, 512, 1024, 4096, 16384]:
    ec, eb, eE = [], [], []
    for t in range(20):
        Hm = rng.standard_normal((n, d)) @ Sh; Y = Hm @ B + noise * rng.standard_normal((n, c - 1))
        Hc = Hm - Hm.mean(0); Yc = Y - Y.mean(0)
        S_hat = Hc.T @ Hc / n; Sxy_hat = Hc.T @ Yc / n
        E = np.linalg.norm(Sxy_hat - Sxy, 2); eE.append(E)
        ec.append(sin_theta(np.linalg.svd(Sxy_hat, full_matrices=False)[0][:, :c - 1], Sxy))
        best = 9
        for lam in np.logspace(-6, 0, 13):
            bh = np.linalg.solve(S_hat + lam * np.eye(d), Sxy_hat); best = min(best, sin_theta(bh, B))
        eb.append(best)
    rows.append(dict(n=n, cov_sin=float(np.mean(ec)), cov_sin_sd=float(np.std(ec)), beta_sin_bestridge=float(np.mean(eb)), beta_sin_sd=float(np.std(eb)),
                     opnorm_err=float(np.mean(eE)), wedin_bound=float(min(1.0, 2 * np.mean(eE) / sr)) if np.mean(eE) < sr / 2 else 1.0))
    print(rows[-1], flush=True)
# (b) Bayes lower bound vs OLS risk, scalar output
b = B[:, 0]; lb, ols = [], []
for n in [512, 1024, 4096]:
    risk = []
    for t in range(200):
        X = rng.standard_normal((n, d)) @ Sh; y = X @ b + noise * rng.standard_normal(n)
        bh = np.linalg.lstsq(X, y, rcond=None)[0]; risk.append(np.sum((bh - b) ** 2))
    lb.append(dict(n=n, ols_risk=float(np.mean(risk)), exact=float(noise ** 2 * np.trace(np.linalg.inv(Sig)) / (n - d - 1)), lower=float(noise ** 2 * np.trace(np.linalg.inv(Sig)) / n)))
    print(lb[-1], flush=True)
json.dump(dict(d=d, r_eff=float(r_eff), lam_min=float(ev.min()), sigma_r=float(sr), curve=rows, readout_risk=lb), open('estimability.json', 'w'), indent=1)
