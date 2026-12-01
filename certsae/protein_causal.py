"""Cert-SAE on ESM-2-650M + InterPLM SAEs: selection, probe-level sufficiency/necessity, and causal interventions (one layer, one fold)."""
import os, sys, json, time, argparse
import numpy as np, torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, EsmForMaskedLM
from sklearn.linear_model import RidgeClassifierCV
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.environ.get('CERTSAE_ROOT', './outputs'))
ap.add_argument('--site', default='masked', choices=['masked', 'all']); ap.add_argument('--layer', type=int, required=True); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--bs', type=int, default=32)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
a = ap.parse_args(); t0 = time.time(); dev = 'cuda'; L, F = a.layer, a.fold
OUTF = f'{a.root}/results/' + ('esm2_masked_site' if a.site == 'masked' else 'esm2_all_residues') + f'/L{L}_f{F}.json'; LK = OUTF + '.lock'; os.makedirs(os.path.dirname(OUTF), exist_ok=True)
if os.path.exists(OUTF): print('already done'); sys.exit(0)
if os.path.exists(LK) and time.time() - os.path.getmtime(LK) < 5400: print('locked by', open(LK).read()); sys.exit(0)
open(LK, 'w').write(os.environ.get('SLURM_JOB_ID', '?') + ' ' + os.environ.get('SLURM_JOB_PARTITION', '?'))
torch.manual_seed(F); np.random.seed(F)
D = torch.load(f'{a.root}/data/esm650/data.pt', weights_only=False)
H = D['H'][L].double(); Hb = D['Hbase'][L].double(); fold = D['fold'].numpy()
tr, te = np.where(fold != F)[0], np.where(fold == F)[0]
KS = [1, 2, 5, 10, 20, 50, 100]
# ---------------- SAE ----------------
sd = torch.load(hf_hub_download('Elana/InterPLM-esm2-650m', f'layer_{L}/ae_normalized.pt'), map_location='cpu', weights_only=False)
if not isinstance(sd, dict): sd = sd.state_dict()
We = next(v for k, v in sd.items() if k.endswith('encoder.weight')).double()  # m x d
be = next(v for k, v in sd.items() if k.endswith('encoder.bias')).double()
Wd = next(v for k, v in sd.items() if k.endswith('decoder.weight')).double()  # d x m
bd = sd['bias'].double() if 'bias' in sd else torch.zeros(Wd.shape[0], dtype=torch.float64)
d, m = Wd.shape
W = (Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-12)).to(dev)  # unit atoms
def encode(X): return torch.relu((X.to(dev) - bd.to(dev)) @ We.T.to(dev) + be.to(dev))
Ztr, Zb = encode(H[tr]), encode(Hb[tr])
# ---------------- helpers ----------------
def onehot(y, c): Y = torch.zeros(len(y), c, dtype=torch.float64); Y[torch.arange(len(y)), y] = 1; return Y
def orth(M):
    if M.shape[1] == 0: return M
    U, S, _ = torch.linalg.svd(M, full_matrices=False); return U[:, S > S[0] * 1e-6]
def basis(idx): return orth(W[:, idx])
def somp(T, k):
    T = T / T.norm(); R = T.clone(); Q = torch.zeros(d, 0, dtype=T.dtype, device=dev); S = []
    for _ in range(k):
        Rw = W - Q @ (Q.T @ W); nr = (Rw ** 2).sum(0)
        sc = ((R.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8] = -1
        if S: sc[S] = -1
        i = int(sc.argmax()); S.append(i); q = Rw[:, i] / nr[i].sqrt(); Q = torch.cat([Q, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return S
def ols_data(Xc, Yc, k):
    A = Xc @ W; A = A - A.mean(0); R = Yc.clone(); Qd = torch.zeros(A.shape[0], 0, dtype=A.dtype, device=dev); S = []
    for _ in range(k):
        Ar = A - Qd @ (Qd.T @ A); nr = (Ar ** 2).sum(0)
        sc = ((R.T @ Ar) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8 * nr.max()] = -1
        if S: sc[S] = -1
        i = int(sc.argmax()); S.append(i); q = Ar[:, i] / nr[i].sqrt(); Qd = torch.cat([Qd, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return S
def anova(Z, y, c):
    mu = Z.mean(0); ssb = 0; ssw = 0
    for j in range(c):
        Zj = Z[y == j]
        if len(Zj) == 0: continue
        ssb = ssb + len(Zj) * (Zj.mean(0) - mu) ** 2; ssw = ssw + ((Zj - Zj.mean(0)) ** 2).sum(0)
    return ssb / (ssw + 1e-9)
def probe_acc(Xtr, ytr, Xte, yte):
    if Xtr.shape[1] == 0: return float(np.mean(yte == np.bincount(ytr).argmax()))
    mu, sdv = Xtr.mean(0), Xtr.std(0) + 1e-6
    A_, B_ = np.nan_to_num((Xtr - mu) / sdv), np.nan_to_num((Xte - mu) / sdv)
    try: clf = RidgeClassifierCV(alphas=np.logspace(-2, 4, 7)).fit(A_, ytr)
    except np.linalg.LinAlgError:
        from sklearn.linear_model import RidgeClassifier; clf = RidgeClassifier(alpha=10.0, solver='lsqr').fit(A_, ytr)
    return float(clf.score(B_, yte))
def selections(y, c):
    """all subspaces chosen on training fold for target y"""
    Xtr = H[tr].to(dev); mu = Xtr.mean(0); Xc = Xtr - mu; Y = onehot(y[tr], c).to(dev); Yc = Y - Y.mean(0)
    Sig = Xc.T @ Xc / len(tr); Sxy = Xc.T @ Yc / len(tr)
    lam = 1e-2 * torch.trace(Sig) / d; beta = torch.linalg.solve(Sig + lam * torch.eye(d, dtype=Sig.dtype, device=dev), Sxy)
    both = torch.cat([Sxy / Sxy.norm(), beta / beta.norm()], 1)
    md = (Ztr.mean(0) - Zb.mean(0)).abs(); an = anova(Ztr, torch.as_tensor(y[tr], device=dev), c)
    kmax = max(KS); orders = dict(md_task=md.argsort(descending=True)[:kmax].tolist(), anova=an.argsort(descending=True)[:kmax].tolist(),
        ols=ols_data(Xtr, Yc, kmax), somp_cov=somp(Sxy, kmax), somp_beta=somp(beta, kmax), somp_both=somp(both, kmax),
        rand_atom=torch.randperm(m)[:kmax].tolist())
    sub = {f'{n}|{k}': basis(o[:k]) for n, o in orders.items() for k in KS}
    for k in [5, 50]: sub[f'gauss|{k}'] = orth(torch.randn(d, k, dtype=torch.float64, device=dev))
    sub['dense_cov|0'] = orth(Sxy); sub['dense_beta|0'] = orth(beta); sub['dense_both|0'] = orth(torch.cat([Sxy, beta], 1))
    return sub, orders, dict(mu=mu, Sig=Sig, Sxy=Sxy)
# ---------------- probe-level sufficiency / necessity for three targets ----------------
res = dict(layer=L, fold=F, n_test=len(te), probe={}, methods={})
targets = dict(pred=(D['pred'].numpy(), 6), gold=(D['gold'].numpy(), 6), ss=(D['ss'].numpy(), 3))
Hn = H.numpy(); SUBS = {}
for tname, (y, c) in targets.items():
    sub, orders, stats = selections(y, c); SUBS[tname] = (sub, orders, stats)
    full = probe_acc(Hn[tr], y[tr], Hn[te], y[te]); maj = float(np.mean(y[te] == np.bincount(y[tr]).argmax()))
    out = dict(full=full, maj=maj)
    for key, Q in sub.items():
        Qc = Q.cpu().numpy(); Xin_tr, Xin_te = Hn[tr] @ Qc, Hn[te] @ Qc
        Xo_tr, Xo_te = Hn[tr] - Xin_tr @ Qc.T, Hn[te] - Xin_te @ Qc.T
        ai, ao = probe_acc(Xin_tr, y[tr], Xin_te, y[te]), probe_acc(Xo_tr, y[tr], Xo_te, y[te])
        out[key] = dict(dim=Qc.shape[1], acc_in=ai, acc_out=ao, rho_in=(ai - maj) / (full - maj + 1e-9), rho_out=(ao - maj) / (full - maj + 1e-9))
    res['probe'][tname] = out
    print(tname, 'probe done', f'{time.time()-t0:.0f}s', flush=True)
# ---------------- causal interventions (target = model's own predicted residue group) ----------------
sub, orders, st = SUBS['pred']
erasers = {}
for key, Q in sub.items():
    Qf = Q.float(); erasers[key] = ('orth', Qf)
# LEACE (oblique) full-space and in sparse coordinates
def leace_mats(Sig, Sxy, eps=1e-6):
    e, U = torch.linalg.eigh(Sig); e = e.clamp_min(eps * e.max())
    Wh = U @ torch.diag(e ** -0.5) @ U.T; Wi = U @ torch.diag(e ** 0.5) @ U.T
    P = orth(Wh @ Sxy); return Wi @ P @ P.T @ Wh
A = leace_mats(st['Sig'], st['Sxy']); erasers['leace_cov|0'] = ('leace', (A.float(), st['mu'].float(), None))
for k in [5, 20, 50, 100]:
    Q = sub[f'somp_cov|{k}']; Au = leace_mats(Q.T @ st['Sig'] @ Q, Q.T @ st['Sxy'])
    erasers[f'leace_somp|{k}'] = ('leace', (Au.float(), (Q.T @ st['mu']).float(), Q.float()))
MU = st['mu'].float()
def apply(h, kind, P):
    if kind == 'orth': return h - ((h - MU) @ P) @ P.T
    A_, mu_, Q_ = P
    if Q_ is None: return h - (h - mu_) @ A_.T
    u = h @ Q_; return h - ((u - mu_) @ A_.T) @ Q_.T
tok = AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D')
model = EsmForMaskedLM.from_pretrained('facebook/esm2_t33_650M_UR50D').to(dev).eval()
AA = 'ACDEFGHIKLMNPQRSTVWY'; aa_ids = torch.tensor(tok.convert_tokens_to_ids(list(AA)), device=dev)
gidx = torch.tensor([next(i for i, g in enumerate(D['groups']) if ch in g) for ch in AA], device=dev)
layer_mod = model.esm.encoder.layer[L - 1]; HOOK = {'f': None}
def hook(mod, inp, out):
    if HOOK['f'] is None: return out
    h = out[0] if isinstance(out, tuple) else out; h2 = HOOK['f'](h)
    return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
layer_mod.register_forward_hook(hook)
seqs = [D['seqs'][i] for i in te]; pos = [D['pos'][i] for i in te]; Hte = D['H'][L][te].float().to(dev)
src = np.roll(np.arange(len(te)), 7)
def run(fn, swap=False):
    preds, kls = [], []
    for i in range(0, len(te), a.bs):
        enc = tok(seqs[i:i + a.bs], return_tensors='pt', padding=True).to(dev); ids = enc['input_ids'].clone(); B = ids.shape[0]
        ar = torch.arange(B, device=dev); mp = torch.tensor(pos[i:i + a.bs], device=dev) + 1; ids[ar, mp] = tok.mask_token_id
        HOOK['f'] = None if fn is None else (lambda h, i=i, ar=ar, mp=mp: fn(h, i, ar, mp))
        with torch.no_grad(): lg = model(input_ids=ids, attention_mask=enc['attention_mask']).logits[..., aa_ids].float().log_softmax(-1)
        HOOK['f'] = None
        pg = torch.zeros(B, 6, device=dev).index_add_(1, gidx, lg[ar, mp].exp()); preds.append(pg.argmax(1))
        kls.append(lg)
    return torch.cat(preds), kls
def kl_unmasked(base, new):
    tot, cnt = 0.0, 0
    for i, (b, n) in enumerate(zip(base, new)):
        B, T, _ = b.shape; msk = torch.zeros(B, T, dtype=torch.bool, device=dev)
        for j in range(B):
            l = len(seqs[i * a.bs + j]); msk[j, 1:l + 1] = True; msk[j, pos[i * a.bs + j] + 1] = False
        kl = (b.exp() * (b - n)).sum(-1); tot += float(kl[msk].sum()); cnt += int(msk.sum())
    return tot / cnt
clean_pred, clean_lg = run(None)
gold_te = D['gold'][te].to(dev); res['clean_acc'] = float((clean_pred == gold_te).float().mean())
res['clean_agree_stored'] = float((clean_pred.cpu() == D['pred'][te]).float().mean())
MUb = Hb[tr].mean(0).float().to(dev)
if a.site == 'all': erasers = {k: v for k, v in erasers.items() if v[0] == 'orth'}
for key, (kind, P) in erasers.items():
    def site(h, i, ar, mp, kind=kind, P=P):
        h = h.clone(); hm = h[ar, mp].clone()
        if a.site == 'all' and kind == 'orth': h = h - ((h - MUb) @ P) @ P.T
        h[ar, mp] = apply(hm, kind, P); return h
    pr, lg = run(site)
    r = dict(dim=int(P.shape[1]) if kind == 'orth' else int(P[0].shape[0] if P[2] is not None else P[0].shape[0]),
             flip=float((pr != clean_pred).float().mean()), acc=float((pr == gold_te).float().mean()), kl_unmasked=kl_unmasked(clean_lg, lg))
    if kind == 'orth':
        Q = P
        def swapf(h, i, ar, mp, Q=Q):
            h = h.clone(); hs = Hte[src[i:i + len(ar)]]; cur = h[ar, mp]
            h[ar, mp] = cur + ((hs - cur) @ Q) @ Q.T; return h
        ps, _ = run(swapf); cs = clean_pred[src]; diff = cs != clean_pred
        r['swap_follow'] = float((ps[diff] == cs[diff]).float().mean()) if diff.any() else float('nan')
    res['methods'][key] = r
print('causal done', f'{time.time()-t0:.0f}s', flush=True)
# ---------------- biological readout of selected atoms (which InterPLM features carry the causal subspace) ----------------
Zte = encode(H[te]); ss_te = D['ss'][te].to(dev)
def profile(idx):
    outl = []
    for i in idx[:10]:
        z = Zte[:, i]; outl.append(dict(feature=int(i), act_rate=float((z > 0).float().mean()),
            by_group=[float(z[gold_te == g].mean()) if (gold_te == g).any() else 0.0 for g in range(6)],
            by_ss=[float(z[ss_te == s].mean()) if (ss_te == s).any() else 0.0 for s in range(3)],
            by_pred=[float(z[clean_pred == g].mean()) if (clean_pred == g).any() else 0.0 for g in range(6)]))
    return outl
res['bio'] = {n: profile(orders[n]) for n in ['somp_cov', 'md_task', 'anova']}
res['bio']['ss_somp_cov'] = profile(SUBS['ss'][1]['somp_cov'])
res['secs'] = time.time() - t0
json.dump(res, open(OUTF + '.tmp', 'w')); os.replace(OUTF + '.tmp', OUTF)
if os.path.exists(LK): os.remove(LK)
print('saved', f'{time.time()-t0:.0f}s')
