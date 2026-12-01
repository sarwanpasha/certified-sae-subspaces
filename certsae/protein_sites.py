"""Functional-site study on ESM-2 + InterPLM (one layer, one fold): sufficiency/necessity for site membership,
causal effect of erasing the site subspace on masked-residue predictions at site vs non-site positions, and
biological profiles of the selected atoms (site AUROC, residue composition, ligand enrichment)."""
import os, sys, json, time, argparse, collections
import numpy as np, torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, EsmForMaskedLM
from sklearn.linear_model import RidgeClassifierCV, RidgeClassifier
from sklearn.metrics import roc_auc_score
torch.backends.cuda.matmul.allow_tf32 = True
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.environ.get('CERTSAE_ROOT', './outputs'))
ap.add_argument('--layer', type=int, required=True); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--bs', type=int, default=32)
a = ap.parse_args(); t0 = time.time(); dev = 'cuda'; L, F = a.layer, a.fold
OUTF = f'{a.root}/results/esm2_sites/L{L}_f{F}.json'; os.makedirs(os.path.dirname(OUTF), exist_ok=True)
if os.path.exists(OUTF): sys.exit(0)
torch.manual_seed(F); np.random.seed(F)
D = torch.load(f'{a.root}/data/esm2_sites/data.pt', weights_only=False)
H = D['H'][L].double(); Hb = D['Hbase'][L].double(); fold = D['fold'].numpy(); tr, te = np.where(fold != F)[0], np.where(fold == F)[0]
sd = torch.load(hf_hub_download('Elana/InterPLM-esm2-650m', f'layer_{L}/ae_normalized.pt'), map_location='cpu', weights_only=False)
if not isinstance(sd, dict): sd = sd.state_dict()
We = next(v for k, v in sd.items() if k.endswith('encoder.weight')).double(); be = next(v for k, v in sd.items() if k.endswith('encoder.bias')).double()
Wd = next(v for k, v in sd.items() if k.endswith('decoder.weight')).double(); bd = sd['bias'].double() if 'bias' in sd else torch.zeros(Wd.shape[0], dtype=torch.float64)
d, m = Wd.shape; W = (Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-12)).to(dev)
def encode(X): return torch.relu((X.to(dev) - bd.to(dev)) @ We.T.to(dev) + be.to(dev))
def orth(M):
    U, S, _ = torch.linalg.svd(M, full_matrices=False); return U[:, S > S[0] * 1e-6]
def somp(T, k):
    T = T / T.norm(); R = T.clone(); Q = torch.zeros(d, 0, dtype=T.dtype, device=dev); Sel = []
    for _ in range(k):
        Rw = W - Q @ (Q.T @ W); nr = (Rw ** 2).sum(0); sc = ((R.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Rw[:, i] / nr[i].sqrt(); Q = torch.cat([Q, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return Sel
def ols_data(Xc, Yc, k):
    A = Xc @ W; A = A - A.mean(0); R = Yc.clone(); Qd = torch.zeros(A.shape[0], 0, dtype=A.dtype, device=dev); Sel = []
    for _ in range(k):
        Ar = A - Qd @ (Qd.T @ A); nr = (Ar ** 2).sum(0); sc = ((R.T @ Ar) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8 * nr.max()] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Ar[:, i] / nr[i].sqrt(); Qd = torch.cat([Qd, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return Sel
def probe_acc(Xtr, ytr, Xte, yte):
    if Xtr.shape[1] == 0: return float(np.mean(yte == np.bincount(ytr).argmax()))
    mu, s_ = Xtr.mean(0), Xtr.std(0) + 1e-6; A_, B_ = np.nan_to_num((Xtr - mu) / s_), np.nan_to_num((Xte - mu) / s_)
    try: clf = RidgeClassifierCV(alphas=np.logspace(-2, 4, 7)).fit(A_, ytr)
    except np.linalg.LinAlgError: clf = RidgeClassifier(alpha=10.0, solver='lsqr').fit(A_, ytr)
    return float(clf.score(B_, yte))
Ztr, Zb = encode(H[tr]), encode(Hb[tr]); Hn = H.numpy(); KS = [1, 2, 5, 10, 20, 50]
res = dict(layer=L, fold=F, n_test=len(te), probe={}, methods={}, bio={})
SUB = {}
for tname, c in [('site', 2), ('ss', 3), ('pred', 6)]:
    y = D[tname].numpy(); Xtr = H[tr].to(dev); mu = Xtr.mean(0); Xc = Xtr - mu; Y = torch.nn.functional.one_hot(torch.as_tensor(y[tr]), c).double().to(dev); Yc = Y - Y.mean(0)
    Sig = Xc.T @ Xc / len(tr); Sxy = Xc.T @ Yc / len(tr); beta = torch.linalg.solve(Sig + 1e-2 * torch.trace(Sig) / d * torch.eye(d, dtype=Sig.dtype, device=dev), Sxy)
    md = (Ztr.mean(0) - Zb.mean(0)).abs(); zc = Ztr - Ztr.mean(0)
    an = ((torch.stack([Ztr[torch.as_tensor(y[tr], device=dev) == j].mean(0) for j in range(c)]) - Ztr.mean(0)) ** 2).sum(0) / (zc.var(0) + 1e-9)
    orders = dict(md_task=md.argsort(descending=True)[:50].tolist(), anova=an.argsort(descending=True)[:50].tolist(), ols=ols_data(Xtr, Yc, 50),
                  cert=somp(Sxy, 50), rand_atom=torch.randperm(m)[:50].tolist())
    sub = {f'{n}|{k}': orth(W[:, o[:k]]) for n, o in orders.items() for k in KS}
    sub['dense_cov|0'] = orth(Sxy); sub['dense_beta|0'] = orth(beta); SUB[tname] = (sub, orders, mu, Sig, Sxy)
    full = probe_acc(Hn[tr], y[tr], Hn[te], y[te]); maj = float(np.mean(y[te] == np.bincount(y[tr]).argmax())); pr = dict(full=full, maj=maj)
    for key, Q in sub.items():
        Qc = Q.cpu().numpy(); Xi, Xit = Hn[tr] @ Qc, Hn[te] @ Qc
        pr[key] = dict(acc_in=probe_acc(Xi, y[tr], Xit, y[te]), acc_out=probe_acc(Hn[tr] - Xi @ Qc.T, y[tr], Hn[te] - Xit @ Qc.T, y[te]))
    res['probe'][tname] = pr; print(tname, 'probe', f'{time.time()-t0:.0f}s', flush=True)
# ---------- causal: erase the SITE subspace at all residues (mean-preserving), read the masked-residue prediction ----------
sub, orders, mu, Sig, Sxy = SUB['site']; MU = mu.float(); MUb = Hb[tr].mean(0).float().to(dev)
ER = {k: sub[k].float() for k in ['dense_cov|0', 'dense_beta|0', 'cert|5', 'cert|20', 'md_task|20', 'md_task|50', 'ols|20', 'rand_atom|50']}
ER['gauss|20'] = orth(torch.randn(d, 20, dtype=torch.float64, device=dev)).float()
ER['pred_cov|0'] = SUB['pred'][0]['dense_cov|0'].float()
tok = AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D'); model = EsmForMaskedLM.from_pretrained('facebook/esm2_t33_650M_UR50D').to(dev).eval()
AA = 'ACDEFGHIKLMNPQRSTVWY'; aa_ids = torch.tensor(tok.convert_tokens_to_ids(list(AA)), device=dev)
layer_mod = model.esm.encoder.layer[L - 1]; HOOK = {'f': None}
def hook(mod, inp, out):
    if HOOK['f'] is None: return out
    h = out[0] if isinstance(out, tuple) else out; h2 = HOOK['f'](h)
    return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
layer_mod.register_forward_hook(hook)
seqs = [D['seqs'][i] for i in te]; pos = [D['pos'][i] for i in te]; site_te = D['site'][te].numpy(); gold_te = D['gold'][te]
def run(P=None):
    preds, lps = [], []
    for i in range(0, len(te), a.bs):
        enc = tok(seqs[i:i + a.bs], return_tensors='pt', padding=True).to(dev); ids = enc['input_ids'].clone(); B = ids.shape[0]
        ar = torch.arange(B, device=dev); mp = torch.tensor(pos[i:i + a.bs], device=dev) + 1; ids[ar, mp] = tok.mask_token_id
        if P is not None:
            def f(h, ar=ar, mp=mp, P=P):
                hm = h[ar, mp].clone(); h = h - ((h - MUb) @ P) @ P.T; h[ar, mp] = hm - ((hm - MU) @ P) @ P.T; return h
            HOOK['f'] = f
        with torch.no_grad(): lg = model(input_ids=ids, attention_mask=enc['attention_mask']).logits[..., aa_ids].float().log_softmax(-1)
        HOOK['f'] = None; preds.append(lg[ar, mp].argmax(-1).cpu()); lps.append(lg[ar, mp].cpu())
    return torch.cat(preds), torch.cat(lps)
cp, clp = run()
res['clean'] = dict(aa_acc_site=float((np.array([AA[j] for j in cp]) == np.array([D['aa'][i] for i in te]))[site_te == 1].mean()),
                    aa_acc_nonsite=float((np.array([AA[j] for j in cp]) == np.array([D['aa'][i] for i in te]))[site_te == 0].mean()))
for key, P in ER.items():
    p2, lp2 = run(P); fl = (p2 != cp).numpy(); kl = (clp.exp() * (clp - lp2)).sum(-1).numpy()
    res['methods'][key] = dict(dim=int(P.shape[1]), flip_site=float(fl[site_te == 1].mean()), flip_nonsite=float(fl[site_te == 0].mean()),
                               kl_site=float(kl[site_te == 1].mean()), kl_nonsite=float(kl[site_te == 0].mean()))
    print(key, res['methods'][key], flush=True)
# ---------- biological profiles of the selected atoms (site target) ----------
Zte = encode(H[te]).cpu().numpy(); aa_te = np.array([D['aa'][i] for i in te]); lig_te = np.array([D['ligand'][i] for i in te]); kind_te = np.array([D['kind'][i] for i in te])
def profile(idx):
    outl = []
    for i in idx[:10]:
        z = Zte[:, i]; act = z > 0
        try: auc = float(roc_auc_score(site_te, z))
        except ValueError: auc = 0.5
        top_aa = collections.Counter(aa_te[act]).most_common(3); top_lig = collections.Counter(lig_te[act & (site_te == 1)]).most_common(3)
        outl.append(dict(feature=int(i), auroc_site=auc, act_rate_site=float(act[site_te == 1].mean()), act_rate_nonsite=float(act[site_te == 0].mean()),
                         top_aa=[(k, int(v)) for k, v in top_aa], top_ligand=[(k, int(v)) for k, v in top_lig],
                         frac_active_site=float(act[kind_te == 'active'].mean()) if (kind_te == 'active').any() else 0.0))
    return outl
for n in ['cert', 'md_task', 'anova', 'ols']: res['bio'][n] = profile(orders[n])
res['ligand_counts_test'] = collections.Counter(lig_te[site_te == 1]).most_common(12)
res['secs'] = time.time() - t0
json.dump(res, open(OUTF + '.tmp', 'w')); os.replace(OUTF + '.tmp', OUTF); print('saved', f'{time.time()-t0:.0f}s')
