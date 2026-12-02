"""Protein revision analyses for the functional-site study (one layer):
(1) homology-clustered folds (MMseqs2, 30% identity, 80% coverage) for site decoding and necessity;
(2) the same probes on unmasked representations;
(3) residue-type-controlled enrichment of the selected atoms with permutation nulls of firing-rate-matched random atoms."""
import os, sys, json, time, argparse, subprocess, collections
import numpy as np, torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, EsmForMaskedLM
from sklearn.linear_model import RidgeClassifierCV, RidgeClassifier
from scipy.stats import fisher_exact
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.environ.get('CERTSAE_ROOT', './outputs'))
ap.add_argument('--layer', type=int, required=True); ap.add_argument('--mmseqs', default='mmseqs'); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--cluster_only', action='store_true')
a = ap.parse_args(); t0 = time.time(); dev = 'cuda'; L = a.layer
OUTF = f'{a.root}/results/esm2_rev2/L{L}.json'; os.makedirs(os.path.dirname(OUTF), exist_ok=True)
if os.path.exists(OUTF): sys.exit(0)
torch.manual_seed(0); np.random.seed(0)
DD = f'{a.root}/data/esm2_sites'; D = torch.load(f'{DD}/data.pt', weights_only=False)
seqs, accs = D['seqs'], D['acc']; n = len(seqs)
# ---------- homology clusters ----------
cl_file = f'{DD}/clusters30.json'
if not os.path.exists(cl_file):
    uniq = {}
    for s, acc in zip(seqs, accs): uniq[acc] = s
    wd = f'{DD}/mmseqs_{L}'; os.makedirs(wd, exist_ok=True)
    with open(f'{wd}/in.fasta', 'w') as fh:
        for acc, s in uniq.items(): fh.write(f'>{acc}\n{s}\n')
    subprocess.run([a.mmseqs, 'easy-cluster', f'{wd}/in.fasta', f'{wd}/res', f'{wd}/tmp', '--min-seq-id', '0.3', '-c', '0.8', '--cov-mode', '0', '--threads', '16', '-v', '1'], check=True)
    rep = {}
    for line in open(f'{wd}/res_cluster.tsv'): r_, m_ = line.split(); rep[m_] = r_
    json.dump(rep, open(cl_file + f'.{L}.tmp', 'w')); os.replace(cl_file + f'.{L}.tmp', cl_file)
if a.cluster_only: sys.exit(0)
rep = json.load(open(cl_file)); cid = {c: i for i, c in enumerate(sorted(set(rep.values())))}
clu = np.array([cid[rep[acc]] for acc in accs]); ncl = len(cid)
sizes = np.bincount(clu); order = np.random.RandomState(0).permutation(ncl); order = order[np.argsort(-sizes[order], kind='stable')]
load = np.zeros(5); fc = np.zeros(ncl, dtype=int)
for c in order: f = int(np.argmin(load)); fc[c] = f; load[f] += sizes[c]
hfold = fc[clu]; ofold = D['fold'].numpy()
res = dict(layer=L, n=n, n_clusters=int(ncl), n_proteins=len(set(accs)), largest_cluster=int(sizes.max()), fold_sizes=np.bincount(hfold).tolist())
# fraction of test proteins with a homolog in training under the original random protein folds
res['orig_folds_cross_cluster_frac'] = float(np.mean([len(set(clu[(ofold == f)]) & set(clu[(ofold != f)])) / max(1, len(set(clu[ofold == f]))) for f in range(5)]))
print(res, flush=True)
# ---------- SAE ----------
sd = torch.load(hf_hub_download('Elana/InterPLM-esm2-650m', f'layer_{L}/ae_normalized.pt'), map_location='cpu', weights_only=False)
if not isinstance(sd, dict): sd = sd.state_dict()
We = next(v for k, v in sd.items() if k.endswith('encoder.weight')).double().to(dev); be = next(v for k, v in sd.items() if k.endswith('encoder.bias')).double().to(dev)
Wd = next(v for k, v in sd.items() if k.endswith('decoder.weight')).double(); bd = (sd['bias'].double() if 'bias' in sd else torch.zeros(Wd.shape[0], dtype=torch.float64)).to(dev)
d, m = Wd.shape; W = (Wd / Wd.norm(dim=0, keepdim=True).clamp_min(1e-12)).to(dev)
def encode(X): return torch.relu((X.to(dev) - bd) @ We.T + be)
def orth(M):
    U, S, _ = torch.linalg.svd(M, full_matrices=False); return U[:, S > S[0] * 1e-6]
def somp(T, k):
    T = T / T.norm(); R = T.clone(); Q = torch.zeros(d, 0, dtype=T.dtype, device=dev); Sel = []
    for _ in range(k):
        Rw = W - Q @ (Q.T @ W); nr = (Rw ** 2).sum(0); sc = ((R.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Rw[:, i] / nr[i].sqrt(); Q = torch.cat([Q, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return Sel
def probe_acc(Xtr, ytr, Xte, yte):
    mu, s_ = Xtr.mean(0), Xtr.std(0) + 1e-6; A_, B_ = np.nan_to_num((Xtr - mu) / s_), np.nan_to_num((Xte - mu) / s_)
    try: clf = RidgeClassifierCV(alphas=np.logspace(-2, 4, 7)).fit(A_, ytr)
    except np.linalg.LinAlgError: clf = RidgeClassifier(alpha=10.0, solver='lsqr').fit(A_, ytr)
    return float(clf.score(B_, yte))
# ---------- unmasked representations at the same residues ----------
tok = AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D'); model = EsmForMaskedLM.from_pretrained('facebook/esm2_t33_650M_UR50D').to(dev).eval()
Hu = []
with torch.no_grad():
    for i in range(0, n, a.bs):
        enc = tok(seqs[i:i + a.bs], return_tensors='pt', padding=True).to(dev); B = enc['input_ids'].shape[0]
        out = model(**enc, output_hidden_states=True); mp = torch.tensor(D['pos'][i:i + a.bs], device=dev) + 1
        Hu.append(out.hidden_states[L][torch.arange(B, device=dev), mp].double().cpu())
REP = dict(masked=D['H'][L].double(), unmasked=torch.cat(Hu)); y = D['site'].numpy(); aa = np.array(D['aa']); kind = np.array(D['kind'])
del model; torch.cuda.empty_cache()
res['probe'] = {}; POOL = collections.defaultdict(list)
for rname, Hx in REP.items():
    for fname, fold in [('homology', hfold), ('random', ofold)]:
        if rname == 'unmasked' and fname == 'random': continue
        acc = collections.defaultdict(list)
        for F in range(5):
            tr, te = np.where(fold != F)[0], np.where(fold == F)[0]
            Xtr = Hx[tr].to(dev); mu = Xtr.mean(0); Xc = Xtr - mu; Yc = torch.nn.functional.one_hot(torch.as_tensor(y[tr]), 2).double().to(dev); Yc = Yc - Yc.mean(0)
            Sig = Xc.T @ Xc / len(tr); Sxy = Xc.T @ Yc / len(tr); beta = torch.linalg.solve(Sig + 1e-2 * torch.trace(Sig) / d * torch.eye(d, dtype=Sig.dtype, device=dev), Sxy)
            Ztr = encode(Hx[tr]); Zb = encode(D['Hbase'][L].double()[tr]); md = (Ztr.mean(0) - Zb.mean(0)).abs()
            oc = somp(Sxy, 20); sel = dict(cert5=oc[:5], cert20=oc, md5=md.argsort(descending=True)[:5].tolist(), rand5=torch.randperm(m)[:5].tolist())
            Hn = Hx.numpy(); acc['full'].append(probe_acc(Hn[tr], y[tr], Hn[te], y[te]))
            for k_, S_ in sel.items():
                Q = orth(W[:, S_]).cpu().numpy(); acc[k_].append(probe_acc(Hn[tr] @ Q, y[tr], Hn[te] @ Q, y[te]))
            for k_, M_ in [('erase_cov', Sxy), ('erase_readout', beta)]:
                Q = orth(M_).cpu().numpy(); acc[k_].append(probe_acc(Hn[tr] - (Hn[tr] @ Q) @ Q.T, y[tr], Hn[te] - (Hn[te] @ Q) @ Q.T, y[te]))
            if rname == 'masked' and fname == 'homology':   # pooled test-fold activations of the selected atoms for enrichment
                Zte = encode(Hx[te]).cpu().numpy(); POOL['idx'].append(te); POOL['top'].append(Zte[:, oc[:10]] > 0)
                fr = (encode(Hx[tr]) > 0).double().mean(0).cpu().numpy(); POOL['rate'].append(fr); POOL['sel'].append(oc[:10])
                POOL['Zall'].append((Zte > 0)); 
        res['probe'][f'{rname}|{fname}'] = {k_: [float(np.mean(v)), float(np.std(v))] for k_, v in acc.items()}
        print(rname, fname, res['probe'][f'{rname}|{fname}'], f'{time.time()-t0:.0f}s', flush=True)
# ---------- residue-controlled enrichment ----------
def mh_logor(fire, site, strata):
    num = den = 0.0
    for s_ in np.unique(strata):
        k = strata == s_; a_ = np.sum(fire[k] & (site[k] == 1)); b_ = np.sum(~fire[k] & (site[k] == 1)); c_ = np.sum(fire[k] & (site[k] == 0)); d_ = np.sum(~fire[k] & (site[k] == 0)); t = a_ + b_ + c_ + d_
        if t == 0: continue
        num += (a_ + 0.5) * (d_ + 0.5) / t; den += (b_ + 0.5) * (c_ + 0.5) / t
    return float(np.log(num / den))
idx = np.concatenate(POOL['idx']); site = y[idx]; aat = aa[idx]; kt = kind[idx]
fire_set = np.concatenate([t.any(1) for t in POOL['top']])
obs = mh_logor(fire_set, site, aat)
# null: per fold, 10 random atoms matched to the selected atoms by training firing-rate decile
rng = np.random.RandomState(0); null = []
for _ in range(1000):
    fs = []
    for f_ in range(5):
        rate = POOL['rate'][f_]; bins = np.quantile(rate, np.linspace(0, 1, 11)); bi = np.clip(np.digitize(rate, bins[1:-1]), 0, 9)
        pick = [rng.choice(np.where(bi == bi[j])[0]) for j in POOL['sel'][f_]]; fs.append(POOL['Zall'][f_][:, pick].any(1))
    null.append(mh_logor(np.concatenate(fs), site, aat))
null = np.array(null)
res['enrich'] = dict(mh_log_or_set=obs, mh_or_set=float(np.exp(obs)), null_mean_or=float(np.exp(null.mean())), null_q95_or=float(np.exp(np.quantile(null, 0.95))),
                     p_perm=float((1 + np.sum(null >= obs)) / (1 + len(null))))
def wilson(k, nn):
    if nn == 0: return [0.0, 0.0, 0.0]
    p = k / nn; z = 1.96; c = (p + z * z / (2 * nn)) / (1 + z * z / nn); h = z * np.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn)) / (1 + z * z / nn); return [float(p), float(c - h), float(c + h)]
res['enrich']['rate_catalytic'] = wilson(int(fire_set[kt == 'active'].sum()), int((kt == 'active').sum()))
res['enrich']['rate_site'] = wilson(int(fire_set[site == 1].sum()), int((site == 1).sum()))
res['enrich']['rate_nonsite'] = wilson(int(fire_set[site == 0].sum()), int((site == 0).sum()))
per_aa = {}
for r_ in 'HCDEKRSTYNQG':
    k = aat == r_; s1, s0 = k & (site == 1), k & (site == 0)
    if s1.sum() < 5 or s0.sum() < 5: continue
    tab = [[int(fire_set[s1].sum()), int((~fire_set[s1]).sum())], [int(fire_set[s0].sum()), int((~fire_set[s0]).sum())]]
    orr, p = fisher_exact(tab); per_aa[r_] = dict(site=wilson(tab[0][0], int(s1.sum())), nonsite=wilson(tab[1][0], int(s0.sum())), odds_ratio=float(orr), p=float(p))
res['enrich']['per_residue'] = per_aa
print(res['enrich'], flush=True)
# per-atom specificity of the selected atoms, and the set-level test restricted to atoms that fire at fewer than half of the residues
per = []; spec = []
for f_ in range(5):
    ti = POOL['idx'][f_]; st, af = y[ti], aa[ti]; keep = [j for j, i_ in enumerate(POOL['sel'][f_]) if POOL['rate'][f_][i_] < 0.5]
    spec.append(POOL['top'][f_][:, keep].any(1) if keep else np.zeros(len(ti), dtype=bool))
    for j, i_ in enumerate(POOL['sel'][f_]):
        fire = POOL['top'][f_][:, j]
        per.append(dict(fold=f_, atom=int(i_), rank=j, or_mh=float(np.exp(mh_logor(fire, st, af))), rate_site=float(fire[st == 1].mean()), rate_nonsite=float(fire[st == 0].mean()), train_rate=float(POOL['rate'][f_][i_])))
spec = np.concatenate(spec); res['per_atom'] = per
res['enrich_specific'] = dict(mh_or=float(np.exp(mh_logor(spec, site, aat))), rate_site=wilson(int(spec[site == 1].sum()), int((site == 1).sum())), rate_nonsite=wilson(int(spec[site == 0].sum()), int((site == 0).sum())),
                              rate_catalytic=wilson(int(spec[kt == 'active'].sum()), int((kt == 'active').sum())), n_specific=int(sum(p['train_rate'] < 0.5 for p in per)))
print(res['enrich_specific'], flush=True)
res['secs'] = time.time() - t0; json.dump(res, open(OUTF + '.tmp', 'w')); os.replace(OUTF + '.tmp', OUTF); print('saved')
