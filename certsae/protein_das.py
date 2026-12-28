"""Closed-form covariance subspace, trained DAS and warm-started DAS on ESM-2-650M masked-residue prediction (one layer, one fold)."""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn.functional as Fn
from transformers import AutoTokenizer, EsmForMaskedLM
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.environ.get('CERTSAE_ROOT', './outputs'))
ap.add_argument('--layer', type=int, required=True); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--bs', type=int, default=32)
torch.backends.cuda.matmul.allow_tf32 = True
a = ap.parse_args(); t0 = time.time(); dev = 'cuda'; L, F = a.layer, a.fold
OUTF = f'{a.root}/results/prot_das/L{L}_f{F}.json'; os.makedirs(os.path.dirname(OUTF), exist_ok=True)
if os.path.exists(OUTF): print('already done'); sys.exit(0)
torch.manual_seed(F); np.random.seed(F)
D = torch.load(f'{a.root}/data/esm650/data.pt', weights_only=False)
fold = D['fold'].numpy(); tr, te = np.where(fold != F)[0], np.where(fold == F)[0]
C = 6; pred_all = D['pred'].long().to(dev); gold_all = D['gold'].long().to(dev)
Hd = D['H'][L].double().to(dev); Hf = Hd.float(); d = Hd.shape[1]
def orth(M):
    U, S, _ = torch.linalg.svd(M, full_matrices=False); return U[:, S > S[0] * 1e-6]
Xtr = Hd[tr]; mu = Xtr.mean(0); Xc = Xtr - mu; Y = Fn.one_hot(pred_all[tr], C).double(); Yc = Y - Y.mean(0)
Sig = Xc.T @ Xc / len(tr); Sxy = Xc.T @ Yc / len(tr); S5 = orth(Sxy).float(); K = S5.shape[1]; MU = mu.float()
beta = torch.linalg.solve(Sig + 1e-2 * torch.trace(Sig) / d * torch.eye(d, dtype=Sig.dtype, device=dev), Sxy); Sb = orth(beta).float()
evmax = float(torch.linalg.eigvalsh(Sig).max())
tok = AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D')
model = EsmForMaskedLM.from_pretrained('facebook/esm2_t33_650M_UR50D').to(dev).eval()
for p in model.parameters(): p.requires_grad_(False)
AA = 'ACDEFGHIKLMNPQRSTVWY'; aa_ids = torch.tensor(tok.convert_tokens_to_ids(list(AA)), device=dev)
gidx = torch.tensor([next(i for i, g in enumerate(D['groups']) if ch in g) for ch in AA], device=dev)
layer_mod = model.esm.encoder.layer[L - 1]; HOOK = {'f': None}
def hook(mod, inp, out):
    if HOOK['f'] is None: return out
    h = out[0] if isinstance(out, tuple) else out; h2 = HOOK['f'](h)
    return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
layer_mod.register_forward_hook(hook)
seqs = D['seqs']; pos = D['pos']
def fwd(idx, fn=None, grad=False):
    sq = [seqs[i] for i in idx]; enc = tok(sq, return_tensors='pt', padding=True).to(dev); ids = enc['input_ids'].clone(); B = ids.shape[0]
    ar = torch.arange(B, device=dev); mp = torch.tensor([int(pos[i]) for i in idx], device=dev) + 1; ids[ar, mp] = tok.mask_token_id
    HOOK['f'] = None if fn is None else (lambda h: fn(h, ar, mp))
    try:
        with torch.set_grad_enabled(grad): lg = model(input_ids=ids, attention_mask=enc['attention_mask']).logits[..., aa_ids].float().log_softmax(-1)
    finally: HOOK['f'] = None
    pg = torch.zeros(B, C, device=dev).index_add(1, gidx, lg[ar, mp].exp())
    msk = torch.zeros(lg.shape[:2], dtype=torch.bool, device=dev)
    for j, s in enumerate(sq): msk[j, 1:len(s) + 1] = True
    msk[ar, mp] = False
    return pg, lg, msk
def erase(Q): return lambda h, ar, mp: _er(h, ar, mp, Q)
def _er(h, ar, mp, Q):
    h = h.clone(); x = h[ar, mp].float(); h[ar, mp] = (x - ((x - MU) @ Q) @ Q.T).to(h.dtype); return h
def swapper(Q, hs):
    def f(h, ar, mp):
        h = h.clone(); cur = h[ar, mp].float(); h[ar, mp] = (cur + ((hs - cur) @ Q) @ Q.T).to(h.dtype); return h
    return f
def train_das(init, steps, k=None, orig=False, seed=0):
    k = K if k is None else k; g = torch.Generator(device='cpu').manual_seed(seed)
    if orig: A0 = torch.randn(d, k, generator=g).to(dev) * 0.01; lr0, lr1 = 5e-3, 5e-4
    else: A0 = S5.clone() if init == 'cov' else torch.randn(d, k, generator=g).to(dev) / d ** 0.5; lr0, lr1 = 3e-4, 3e-5
    A = torch.nn.Parameter(A0.clone()); opt = torch.optim.Adam([A], lr=lr0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr1); rng = np.random.RandomState(seed + k)
    for s_ in range(steps):
        Q, _ = torch.linalg.qr(A); b = rng.choice(tr, 16); src_ = rng.choice(tr, 16)
        pg, _, _ = fwd(b, swapper(Q, Hf[src_]), grad=True); loss = Fn.nll_loss(torch.log(pg + 1e-9), pred_all[src_])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad(): Q, _ = torch.linalg.qr(A)
    return Q.detach()
def margin(lp, cls):
    o = lp.clone(); o[torch.arange(len(lp)), cls] = -1e9; return lp[torch.arange(len(lp)), cls] - o.max(-1).values
@torch.no_grad()
def clean_pass():
    P, LG = [], []
    for i in range(0, len(te), a.bs):
        pg, lg, _ = fwd(te[i:i + a.bs]); P.append(pg); LG.append(lg)
    return torch.cat(P), LG
PG0, LG0 = clean_pass(); clean = PG0.argmax(1); LP0 = torch.log(PG0 + 1e-9); M0 = margin(LP0, clean); srcp = np.roll(np.arange(len(te)), 7)
@torch.no_grad()
def evaluate(Q):
    P1, P2 = [], []; kt, kn = 0.0, 0
    for bi, i in enumerate(range(0, len(te), a.bs)):
        idx = te[i:i + a.bs]; pg, lg, msk = fwd(idx, erase(Q)); P1.append(pg)
        kl = (LG0[bi].exp() * (LG0[bi] - lg)).sum(-1); kt += float(kl[msk].sum()); kn += int(msk.sum())
        pg2, _, _ = fwd(idx, swapper(Q, Hf[te[srcp[i:i + a.bs]]])); P2.append(pg2)
    P1 = torch.cat(P1); P2 = torch.cat(P2); p1 = P1.argmax(1); cs = clean[srcp]; dfr = cs != clean
    Qd = Q.double()
    return dict(dim=int(Q.shape[1]), flip=float((p1 != clean).float().mean()), acc=float((p1 == gold_all[te]).float().mean()),
                dmargin=float((M0 - margin(torch.log(P1 + 1e-9), clean)).mean()), kl=kt / kn,
                swap=float((P2.argmax(1)[dfr] == cs[dfr]).float().mean()) if dfr.any() else float('nan'),
                relvar=float((Qd.T @ Sig @ Qd).diagonal().mean() / evmax), cos_cov=torch.linalg.svdvals(Q.T @ S5).cpu().tolist())
res = dict(layer=L, fold=F, n_train=len(tr), n_test=len(te), rank=int(K), clean_acc=float((clean == gold_all[te]).float().mean()), methods={})
def save(): res['secs'] = time.time() - t0; json.dump(res, open(OUTF + '.tmp', 'w')); os.replace(OUTF + '.tmp', OUTF)
g0 = torch.Generator(device='cpu').manual_seed(F)
res['methods']['cov'] = evaluate(S5); res['methods']['readout'] = evaluate(Sb)
res['methods']['gauss'] = evaluate(orth(torch.randn(d, K, generator=g0).to(dev)))
print('cov', res['methods']['cov'], flush=True); save()
VAR = [('das_ci', 'cov', 200, False, None), ('das', 'rand', 800, True, None), ('das_ri800', 'rand', 800, False, None), ('das16', 'rand', 800, True, 16)]
for nm, init, st, orig, k in VAR:
    t = time.time(); Q = train_das(init, st, k=k, orig=orig); r = evaluate(Q); r['secs'] = time.time() - t; res['methods'][nm] = r
    print(nm, r, flush=True); save()
res['done'] = True; save(); print('ALLDONE', f'{time.time()-t0:.0f}s', flush=True)
