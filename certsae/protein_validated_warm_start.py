"""Validated warm start (checkpoint paths with a held-out validation split) on ESM-2-650M masked-residue prediction (one layer, one fold)."""
import os, sys, json, time, argparse
import numpy as np, torch, torch.nn.functional as Fn
from transformers import AutoTokenizer, EsmForMaskedLM
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.environ.get('CERTSAE_ROOT', './outputs'))
ap.add_argument('--layer', type=int, required=True); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--bs', type=int, default=32)
torch.backends.cuda.matmul.allow_tf32 = True
a = ap.parse_args(); t0 = time.time(); dev = 'cuda'; L, F = a.layer, a.fold
OUTF = f'{a.root}/results/prot_path/L{L}_f{F}.json'; os.makedirs(os.path.dirname(OUTF), exist_ok=True)
if os.path.exists(OUTF): print('already done'); sys.exit(0)
torch.manual_seed(F); np.random.seed(F)
D = torch.load(f'{a.root}/data/esm650/data.pt', weights_only=False)
fold = D['fold'].numpy(); tr, te = np.where(fold != F)[0], np.where(fold == F)[0]
C = 6; pred_all = D['pred'].long().to(dev); gold_all = D['gold'].long().to(dev)
Hd = D['H'][L].double().to(dev); Hf = Hd.float(); d = Hd.shape[1]
def orth(M):
    U, S, _ = torch.linalg.svd(M, full_matrices=False); return U[:, S > S[0] * 1e-6]
va = tr[::5]; trn = np.setdiff1d(tr, va)
Xtr = Hd[trn]; mu = Xtr.mean(0); Xc = Xtr - mu; Y = Fn.one_hot(pred_all[trn], C).double(); Yc = Y - Y.mean(0)
Sig = Xc.T @ Xc / len(trn); Sxy = Xc.T @ Yc / len(trn); S5 = orth(Sxy).float(); K = S5.shape[1]; MU = mu.float()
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
def margin(lp, cls):
    o = lp.clone(); o[torch.arange(len(lp)), cls] = -1e9; return lp[torch.arange(len(lp)), cls] - o.max(-1).values
def make_eval(ids):
    with torch.no_grad():
        P, LG = [], []
        for i in range(0, len(ids), a.bs):
            pg, lg, _ = fwd(ids[i:i + a.bs]); P.append(pg); LG.append(lg)
    PG0 = torch.cat(P); clean = PG0.argmax(1); M0 = margin(torch.log(PG0 + 1e-9), clean); srcp = np.roll(np.arange(len(ids)), 7)
    @torch.no_grad()
    def ev(Q):
        P1, P2 = [], []; kt, kn = 0.0, 0
        for bi, i in enumerate(range(0, len(ids), a.bs)):
            idx = ids[i:i + a.bs]; pg, lg, msk = fwd(idx, erase(Q)); P1.append(pg)
            kl = (LG[bi].exp() * (LG[bi] - lg)).sum(-1); kt += float(kl[msk].sum()); kn += int(msk.sum())
            pg2, _, _ = fwd(idx, swapper(Q, Hf[ids[srcp[i:i + a.bs]]])); P2.append(pg2)
        P1 = torch.cat(P1); P2 = torch.cat(P2); p1 = P1.argmax(1); cs = clean[srcp]; dfr = cs != clean
        return dict(flip=float((p1 != clean).float().mean()), dmargin=float((M0 - margin(torch.log(P1 + 1e-9), clean)).mean()), kl=kt / kn,
                    swap=float((P2.argmax(1)[dfr] == cs[dfr]).float().mean()) if dfr.any() else float('nan'))
    return ev, clean
ev_te, clean = make_eval(te); ev_va, _ = make_eval(va)
def both(Q):
    r = ev_te(Q); v = ev_va(Q); r.update({'v_dmargin': v['dmargin'], 'v_swap': v['swap'], 'v_kl': v['kl'], 'dim': int(Q.shape[1]),
                                         'cos_cov': torch.linalg.svdvals(Q.T @ S5).cpu().tolist()}); return r
res = dict(layer=L, fold=F, n_train=len(trn), n_val=len(va), n_test=len(te), rank=int(K), clean_acc=float((clean == gold_all[te]).float().mean()), methods={})
def save(): res['secs'] = time.time() - t0; json.dump(res, open(OUTF + '.tmp', 'w')); os.replace(OUTF + '.tmp', OUTF)
res['methods']['cov'] = both(S5); print('cov', res['methods']['cov'], flush=True)
I_d = torch.eye(d, dtype=Sig.dtype, device=dev)
for al in [30.0, 3.0, 0.3]:
    res['methods'][f'ridge|{al}'] = both(orth(torch.linalg.solve(Sig + al * (torch.trace(Sig) / d) * I_d, Sxy)).float())
save()
CK = [100, 200, 400, 800]
def train_path(init, seed=0):
    g = torch.Generator(device='cpu').manual_seed(seed)
    A0 = S5.clone() if init == 'cov' else torch.randn(d, K, generator=g).to(dev) / d ** 0.5
    A = torch.nn.Parameter(A0.clone()); opt = torch.optim.Adam([A], lr=3e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800, eta_min=3e-5); rng = np.random.RandomState(seed + K)
    for s_ in range(800):
        Q, _ = torch.linalg.qr(A); b = rng.choice(trn, 16); src_ = rng.choice(trn, 16)
        pg, _, _ = fwd(b, swapper(Q, Hf[src_]), grad=True); loss = Fn.nll_loss(torch.log(pg + 1e-9), pred_all[src_])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s_ + 1 in CK:
            with torch.no_grad(): Qc, _ = torch.linalg.qr(A)
            res['methods'][f'{init}|{s_ + 1}'] = both(Qc.detach()); print(f'{init}|{s_ + 1}', res['methods'][f'{init}|{s_ + 1}'], flush=True); save()
for init in ['cov', 'rand']: train_path(init)
res['done'] = True; save(); print('ALLDONE', f'{time.time()-t0:.0f}s', flush=True)
