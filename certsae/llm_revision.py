"""Revision experiments on one (model, SAE layer, fold).
probe: linear decodability of the target after each erasure (sufficiency/necessity checks, held-out residual cross-covariance).
base:  INLP, k-sparse probing, group lasso, SOMP, directional ablation at all layers, steering, and the empirical submodularity ratio.
scale: readout erasure estimated from up to 40k auxiliary MMLU-format questions and in top-r principal subspaces.
Metrics: flip (answer changes under ablation at all positions), swap (fraction adopting a source prompt's
answer after transplanting the subspace at the last token), kl (next-token KL on Alpaca prompts)."""
import os, sys, json, time, random, argparse, re
import numpy as np, torch, torch.nn.functional as Fn
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from huggingface_hub import hf_hub_download, list_repo_files
torch.backends.cuda.matmul.allow_tf32 = True
ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.environ.get('CERTSAE_ROOT', './outputs'))
ap.add_argument('--cell', required=True, choices=['gemma_L40', 'llamascope_L25', 'goodfire_L19', 'qwen_L27'])
ap.add_argument('--fold', type=int, required=True); ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--das_steps', type=int, default=300)
ap.add_argument('--task', default='mmlu', choices=['mmlu', 'sst2', 'ioi'])
ap.add_argument('--mode', required=True, choices=['probe', 'base', 'scale']); ap.add_argument('--naux', type=int, default=40000); ap.add_argument('--smoke', action='store_true')
a = ap.parse_args(); t0 = time.time(); dev = 'cuda'
CELLS = dict(gemma_L40=('google/gemma-2-9b-it', 'gemma', 40), llamascope_L25=('meta-llama/Llama-3.1-8B-Instruct', 'llamascope', 25),
             goodfire_L19=('meta-llama/Llama-3.1-8B-Instruct', 'goodfire', 19), qwen_L27=('Qwen/Qwen2.5-7B-Instruct', 'qwen', 27))
MODEL, FAM, L = CELLS[a.cell]
OUTF = f'{a.root}/results/llm_rev/{a.mode}_{a.task}_{a.cell}_f{a.fold}.json'; os.makedirs(os.path.dirname(OUTF), exist_ok=True)
if os.path.exists(OUTF): print('done already'); sys.exit(0)
torch.manual_seed(a.fold); np.random.seed(a.fold); random.seed(a.fold)
# ---------------- SAE (decoder rows unit-normalised; raw norms kept for attribution) ----------------
def load_sae():
    if FAM == 'gemma':
        repo = 'google/gemma-scope-9b-pt-res'; c = []
        try: files = list_repo_files(repo)
        except Exception:   # offline: use the files already present in the local cache
            import glob
            root = os.path.join(os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface')), 'hub', 'models--google--gemma-scope-9b-pt-res', 'snapshots')
            files = [p.split('/snapshots/')[1].split('/', 1)[1] for p in glob.glob(f'{root}/*/layer_*/width_16k/average_l0_*/params.npz')]
        for f in files:
            m = re.match(rf'layer_{L}/width_16k/average_l0_(\d+)/params.npz', f)
            if m: c.append((abs(int(m.group(1)) - 100), f))
        p = np.load(hf_hub_download(repo, sorted(c)[0][1]))
        return dict(Wd=torch.tensor(p['W_dec']), We=torch.tensor(p['W_enc']), be=torch.tensor(p['b_enc']), thr=torch.tensor(p['threshold']), pre=None, scale=1.0, topk=None)
    if FAM == 'llamascope':
        from safetensors.torch import load_file
        repo = 'OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x'; sub = f'Llama3_1-8B-Base-L{L}R-8x'
        hp = json.load(open(hf_hub_download(repo, f'{sub}/hyperparams.json'))); sd = load_file(hf_hub_download(repo, f'{sub}/checkpoints/final.safetensors'))
        We = sd['encoder.weight']; Wd = sd['decoder.weight']; We = We.T if We.shape[0] > We.shape[1] else We; Wd = Wd.T if Wd.shape[0] < Wd.shape[1] else Wd
        an = hp.get('dataset_average_activation_norm'); scale = (We.shape[0] ** 0.5) / an['in'] if isinstance(an, dict) and an.get('in') else 1.0
        thr = hp.get('jump_relu_threshold')
        return dict(Wd=Wd, We=We, be=sd['encoder.bias'], thr=None if thr is None else torch.as_tensor(thr), pre=sd.get('decoder.bias') if hp.get('apply_decoder_bias_to_pre_encoder') else None, scale=scale, topk=None)
    if FAM == 'goodfire':
        sd = torch.load(hf_hub_download('Goodfire/Llama-3.1-8B-Instruct-SAE-l19', 'Llama-3.1-8B-Instruct-SAE-l19.pth'), map_location='cpu')
        return dict(Wd=sd['decoder_linear.weight'].T, We=sd['encoder_linear.weight'].T, be=sd['encoder_linear.bias'], thr=None, pre=None, scale=1.0, topk=None)
    sd = torch.load(hf_hub_download('andyrdt/saes-qwen2.5-7b-instruct', f'resid_post_layer_{L}/trainer_1/ae.pt'), map_location='cpu')
    thr = sd.get('threshold'); thr = None if thr is None or float(thr) < 0 else thr
    return dict(Wd=sd['decoder.weight'].T, We=sd['encoder.weight'].T, be=sd['encoder.bias'], thr=thr, pre=sd.get('b_dec'), scale=1.0, topk=int(sd['k']) if 'k' in sd else None)
S = {k: (v.float().to(dev) if torch.is_tensor(v) else v) for k, v in load_sae().items()}
dnorm = S['Wd'].norm(dim=1).clamp_min(1e-8); W = (S['Wd'] / dnorm[:, None]).T.contiguous()  # d x m unit atoms
d, m = W.shape
def encode(H):
    x = H * S['scale']
    if S['pre'] is not None: x = x - S['pre']
    pre = x @ S['We'] + S['be']
    if S['thr'] is not None: return pre * (pre > S['thr'])
    z = torch.relu(pre)
    if S['topk']:
        v, i = torch.topk(z, S['topk'], dim=-1); z = torch.zeros_like(z).scatter_(-1, i, v)
    return z
# ---------------- model, data ----------------
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = tok.eos_token
kw = dict(torch_dtype=torch.bfloat16, device_map='cuda')
if 'gemma' in MODEL: kw['attn_implementation'] = 'eager'
model = AutoModelForCausalLM.from_pretrained(MODEL, **kw).eval()
for p in model.parameters(): p.requires_grad_(False)
def first_tok(w): return tok.encode(w, add_special_tokens=False)[0]
SUPER = {'stem': ['abstract_algebra','anatomy','astronomy','college_biology','college_chemistry','college_computer_science','college_mathematics','college_physics','computer_security','conceptual_physics','electrical_engineering','elementary_mathematics','high_school_biology','high_school_chemistry','high_school_computer_science','high_school_mathematics','high_school_physics','high_school_statistics','machine_learning'],
 'hum': ['formal_logic','high_school_european_history','high_school_us_history','high_school_world_history','international_law','jurisprudence','logical_fallacies','moral_disputes','moral_scenarios','philosophy','prehistory','professional_law','world_religions'],
 'soc': ['econometrics','high_school_geography','high_school_government_and_politics','high_school_macroeconomics','high_school_microeconomics','high_school_psychology','human_sexuality','professional_psychology','public_relations','security_studies','sociology','us_foreign_policy']}
def supercat(sub): return next((i for i, k in enumerate(['stem', 'hum', 'soc']) if sub in SUPER[k]), 3)
TARGETS = {}
if a.task == 'mmlu':
    def mmlu_prompt(ex):
        q = ex['question'].strip() + '\n' + '\n'.join(f'{"ABCD"[i]}. {c}' for i, c in enumerate(ex['choices'])); return q + '\nAnswer:'
    ds = load_dataset('cais/mmlu', 'all', split='test'); idx = list(range(len(ds))); random.Random(0).shuffle(idx); idx = idx[:2000]
    P_mmlu = [mmlu_prompt(ds[i]) for i in idx]; gold = torch.tensor([ds[i]['answer'] for i in idx])
    letters = [tok.encode(' ' + c, add_special_tokens=False)[-1] for c in 'ABCD']; CAND = torch.tensor([letters] * len(P_mmlu))
    TARGETS['gold'] = (gold, 4); TARGETS['subject'] = (torch.tensor([supercat(ds[i]['subject']) for i in idx]), 4)
elif a.task == 'sst2':
    ds = load_dataset('nyu-mll/glue', 'sst2', split='validation')
    P_mmlu = [f"Review: {e['sentence'].strip()}\nSentiment (positive or negative):" for e in ds]; gold = torch.tensor(ds['label'])
    CAND = torch.tensor([[first_tok(' negative'), first_tok(' positive')]] * len(P_mmlu)); TARGETS['gold'] = (gold, 2)
else:
    names = [n for n in ['Mary', 'John', 'Tom', 'James', 'Anna', 'Sarah', 'Paul', 'Mark', 'Kate', 'Lisa', 'David', 'Emma', 'Peter', 'Laura', 'Simon', 'Alice', 'Robert', 'Linda', 'Daniel', 'Grace']
             if len(tok.encode(' ' + n, add_special_tokens=False)) == 1]
    T = ['When {A} and {B} went to the store, {S} gave a drink to', 'After {A} and {B} went to the park, {S} handed a ball to',
         'When {A} and {B} got a snack at the cafe, {S} decided to give it to', 'Then, {A} and {B} were working at the office. {S} sent an email to',
         'While {A} and {B} were at the beach, {S} threw a frisbee to', 'Since {A} and {B} were cooking dinner, {S} passed the salt to']
    rr = random.Random(0); P_mmlu, CL, G = [], [], []
    for _ in range(1000):
        A_, B_ = rr.sample(names, 2); io = rr.randint(0, 1); S_ = B_ if io == 0 else A_
        P_mmlu.append(rr.choice(T).format(A=A_, B=B_, S=S_)); CL.append([first_tok(' ' + A_), first_tok(' ' + B_)]); G.append(io)
    CAND = torch.tensor(CL); gold = torch.tensor(G); TARGETS['gold'] = (gold, 2)
N = len(P_mmlu); C = CAND.shape[1]
al = load_dataset('tatsu-lab/alpaca', split='train'); aidx = list(range(len(al))); random.Random(0).shuffle(aidx)
P_alp = [al[i]['instruction'] + ('\n' + al[i]['input'] if al[i]['input'] else '') for i in aidx[:1000]]
perm = np.random.RandomState(0).permutation(N); fold = np.zeros(N, dtype=int); fold[perm] = np.arange(N) % 5
tr, te = np.where(fold != a.fold)[0], np.where(fold == a.fold)[0]
block = model.model.layers[L]; HOOK = {'f': None}
def hook(mod, inp, out):
    if HOOK['f'] is None: return out
    h = out[0] if isinstance(out, tuple) else out; h2 = HOOK['f'](h)
    return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
block.register_forward_hook(hook)
def fwd(prompts, fn=None, grad=False, full=False, cand=None):
    enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=1024).to(dev)
    HOOK['f'] = fn
    try:
        with torch.set_grad_enabled(grad):
            lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
    finally: HOOK['f'] = None
    return lg if full else lg.gather(1, cand.to(dev))
@torch.no_grad()
def collect(prompts, cand=None):
    Hs, Pr = [], []
    def cap(h): Hs.append(h[:, -1].float().clone()); return h
    for i in range(0, len(prompts), a.bs):
        out = fwd(prompts[i:i + a.bs], cap, full=cand is None, cand=None if cand is None else cand[i:i + a.bs])
        if cand is not None: Pr.append(out.argmax(-1).cpu())
    return torch.cat(Hs), (torch.cat(Pr) if Pr else None)
H, pred = collect(P_mmlu, CAND); Hb, _ = collect(P_alp)
print('clean acc', (pred == gold).float().mean().item(), f'{time.time()-t0:.0f}s', flush=True)
# ---------------- selections on the training fold ----------------
def orth(M):
    U, Sv, _ = torch.linalg.svd(M.double(), full_matrices=False); return U[:, Sv > Sv[0] * 1e-6].float()
Xtr = H[tr].double(); mu = Xtr.mean(0); Xc = Xtr - mu; Y = Fn.one_hot(pred[tr], C).double().to(dev); Yc = Y - Y.mean(0)
Sig = Xc.T @ Xc / len(tr); Sxy = Xc.T @ Yc / len(tr)
beta = torch.linalg.solve(Sig + 1e-2 * torch.trace(Sig) / d * torch.eye(d, dtype=Sig.dtype, device=dev), Sxy)
def somp(T, k):
    T = (T / T.norm()).float(); R = T.clone(); Q = torch.zeros(d, 0, device=dev); Sel = []
    for _ in range(k):
        Rw = W - Q @ (Q.T @ W); nr = (Rw ** 2).sum(0); sc = ((R.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Rw[:, i] / nr[i].sqrt(); Q = torch.cat([Q, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return Sel
# ======================= shared pieces =======================
lam0 = torch.trace(Sig) / d; I_d = torch.eye(d, dtype=Sig.dtype, device=dev)
def ridge(S_, al, Sg=None): Sg = Sig if Sg is None else Sg; return torch.linalg.solve(Sg + al * (torch.trace(Sg) / d) * I_d, S_)
ev, EV = torch.linalg.eigh(Sig); evc = ev.clamp_min(1e-6 * ev.max())
Wh = (EV * evc.rsqrt()) @ EV.T; Wi = (EV * evc.sqrt()) @ EV.T
def leace_full(S_):
    P_ = orth(Wh @ S_).double(); return (Wi @ P_ @ P_.T @ Wh).float(), mu.float(), None
def leace_coords(Q, S_):
    Qd = Q.double(); Su = Qd.T @ Sig @ Qd; e2, U2 = torch.linalg.eigh(Su); e2 = e2.clamp_min(1e-6 * e2.max())
    Wu = (U2 * e2.rsqrt()) @ U2.T; Wui = (U2 * e2.sqrt()) @ U2.T; P_ = orth(Wu @ (Qd.T @ S_)).double()
    return (Wui @ P_ @ P_.T @ Wu).float(), (Qd.T @ mu).float(), Q.float()
def apply(h, kind, P):
    hf = h.float()
    if kind == 'orth': return (hf - (hf @ P) @ P.T).to(h.dtype)
    A_, mu_, Q_ = P
    if Q_ is None: return (hf - (hf - mu_) @ A_.T).to(h.dtype)
    u = hf @ Q_; return (hf - ((u - mu_) @ A_.T) @ Q_.T).to(h.dtype)
def onehot_c(y, c): Y_ = Fn.one_hot(y, c).double().to(dev); return Y_ - Y_.mean(0)
def xcov(Hx, y, c): Xc_ = Hx.double() - Hx.double().mean(0); return Xc_.T @ onehot_c(y, c) / len(Hx)
res = dict(cell=a.cell, task=a.task, mode=a.mode, model=MODEL, layer=L, fold=a.fold, n_train=len(tr), n_test=len(te))
def save():
    res['secs'] = time.time() - t0; json.dump(res, open(OUTF + '.tmp', 'w')); os.replace(OUTF + '.tmp', OUTF); print('saved', f'{time.time()-t0:.0f}s', flush=True)
if a.smoke: te = te[:24]; OUTF = OUTF.replace('.json', '_smoke.json')
Pte = [P_mmlu[j] for j in te]; Cte = CAND[te]; Hte = H[te]
@torch.no_grad()
def task_logits(fn, prompts=None, cand=None):
    prompts = Pte if prompts is None else prompts; cand = Cte if cand is None else cand
    return torch.cat([fwd(prompts[i:i + a.bs], fn, cand=cand[i:i + a.bs]).cpu() for i in range(0, len(prompts), a.bs)])
@torch.no_grad()
def alp_logp(fn): return torch.cat([fwd(P_alp[i:i + a.bs], fn, full=True).log_softmax(-1).cpu() for i in range(0, 200, a.bs)])
def margin(lg, cls):   # logit of class cls minus best other class
    o = lg.clone(); o[torch.arange(len(lg)), cls] = -1e9; return lg[torch.arange(len(lg)), cls] - o.max(-1).values
clean_lg = task_logits(None); clean = clean_lg.argmax(-1); clean_m = margin(clean_lg, clean)
def causal(fn, kl=True):
    lg = task_logits(fn); pr = lg.argmax(-1)
    r = dict(flip=float((pr != clean).float().mean()), acc=float((pr == gold[te]).float().mean()), acc_clean=float((clean == gold[te]).float().mean()),
             dmargin=float((clean_m - margin(lg, clean)).mean()))
    if kl:
        ca = CA['v'] if 'v' in CA else CA.setdefault('v', alp_logp(None))
        r['kl'] = float((ca.exp() * (ca - alp_logp(fn))).sum(-1).mean())
    return r
CA = {}
def erase_fn(kind, P): return lambda h, kind=kind, P=P: apply(h, kind, P)

# ======================= mode: probe =======================
if a.mode == 'probe':
    from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
    def probes(Xtr_, ytr, Xte_, yte, logit=True):
        m_, s_ = Xtr_.mean(0), Xtr_.std(0) + 1e-6; A_, B_ = (Xtr_ - m_) / s_, (Xte_ - m_) / s_
        out = dict(ridge=float(RidgeClassifierCV(alphas=np.logspace(-1, 5, 7)).fit(A_, ytr).score(B_, yte)))
        if logit: out['logistic'] = float(LogisticRegression(C=0.05, max_iter=3000).fit(A_, ytr).score(B_, yte)); return out
    Hn_tr, Hn_te = H[tr].cpu().numpy(), H[te].cpu().numpy()
    tg = dict(pred=(pred, C)); tg.update(TARGETS)
    res['probe'] = {}
    for tname, (yv, c_) in tg.items():
        ytr, yte = yv[tr].numpy(), yv[te].numpy(); St = xcov(H[tr], yv[tr], c_); Ste = xcov(H[te], yv[te], c_)
        ot = somp(St, 20)
        SUBS = {'readout': ('orth', orth(ridge(St, 1e-2))), 'covariance': ('orth', orth(St)), 'cert|20': ('orth', orth(W[:, ot])),
                'leace_full': ('leace', leace_full(St)), 'cert_leace|20': ('leace', leace_coords(orth(W[:, ot]), St)),
                'gauss|20': ('orth', orth(torch.randn(d, 20, device=dev)))}
        pr_ = dict(full=probes(Hn_tr, ytr, Hn_te, yte), maj=float(np.mean(yte == np.bincount(ytr).argmax())))
        for key, (kind, P) in SUBS.items():
            Etr = apply(H[tr], kind, P).float(); Ete = apply(H[te], kind, P).float()
            r = probes(Etr.cpu().numpy(), ytr, Ete.cpu().numpy(), yte)
            r['resid_xcov'] = float(xcov(Ete, yv[te], c_).norm() / Ste.norm())        # held-out cross-covariance left after erasure
            if kind == 'orth': r['dim'] = int(P.shape[1]); r['in'] = probes((H[tr].float() @ P).cpu().numpy(), ytr, (H[te].float() @ P).cpu().numpy(), yte, logit=False)
            pr_[key] = r; print(tname, key, r, flush=True)
        res['probe'][tname] = pr_
    # behavioural check on the same fold: answers after erasing each subspace of the position/gold label and of the prediction
    res['causal'] = {}
    for tname, (yv, c_) in tg.items():
        St = xcov(H[tr], yv[tr], c_)
        for key, (kind, P) in {'readout': ('orth', orth(ridge(St, 1e-2))), 'covariance': ('orth', orth(St)), 'leace_full': ('leace', leace_full(St))}.items():
            res['causal'][f'{tname}:{key}'] = causal(erase_fn(kind, P), kl=False)
    save(); sys.exit(0)

# ======================= mode: base =======================
if a.mode == 'base':
    T0 = Sxy / Sxy.norm(); ER = {}
    ER['dense_cov|0'] = ('orth', orth(Sxy)); ER['dense_beta|0'] = ('orth', orth(beta))
    oc = somp(Sxy, 40)
    for k in [5, 20]: ER[f'somp_cov|{k}'] = ('orth', orth(W[:, oc[:k]]))
    # plain SOMP (Tropp et al.): correlation with the residual, unit atoms, no renormalisation by the residual atom norm
    def somp_plain(T, k):
        T = (T / T.norm()).float(); R = T.clone(); Sel = []
        for _ in range(k):
            sc = ((R.T @ W) ** 2).sum(0)
            if Sel: sc[Sel] = -1
            Sel.append(int(sc.argmax())); Q = orth(W[:, Sel]); R = T - Q @ (Q.T @ T)
        return Sel
    os_ = somp_plain(Sxy, 20)
    for k in [5, 20]: ER[f'somp_plain|{k}'] = ('orth', orth(W[:, os_[:k]]))
    # group lasso over the dictionary: 0.5||T - W C||^2 + lam sum_i ||C_i||, FISTA; lam lowered until at least k rows are active
    def glasso(T, k, iters=300):
        T = (T / T.norm()).float(); v_ = torch.randn(W.shape[1], device=dev)
        for _ in range(50): v_ = W.T @ (W @ v_); v_ = v_ / v_.norm()
        Lc = float((W @ v_).norm() ** 2) * 1.05; lam = float((W.T @ T).norm(dim=1).max()) * 0.9
        for _ in range(25):
            Cm = torch.zeros(W.shape[1], T.shape[1], device=dev); Yk = Cm.clone(); tk = 1.0
            for _ in range(iters):
                G = Yk - (W.T @ (W @ Yk - T)) / Lc; nr = G.norm(dim=1, keepdim=True)
                Cn = G * (1 - lam / Lc / nr.clamp_min(1e-12)).clamp_min(0); tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2
                Yk = Cn + (tk - 1) / tn * (Cn - Cm); Cm, tk = Cn, tn
            nz = int((Cm.norm(dim=1) > 0).sum())
            if nz >= k: break
            lam *= 0.6
        return Cm.norm(dim=1).argsort(descending=True)[:k].tolist(), nz
    og, nzg = glasso(Sxy, 20); res['glasso_active'] = nzg
    for k in [5, 20]: ER[f'glasso|{k}'] = ('orth', orth(W[:, og[:k]]))
    # k-sparse probing (Gurnee et al.): L1-regularised multinomial logistic regression on SAE codes, atoms ranked by coefficient norm
    def ksparse(k, iters=400 if not a.smoke else 20):
        Z = encode(H[tr]); zs = Z.std(0) + 1e-6; Zs = (Z - Z.mean(0)) / zs; Zs[:, Z.std(0) < 1e-6] = 0; yb = pred[tr].to(dev)
        lam = 0.05
        for _ in range(20):
            Wc = torch.zeros(Zs.shape[1], C, device=dev, requires_grad=False); b0 = torch.zeros(C, device=dev); lr = 0.5
            for _ in range(iters):
                Wc.requires_grad_(True); b0.requires_grad_(True)
                loss = Fn.cross_entropy(Zs @ Wc + b0, yb); gW, gb = torch.autograd.grad(loss, [Wc, b0])
                with torch.no_grad():
                    Wc = Wc - lr * gW; Wc = torch.sign(Wc) * (Wc.abs() - lr * lam).clamp_min(0); b0 = b0 - lr * gb
            nz = int((Wc.norm(dim=1) > 0).sum())
            if nz >= k: break
            lam *= 0.6
        return Wc.norm(dim=1).argsort(descending=True)[:k].tolist()
    ok_ = ksparse(20)
    for k in [5, 20]: ER[f'ksparse|{k}'] = ('orth', orth(W[:, ok_[:k]]))
    # INLP (Ravfogel et al.): repeatedly fit a multinomial logistic classifier and project out its weight vectors
    def inlp(T_):
        Q = torch.zeros(d, 0, device=dev); X = H[tr].float(); X = (X - X.mean(0)); yb = pred[tr].to(dev); out = {}
        for t in range(1, T_ + 1):
            Xp = X - (X @ Q) @ Q.T; sc = Xp.std() + 1e-6; Wc = torch.zeros(d, C, device=dev, requires_grad=True); b0 = torch.zeros(C, device=dev, requires_grad=True)
            opt = torch.optim.LBFGS([Wc, b0], max_iter=200, line_search_fn='strong_wolfe')
            def clo():
                opt.zero_grad(); l_ = Fn.cross_entropy(Xp / sc @ Wc + b0, yb) + 1e-3 * (Wc ** 2).sum(); l_.backward(); return l_
            opt.step(clo); Q = orth(torch.cat([Q, Wc.detach() - Q @ (Q.T @ Wc.detach())], 1))
            if t in (1, 4, 10): out[t] = Q.clone()
        return out
    for t, Q in inlp(10).items(): ER[f'inlp|{t}'] = ('orth', Q)
    ER['gauss|20'] = ('orth', orth(torch.randn(d, 20, device=dev)))
    res['methods'] = {}
    for key, (kind, P) in ER.items():
        r = causal(erase_fn(kind, P)); r['dim'] = int(P.shape[1]); res['methods'][key] = r; print(key, r, flush=True)
    # directional ablation at every layer and position (Arditi et al.): rank-1 top direction of the covariance, and the full covariance subspace
    ALL = {'P': None}
    def hall(mod, inp, out):
        if ALL['P'] is None: return out
        h = out[0] if isinstance(out, tuple) else out; hf = h.float(); h2 = (hf - (hf @ ALL['P']) @ ALL['P'].T).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
    hs_ = [lay.register_forward_hook(hall) for lay in model.model.layers]
    U1 = orth(Sxy)[:, :1]
    for key, P in [('dirabl_all|1', U1), ('dirabl_all|cov', orth(Sxy)), ('dirabl_all|readout', orth(beta))]:
        ALL['P'] = P; r = causal(None); ALL['P'] = None; res['methods'][key] = r; print(key, r, flush=True)
    for h_ in hs_: h_.remove()
    # steering: add the class-mean difference toward target class (clean+1 mod C) at the last token, restricted to each subspace at equal norm
    ytr_ = pred[tr]; MUc = torch.stack([H[tr][ytr_ == j].mean(0) if (ytr_ == j).any() else H[tr].mean(0) for j in range(C)]).float()
    tgt = (clean + 1) % C; res['steer'] = {}
    for key, Q in [('covariance', orth(Sxy)), ('readout', orth(beta)), ('cert|20', orth(W[:, oc[:20]])), ('gauss|3', orth(torch.randn(d, C - 1, device=dev)))]:
        for alpha in [1.0, 2.0, 4.0]:
            outp = []
            for i in range(0, len(Pte), a.bs):
                cl = clean[i:i + a.bs]; tt = tgt[i:i + a.bs]; v = (MUc[tt] - MUc[cl]).to(dev); vn = v.norm(dim=1, keepdim=True)
                vp = (v @ Q) @ Q.T; vp = vp / vp.norm(dim=1, keepdim=True).clamp_min(1e-8) * vn * alpha
                def st(h, vp=vp): h = h.clone(); h[:, -1] = (h[:, -1].float() + vp).to(h.dtype); return h
                outp.append(fwd(Pte[i:i + a.bs], st, cand=Cte[i:i + a.bs]).argmax(-1).cpu())
            res['steer'][f'{key}|{alpha:g}'] = float((torch.cat(outp) == tgt).float().mean())
    print('steer', res['steer'], flush=True)
    # empirical submodularity ratio along the greedy path of the necessity target
    def r2(S):
        if not S: return 0.0
        Q = orth(W[:, S]).double(); return float(((Q.T @ T0) ** 2).sum())
    gam = []
    for j in [0, 5, 10, 20]:
        Lset = oc[:j]; base_ = r2(Lset)
        for S in [oc[j:j + 20]]:
            gains = sum(r2(Lset + [x]) - base_ for x in S); joint = r2(Lset + S) - base_
            gam.append(dict(L=j, ratio=gains / max(joint, 1e-12)))
        # top-20 atoms by individual marginal gain at L, the adversarial set for the ratio
        Q = orth(W[:, Lset]).double() if Lset else torch.zeros(d, 0, dtype=torch.float64, device=dev)
        Rw = W.double() - Q @ (Q.T @ W.double()); nr = (Rw ** 2).sum(0); Rt = T0 - Q @ (Q.T @ T0)
        g1 = ((Rt.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); g1[nr < 1e-8] = -1
        if Lset: g1[Lset] = -1
        S2 = g1.argsort(descending=True)[:20].tolist(); joint2 = r2(Lset + S2) - base_
        gam.append(dict(L=j, ratio_top=float(g1[S2].sum()) / max(joint2, 1e-12)))
    G40 = W[:, oc[:40]].double(); res['gamma'] = gam; res['lam_min_gram40'] = float(torch.linalg.eigvalsh(G40.T @ G40)[0])
    res['r2_path'] = [r2(oc[:k]) for k in [1, 2, 3, 5, 10, 20, 40]]
    print('gamma', gam, res['lam_min_gram40'], flush=True)
    save(); sys.exit(0)

# ======================= mode: scale =======================
aux = load_dataset('cais/mmlu', 'auxiliary_train', split='train')
ai = list(range(len(aux))); random.Random(1).shuffle(ai); P_aux = []
for i in ai:
    ex = aux[i]; ex = ex['train'] if 'train' in ex and isinstance(ex['train'], dict) else ex
    if len(ex['choices']) != 4: continue
    P_aux.append(mmlu_prompt(ex))
    if len(P_aux) >= a.naux: break
tok.truncation_side = 'left'
Ha, pa = collect(P_aux, torch.tensor([CAND[0].tolist()] * len(P_aux))); print('aux collected', Ha.shape, f'{time.time()-t0:.0f}s', flush=True)
res['aux_pred_hist'] = torch.bincount(pa, minlength=C).tolist(); res['scale'] = {}
Bref = None
for n in sorted(set([x for x in [1600, 6400, 25600] if x < len(P_aux)] + [len(P_aux)])):
    X = Ha[:n].double(); Xc_ = X - X.mean(0); Sg = Xc_.T @ Xc_ / n; Sx = Xc_.T @ onehot_c(pa[:n], C) / n
    e_, V_ = torch.linalg.eigh(Sg); e_, V_ = e_.flip(0), V_.flip(1)
    rs = {}
    for r in [16, 64, 256, 1024, d] if not a.smoke else [16, 64]:
        if r > n: continue
        Vr = V_[:, :r]; Br = Vr @ ((Vr.T @ Sx) / e_[:r, None].clamp_min(1e-12))     # least-squares readout within the top-r principal subspace
        Q = orth(Br); rr_ = causal(erase_fn('orth', Q), kl=(r == d));
        lam_w = (Q.double().T @ Sg @ Q.double()).diagonal() / e_[0]; rr_['rel_var'] = lam_w.tolist()     # variance of the erased directions relative to top eigenvalue
        rs[str(r)] = rr_; print(n, r, rr_, flush=True)
        if r == d and n == len(P_aux): Bref = Br
    Qc = orth(Sx); rc = causal(erase_fn('orth', Qc), kl=False); rc['rel_var'] = ((Qc.double().T @ Sg @ Qc.double()).diagonal() / e_[0]).tolist(); rs['cov'] = rc
    Qg = orth(ridge(Sx, 1e-2, Sg)); rs['ridge_1e-2'] = causal(erase_fn('orth', Qg), kl=False)
    res['scale'][str(n)] = rs; save()
save()
