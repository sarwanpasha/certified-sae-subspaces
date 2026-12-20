# Control experiments for the two alternative targets reported as null results in the paper:
# the second moment of the answer-logit gradient, and iterated covariance erasure.
# Both are worse than the plain cross-covariance target; see the Results section.
"""Head-to-head comparison of dictionary selection rules on one (model, SAE layer, fold).
Compares Cert-SAE in the Euclidean and in the Sigma metric, with and without local swap refinement, against
univariate, gradient-based, convex and trained-sparse selection, under one protocol and with matched budgets.
"""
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
ap.add_argument('--das_steps', type=int, default=800); ap.add_argument('--layer', type=int, default=0)
ap.add_argument('--task', default='mmlu', choices=['mmlu', 'mmlu2', 'sst2', 'ioi'])
ap.add_argument('--mode', required=True, choices=['sel']); ap.add_argument('--naux', type=int, default=40000); ap.add_argument('--smoke', action='store_true')
a = ap.parse_args(); t0 = time.time(); dev = 'cuda'
CELLS = dict(gemma_L40=('google/gemma-2-9b-it', 'gemma', 40), llamascope_L25=('meta-llama/Llama-3.1-8B-Instruct', 'llamascope', 25),
             goodfire_L19=('meta-llama/Llama-3.1-8B-Instruct', 'goodfire', 19), qwen_L27=('Qwen/Qwen2.5-7B-Instruct', 'qwen', 27))
MODEL, FAM, L = CELLS[a.cell]; L = a.layer or L
OUTF = f'{a.root}/results/llm_sel/{a.mode}_{a.task}_{FAM}_L{L}_f{a.fold}.json'; os.makedirs(os.path.dirname(OUTF), exist_ok=True)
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
if a.task in ('mmlu', 'mmlu2'):
    def mmlu_prompt(ex):
        if a.task == 'mmlu2':
            return 'Question: ' + ex['question'].strip() + '\n' + '\n'.join(f'{i + 1}) {c}' for i, c in enumerate(ex['choices'])) + '\nRespond with the number of the correct option.\nNumber:'
        q = ex['question'].strip() + '\n' + '\n'.join(f'{"ABCD"[i]}. {c}' for i, c in enumerate(ex['choices'])); return q + '\nAnswer:'
    ds = load_dataset('cais/mmlu', 'all', split='test'); idx = list(range(len(ds))); random.Random(0).shuffle(idx); idx = idx[:2000]
    P_mmlu = [mmlu_prompt(ds[i]) for i in idx]; gold = torch.tensor([ds[i]['answer'] for i in idx])
    letters = [tok.encode(' ' + c, add_special_tokens=False)[-1] for c in ('1234' if a.task == 'mmlu2' else 'ABCD')]; CAND = torch.tensor([letters] * len(P_mmlu))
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
res = dict(fam=FAM, cell=a.cell, task=a.task, mode=a.mode, model=MODEL, layer=L, fold=a.fold, n_train=len(tr), n_test=len(te))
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

# ======================= helpers shared by the modes =======================
def somp_d(T, k, Wd):
    T = (T / T.norm()).float(); R = T.clone(); Q = torch.zeros(d, 0, device=dev); Sel = []; path = []
    for _ in range(k):
        Rw = Wd - Q @ (Q.T @ Wd); nr = (Rw ** 2).sum(0); sc = ((R.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Rw[:, i] / nr[i].sqrt(); Q = torch.cat([Q, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
        path.append(float(1 - (R ** 2).sum()))
    return Sel, path
src = np.roll(np.arange(len(te)), 7)
@torch.no_grad()
def swap_rate(Q):
    out = []
    for i in range(0, len(Pte), a.bs):
        hs = Hte[src[i:i + a.bs]]
        def sw(h, hs=hs, Q=Q):
            h = h.clone(); cur = h[:, -1].float(); h[:, -1] = (cur + ((hs - cur) @ Q) @ Q.T).to(h.dtype); return h
        out.append(fwd(Pte[i:i + a.bs], sw, cand=Cte[i:i + a.bs]).argmax(-1).cpu())
    ps = torch.cat(out); cs = clean[src]; dfr = cs != clean
    return float((ps[dfr] == cs[dfr]).float().mean()) if dfr.any() else float('nan')
ytr_ = pred[tr]; MUc = torch.stack([H[tr][ytr_ == j].mean(0) if (ytr_ == j).any() else H[tr].mean(0) for j in range(C)]).float()
@torch.no_grad()
def steer_rate(Q, alpha=1.0):
    tgt = (clean + 1) % C; outp = []
    for i in range(0, len(Pte), a.bs):
        cl = clean[i:i + a.bs]; tt = tgt[i:i + a.bs]; v = (MUc[tt] - MUc[cl]).to(dev); vn = v.norm(dim=1, keepdim=True)
        vp = (v @ Q) @ Q.T; vp = vp / vp.norm(dim=1, keepdim=True).clamp_min(1e-8) * vn * alpha
        def st(h, vp=vp): h = h.clone(); h[:, -1] = (h[:, -1].float() + vp).to(h.dtype); return h
        outp.append(fwd(Pte[i:i + a.bs], st, cand=Cte[i:i + a.bs]).argmax(-1).cpu())
    return float((torch.cat(outp) == tgt).float().mean())
def relvar(Q): Qd = Q.double(); return float((Qd.T @ Sig @ Qd).diagonal().mean() / ev.max())
def full_eval(kind, P, kl=True):
    r = causal(erase_fn(kind, P), kl=kl)
    if kind == 'orth': r['dim'] = int(P.shape[1]); r['swap'] = swap_rate(P); r['steer'] = steer_rate(P); r['relvar'] = relvar(P)
    return r

# ======================= mode: sel =======================
KS = [5, 10, 20]; POOL = 2048; res['sel'] = {}; res['dense'] = {}; res['time'] = {}
Sh = Wi.float()                      # Sigma^{1/2}
Tcov = (Sxy / Sxy.norm()).float()
Tboth = torch.cat([Sxy / Sxy.norm(), beta / beta.norm()], 1).float()
def chunk_mm(A, B, cs=16384):        # A @ B with B wide, in chunks
    return torch.cat([A @ B[:, i:i + cs] for i in range(0, B.shape[1], cs)], 1)
Wsig = chunk_mm(Sh, W)               # atoms in the Sigma metric
def greedy(T, Wd, k):
    T = T / T.norm(); R = T.clone(); Q = torch.zeros(Wd.shape[0], 0, device=dev); Sel = []
    for _ in range(k):
        Rw = Wd - Q @ (Q.T @ Wd); nr = (Rw ** 2).sum(0); sc = ((R.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Rw[:, i] / nr[i].sqrt(); Q = torch.cat([Q, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return Sel
SigF = Sig.float()
def sig_mm(A, cs=32768): return torch.cat([SigF @ A[:, i:i + cs] for i in range(0, A.shape[1], cs)], 1)
vbar = float((W * sig_mm(W)).sum(0).mean())     # mean variance carried by one atom direction
def greedy_ratio(T, k, delta):
    """Greedy on captured target energy per unit of removed variance (Proposition spectral, part b)."""
    T = (T / T.norm()).float(); R = T.clone(); Q = torch.zeros(d, 0, device=dev); Sel = []
    for _ in range(k):
        Rw = W - Q @ (Q.T @ W); nr = (Rw ** 2).sum(0)
        g = ((R.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10)
        v = (Rw * sig_mm(Rw)).sum(0) / nr.clamp_min(1e-10)
        sc = g / (v + delta * vbar); sc[nr < 1e-8] = -1; sc[g <= 0] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Rw[:, i] / nr[i].sqrt(); Q = torch.cat([Q, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return Sel
def energy(T, Wd, S):
    if not S: return 0.0
    Q = orth(Wd[:, S]); return float(((Q.T @ T) ** 2).sum())
def swap_refine(T, Wd, S, pool, passes=6):
    T = T / T.norm(); S = list(S); best = energy(T, Wd, S)
    for _ in range(passes):
        moved = False
        for pos in range(len(S)):
            rest = [x for x in S if x != S[pos]]
            Q = orth(Wd[:, rest]) if rest else torch.zeros(Wd.shape[0], 0, device=dev)
            Rw = Wd[:, pool] - (Q @ (Q.T @ Wd[:, pool]) if Q.shape[1] else 0)
            Rt = T - (Q @ (Q.T @ T) if Q.shape[1] else 0)
            nr = (Rw ** 2).sum(0); sc = ((Rt.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8] = -1
            for q_, x in enumerate(pool):
                if x in rest: sc[q_] = -1
            cand = int(pool[int(sc.argmax())]); base = energy(T, Wd, rest)
            if base + float(sc.max()) > best + 1e-9 and cand != S[pos]:
                S[pos] = cand; best = base + float(sc.max()); moved = True
        if not moved: break
    return S, best
def cand_pool(T, Wd, n=POOL):
    sc = ((T.T @ Wd) ** 2).sum(0) / (Wd ** 2).sum(0).clamp_min(1e-10)
    return sc.argsort(descending=True)[:n].tolist()
# ---- univariate, gradient and convex baselines ----
Ztr, Zb = encode(H[tr]), encode(Hb); zm = Ztr.mean(0); yb = pred[tr].to(dev)
md = (zm - Zb.mean(0)).abs()
anova = ((torch.stack([Ztr[yb == j].mean(0) if (yb == j).any() else zm for j in range(C)]) - zm) ** 2).sum(0) / (Ztr.var(0) + 1e-9)
zbar = zm; score = torch.zeros(m, device=dev); sub = tr[:512]
for i in range(0, len(sub), 8):
    b = sub[i:i + 8]; delta = torch.zeros(len(b), d, device=dev, requires_grad=True)
    def addd(h, delta=delta): h = h.clone(); h[:, -1] = h[:, -1] + delta.to(h.dtype); return h
    lg = fwd([P_mmlu[j] for j in b], addd, grad=True, cand=CAND[b])
    lg.log_softmax(-1)[torch.arange(len(b)), pred[b].to(dev)].sum().backward()
    score += ((zbar - encode(H[b])) * dnorm * (delta.grad.float() @ W)).abs().sum(0)
atp = score.argsort(descending=True)
def ols_data(k):
    A = (Xc.float() @ W); A = A - A.mean(0); R = Yc.float().clone(); Qd = torch.zeros(A.shape[0], 0, device=dev); Sel = []
    for _ in range(k):
        Ar = A - Qd @ (Qd.T @ A); nr = (Ar ** 2).sum(0); sc = ((R.T @ Ar) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-6 * nr.max()] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Ar[:, i] / nr[i].sqrt(); Qd = torch.cat([Qd, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return Sel
def glasso(T, k, iters=300):
    T = (T / T.norm()).float(); v_ = torch.randn(m, device=dev)
    for _ in range(50): v_ = W.T @ (W @ v_); v_ = v_ / v_.norm()
    Lc = float((W @ v_).norm() ** 2) * 1.05; lam = float((W.T @ T).norm(dim=1).max()) * 0.9
    for _ in range(25):
        Cm = torch.zeros(m, T.shape[1], device=dev); Yk = Cm.clone(); tk = 1.0
        for _ in range(iters):
            G = Yk - (W.T @ (W @ Yk - T)) / Lc; nr = G.norm(dim=1, keepdim=True)
            Cn = G * (1 - lam / Lc / nr.clamp_min(1e-12)).clamp_min(0); tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2
            Yk = Cn + (tk - 1) / tn * (Cn - Cm); Cm, tk = Cn, tn
        if int((Cm.norm(dim=1) > 0).sum()) >= k: break
        lam *= 0.6
    return Cm.norm(dim=1).argsort(descending=True)[:k].tolist()
def ksparse(k, iters=400):
    Zs = (Ztr - zm) / (Ztr.std(0) + 1e-6); Zs[:, Ztr.std(0) < 1e-6] = 0; lam = 0.05
    for _ in range(20):
        Wc = torch.zeros(m, C, device=dev); b0 = torch.zeros(C, device=dev); lr = 0.5
        for _ in range(iters):
            Wc.requires_grad_(True); b0.requires_grad_(True)
            gW, gb = torch.autograd.grad(Fn.cross_entropy(Zs @ Wc + b0, yb), [Wc, b0])
            with torch.no_grad():
                Wc = Wc - lr * gW; Wc = torch.sign(Wc) * (Wc.abs() - lr * lam).clamp_min(0); b0 = b0 - lr * gb
        if int((Wc.norm(dim=1) > 0).sum()) >= k: break
        lam *= 0.6
    return Wc.norm(dim=1).argsort(descending=True)[:k].tolist()
# ---- trained sparse selection: group-sparse coefficients fitted by interchange loss ----
def das_sparse(k, steps=300):
    pool = sorted(set(cand_pool(Tcov, W, 256) + atp[:256].tolist())); Wp = W[:, pool]
    Cp = torch.nn.Parameter(torch.randn(len(pool), k, device=dev) * 0.01); opt = torch.optim.Adam([Cp], lr=5e-3)
    rng = np.random.RandomState(0)
    for s_ in range(steps):
        b = rng.choice(tr, 8); src_ = rng.choice(tr, 8); Q, _ = torch.linalg.qr(Wp @ Cp); hs = H[src_]
        def iv(h, Q=Q, hs=hs):
            h = h.clone(); cur = h[:, -1].float(); h[:, -1] = (cur + ((hs - cur) @ Q) @ Q.T).to(h.dtype); return h
        lg = fwd([P_mmlu[j] for j in b], iv, grad=True, cand=CAND[b])
        loss = Fn.cross_entropy(lg, pred[src_].to(dev)) + 2e-3 * Cp.norm(dim=1).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): idx = Cp.norm(dim=1).argsort(descending=True)[:k].tolist()
    return [pool[i] for i in idx]
# ---- build every selection, timed ----
SEL = {}
def timed(name, fn):
    torch.cuda.synchronize(); t = time.time(); out = fn(); torch.cuda.synchronize()
    res['time'][name] = time.time() - t; print('sel', name, f'{res["time"][name]:.1f}s', flush=True); return out
pool_e = cand_pool(Tcov, W); pool_s = cand_pool((Sh @ Tcov), Wsig)
for k in KS:
    SEL[f'cert|{k}'] = timed(f'cert|{k}', lambda k=k: greedy(Tcov, W, k))
    SEL[f'certsig|{k}'] = timed(f'certsig|{k}', lambda k=k: greedy(Sh @ Tcov, Wsig, k))
    for dl, nm in [(0.3, 'certr30'), (1.0, 'certr100')]:
        SEL[f'{nm}|{k}'] = timed(f'{nm}|{k}', lambda k=k, dl=dl: greedy_ratio(Tcov, k, dl))
    SEL[f'md|{k}'] = md.argsort(descending=True)[:k].tolist()
    SEL[f'anova|{k}'] = anova.argsort(descending=True)[:k].tolist()
    SEL[f'atp|{k}'] = atp[:k].tolist()
    SEL[f'ols|{k}'] = timed(f'ols|{k}', lambda k=k: ols_data(k))
    SEL[f'glasso|{k}'] = timed(f'glasso|{k}', lambda k=k: glasso(Tcov, k))
    SEL[f'ksparse|{k}'] = timed(f'ksparse|{k}', lambda k=k: ksparse(k))
    SEL[f'dassparse|{k}'] = timed(f'dassparse|{k}', lambda k=k: das_sparse(k))
    SEL[f'rand|{k}'] = torch.randperm(m)[:k].tolist()
# energies in both metrics, then causal evaluation under both erasure operators
for key, S in SEL.items():
    Q = orth(W[:, S])
    r = full_eval('orth', Q); r['eta_eucl'] = energy(Tcov, W, S); r['eta_sigma'] = energy(Sh @ Tcov, Wsig, S)
    r['secs'] = res['time'].get(key); res['sel'][key] = r; print(key, r, flush=True)
    Qp = orth(Q @ (Q.T @ Sxy.float()))
    rp = full_eval('orth', Qp); rp['eta_eucl'] = r['eta_eucl']; res['sel'][key + '+proj'] = rp; print(key + '+proj', rp, flush=True)
    save()
# rank sweep inside the sparse support: erase only the top-r target directions spanned by the atoms
for key in [f'{nm}|20' for nm in ['cert', 'certsig', 'atp', 'dassparse', 'glasso', 'ksparse']]:
    if key not in SEL: continue
    Qs = orth(W[:, SEL[key]]); U_, _, _ = torch.linalg.svd((Qs @ (Qs.T @ Sxy.float())).double(), full_matrices=False)
    for r_ in (1, 2):
        rr = full_eval('orth', U_[:, :r_].float()); res['sel'][f'{key}+p{r_}'] = rr
        print(f'{key}+p{r_}', rr, flush=True)
    save()
# within-class covariance path: the regularized discriminant direction
lab_tr = pred[tr].to(dev)
Xw = Xc.clone()
for cc in range(C):
    msk = (lab_tr == cc)
    if int(msk.sum()) > 1: Xw[msk] = Xtr[msk] - Xtr[msk].mean(0)
Sigw = Xw.T @ Xw / len(tr)
for al in [10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01]:
    Qw = orth(ridge(Sxy, al, Sigw).float())
    res['dense'][f'ridgew|{al}'] = full_eval('orth', Qw)
    print(f'ridgew|{al}', res['dense'][f'ridgew|{al}'], flush=True)
save()
# ---- sensitivity subspace: second moment of the answer-logit gradient (Prop. stein, beyond the mean) ----
Gacc = torch.zeros(d, d, dtype=torch.float64, device=dev); ng = 0
sub2 = tr[:1024]
for i in range(0, len(sub2), 8):
    b = sub2[i:i + 8]; dlt = torch.zeros(len(b), d, device=dev, requires_grad=True)
    def addg(h, dlt=dlt): h = h.clone(); h[:, -1] = h[:, -1] + dlt.to(h.dtype); return h
    lgg = fwd([P_mmlu[j] for j in b], addg, grad=True, cand=CAND[b])
    lgg.log_softmax(-1)[torch.arange(len(b)), pred[b].to(dev)].sum().backward()
    gg = dlt.grad.double(); Gacc += gg.T @ gg; ng += len(b)
Cg = Gacc / max(ng, 1)
eg_, EG_ = torch.linalg.eigh(Cg)
Qg = EG_[:, torch.argsort(eg_, descending=True)].float()
for r_ in (3, 6, 16):
    res['dense'][f'grad|{r_}'] = full_eval('orth', Qg[:, :r_])
    print(f'grad|{r_}', res['dense'][f'grad|{r_}'], flush=True)
save()
Tg = Qg[:, :6]
for kk in (20, 50):
    Sg = greedy(Tg / Tg.norm(), W, kk); Qsg = orth(W[:, Sg])
    for r_ in (3, 6):
        Qpg = orth(Qsg @ (Qsg.T @ Tg[:, :r_]))
        res['sel'][f'certg|{kk}+p{r_}'] = full_eval('orth', Qpg)
        print(f'certg|{kk}+p{r_}', res['sel'][f'certg|{kk}+p{r_}'], flush=True)
save()
# ---- iterated covariance erasure (reported as a NULL control): by Theorem 2 the cross-covariance of
# the already-erased representation is zero, so rounds after the first add only high-variance directions ----
Qacc = torch.zeros(d, 0, device=dev); Hcur = Xc.clone()
for rnd in range(6):
    Sxy_cur = (Hcur.T @ Yc / len(tr)).float()
    Qr_ = orth(Sxy_cur)
    if Qacc.shape[1]: Qr_ = Qr_ - Qacc @ (Qacc.T @ Qr_); Qr_ = orth(Qr_)
    if Qr_.shape[1] == 0: break
    Qacc = torch.cat([Qacc, Qr_], 1)
    Qd_ = Qr_.double(); Hcur = Hcur - (Hcur @ Qd_) @ Qd_.T
    res['dense'][f'inlpcov|{Qacc.shape[1]}'] = full_eval('orth', Qacc)
    print(f'inlpcov|{Qacc.shape[1]}', res['dense'][f'inlpcov|{Qacc.shape[1]}'], flush=True)
    save()
# ridge path of dense targets: alpha large recovers the covariance subspace, alpha small the readout
for al in [30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003]:
    Qa = orth(ridge(Sxy, al).float())
    res['dense'][f'ridge|{al}'] = full_eval('orth', Qa)
    print(f'ridge|{al}', res['dense'][f'ridge|{al}'], flush=True)
save()
# large sparse supports with rank-restricted erasure: collateral is set by the rank, not by k
for kk in [50, 100]:
    Sb = timed(f'cert|{kk}', lambda kk=kk: greedy(Tcov, W, kk))
    Qs = orth(W[:, Sb]); Qp = orth(Qs @ (Qs.T @ Sxy.float()))
    rb = full_eval('orth', Qp); rb['eta_eucl'] = energy(Tcov, W, Sb); rb['secs'] = res['time'].get(f'cert|{kk}')
    res['sel'][f'cert|{kk}+proj'] = rb; print(f'cert|{kk}+proj', rb, flush=True)
save()
for key, M_ in [('cov', Sxy), ('beta', beta), ('both', torch.cat([Sxy / Sxy.norm(), beta / beta.norm()], 1))]:
    Q = orth(M_); res['dense'][key] = full_eval('orth', Q)
    res['dense'][key + '+leace'] = full_eval('leace', leace_full(M_)) if key != 'both' else full_eval('leace', leace_coords(Q, Sxy))
    print('dense', key, res['dense'][key], flush=True)
def das(k, steps=800):
    A = torch.nn.Parameter(torch.randn(d, k, device=dev) * 0.01); opt = torch.optim.Adam([A], lr=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-4); rng = np.random.RandomState(k)
    for s_ in range(steps):
        b = rng.choice(tr, 16); src_ = rng.choice(tr, 16); Q, _ = torch.linalg.qr(A); hs = H[src_]
        def iv(h, Q=Q, hs=hs):
            h = h.clone(); cur = h[:, -1].float(); h[:, -1] = (cur + ((hs - cur) @ Q) @ Q.T).to(h.dtype); return h
        lg = fwd([P_mmlu[j] for j in b], iv, grad=True, cand=CAND[b])
        opt.zero_grad(); Fn.cross_entropy(lg, pred[src_].to(dev)).backward(); opt.step(); sch.step()
    with torch.no_grad(): Q, _ = torch.linalg.qr(A)
    return Q.detach()
for k in [3, 4, 16]:
    t = time.time(); Q = das(k); res['time'][f'das|{k}'] = time.time() - t
    res['dense'][f'das|{k}'] = full_eval('orth', Q); res['dense'][f'das|{k}']['secs'] = time.time() - t
    res['dense'][f'das|{k}']['cos_cov'] = torch.linalg.svdvals(Q.T @ orth(Sxy)).cpu().tolist()
    print('das', k, res['dense'][f'das|{k}'], flush=True); save()
res['chance'] = 1.0 / C; save()
