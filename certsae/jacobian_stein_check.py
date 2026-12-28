# Measures the mean Jacobian of the answer logits with respect to the last-token activation, tests the
# Stein identity col(Sigma_hy) = col(Sigma G^T) by principal cosines (stored under "diag"), and evaluates the
# raw gradient subspace and a Jacobian-read, covariance-write oblique eraser as controls.
# Same arguments as llm_selection_benchmark.py; use a separate --root so results do not collide.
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

# ======================= Jacobian measurement, Stein check and Jacobian-read oblique eraser =======================
res['dense'] = {}; res['diag'] = {}
Tcov = (Sxy / Sxy.norm()).float()
def greedy(T, Wd, k):
    T = T / T.norm(); R = T.clone(); Q = torch.zeros(Wd.shape[0], 0, device=dev); Sel = []
    for _ in range(k):
        Rw = Wd - Q @ (Q.T @ Wd); nr = (Rw ** 2).sum(0); sc = ((R.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Rw[:, i] / nr[i].sqrt(); Q = torch.cat([Q, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return Sel
S3 = orth(Sxy)
# mean Jacobian of the candidate logits with respect to the last-token activation, by backpropagation over 512 training prompts
Gsum = torch.zeros(C, d, dtype=torch.float64, device=dev); ng = 0
subg = tr[:512]
for i in range(0, len(subg), 8):
    b = subg[i:i + 8]; dlt = torch.zeros(len(b), d, device=dev, requires_grad=True)
    def addg(h, dlt=dlt): h = h.clone(); h[:, -1] = h[:, -1] + dlt.to(h.dtype); return h
    lgg = fwd([P_mmlu[j] for j in b], addg, grad=True, cand=CAND[b])
    for j in range(C):
        gj, = torch.autograd.grad(lgg[:, j].sum(), dlt, retain_graph=(j < C - 1))
        Gsum[j] += gj.double().sum(0)
    ng += len(b)
Gc = ((Gsum / ng) - (Gsum / ng).mean(0)).float()
print('jacobian done', f'{time.time()-t0:.0f}s', flush=True)
def obl(Sw, R):
    M_ = R.double() @ Sw.double()
    return (Sw.double() @ torch.linalg.pinv(M_, rcond=1e-3) @ R.double()).float()
S_st = orth((Sig @ Gc.double().T).float())
# Stein check: principal cosines of col(Sigma_hy) with col(Sigma G^T) (cos_S_SigG) and with the raw gradient subspace (cos_S_G)
res['diag']['sv_GS'] = torch.linalg.svdvals(Gc.double() @ S3.double()).cpu().tolist()
res['diag']['cos_S_SigG'] = torch.linalg.svdvals(S3.T @ S_st).cpu().tolist()
res['diag']['cos_S_G'] = torch.linalg.svdvals(S3.T @ orth(Gc.T)).cpu().tolist()
print('diag', res['diag'], flush=True)
zero_mu = torch.zeros(d, device=dev)
@torch.no_grad()
def swap_lin(A):
    out = []
    for i in range(0, len(Pte), a.bs):
        hs = Hte[src[i:i + a.bs]]
        def sw(h, hs=hs): h = h.clone(); cur = h[:, -1].float(); h[:, -1] = (cur + (hs - cur) @ A.T).to(h.dtype); return h
        out.append(fwd(Pte[i:i + a.bs], sw, cand=Cte[i:i + a.bs]).argmax(-1).cpu())
    ps = torch.cat(out); cs = clean[src]; dfr = cs != clean
    return float((ps[dfr] == cs[dfr]).float().mean()) if dfr.any() else float('nan')
@torch.no_grad()
def steer_lin(A):
    tgt = (clean + 1) % C; outp = []
    for i in range(0, len(Pte), a.bs):
        cl = clean[i:i + a.bs]; tt = tgt[i:i + a.bs]; v = (MUc[tt] - MUc[cl]).to(dev); vn = v.norm(dim=1, keepdim=True)
        vp = v @ A.T; vp = vp / vp.norm(dim=1, keepdim=True).clamp_min(1e-8) * vn
        def st(h, vp=vp): h = h.clone(); h[:, -1] = (h[:, -1].float() + vp).to(h.dtype); return h
        outp.append(fwd(Pte[i:i + a.bs], st, cand=Cte[i:i + a.bs]).argmax(-1).cpu())
    return float((torch.cat(outp) == tgt).float().mean())
def lin_eval(A, mu_):
    r = causal(erase_fn('leace', (A, mu_, None)))
    r['swap'] = swap_lin(A); r['steer'] = steer_lin(A)
    r['varrem'] = float(torch.trace(A.double() @ Sig @ A.double().T) / ev.max())
    return r
res['dense']['cov'] = full_eval('orth', S3); print('cov', res['dense']['cov'], flush=True); save()
OPS = [('obl0', obl(S3, Gc), zero_mu), ('oblm', obl(S3, Gc), mu.float()), ('stein0', obl(S_st, Gc), zero_mu), ('leace0', leace_full(Sxy)[0], zero_mu)]
for nm, A_, m_ in OPS:
    res['dense'][nm] = lin_eval(A_, m_); print(nm, res['dense'][nm], flush=True); save()
res['dense']['gorth'] = full_eval('orth', orth(Gc.T)); print('gorth', res['dense']['gorth'], flush=True); save()
Sk = greedy(Tcov, W, 20); Qs = orth(W[:, Sk]); Sw = orth(Qs @ (Qs.T @ Sxy.float()))
res['dense']['cert20_proj'] = full_eval('orth', Sw); print('cert20_proj', res['dense']['cert20_proj'], flush=True)
res['dense']['cert20_obl0'] = lin_eval(obl(Sw, Gc), zero_mu); print('cert20_obl0', res['dense']['cert20_obl0'], flush=True)
res['chance'] = 1.0 / C; save(); print('ALLDONE', flush=True)
