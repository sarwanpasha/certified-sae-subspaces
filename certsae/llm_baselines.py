"""LLM baselines on one (model, SAE layer, fold): DAS, attribution patching (AtP) over SAE latents,
and the paper's own selectors, all evaluated with identical causal metrics.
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
a = ap.parse_args(); t0 = time.time(); dev = 'cuda'
CELLS = dict(gemma_L40=('google/gemma-2-9b-it', 'gemma', 40), llamascope_L25=('meta-llama/Llama-3.1-8B-Instruct', 'llamascope', 25),
             goodfire_L19=('meta-llama/Llama-3.1-8B-Instruct', 'goodfire', 19), qwen_L27=('Qwen/Qwen2.5-7B-Instruct', 'qwen', 27))
MODEL, FAM, L = CELLS[a.cell]
OUTF = f'{a.root}/results/llm_baselines/{a.cell}_f{a.fold}.json'; os.makedirs(os.path.dirname(OUTF), exist_ok=True)
if os.path.exists(OUTF): print('done already'); sys.exit(0)
torch.manual_seed(a.fold); np.random.seed(a.fold); random.seed(a.fold)
# ---------------- SAE (decoder rows unit-normalised; raw norms kept for attribution) ----------------
def load_sae():
    if FAM == 'gemma':
        repo = 'google/gemma-scope-9b-pt-res'; c = []
        for f in list_repo_files(repo):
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
letters = [tok.encode(' ' + c, add_special_tokens=False)[-1] for c in 'ABCD']
def mmlu_prompt(ex):
    q = ex['question'].strip() + '\n' + '\n'.join(f'{"ABCD"[i]}. {c}' for i, c in enumerate(ex['choices'])); return q + '\nAnswer:'
ds = load_dataset('cais/mmlu', 'all', split='test'); idx = list(range(len(ds))); random.Random(0).shuffle(idx); idx = idx[:2000]
P_mmlu = [mmlu_prompt(ds[i]) for i in idx]; gold = torch.tensor([ds[i]['answer'] for i in idx])
al = load_dataset('tatsu-lab/alpaca', split='train'); aidx = list(range(len(al))); random.Random(0).shuffle(aidx)
P_alp = [al[i]['instruction'] + ('\n' + al[i]['input'] if al[i]['input'] else '') for i in aidx[:1000]]
perm = np.random.RandomState(0).permutation(2000); fold = np.zeros(2000, dtype=int); fold[perm] = np.arange(2000) % 5
tr, te = np.where(fold != a.fold)[0], np.where(fold == a.fold)[0]
block = model.model.layers[L]; HOOK = {'f': None}
def hook(mod, inp, out):
    if HOOK['f'] is None: return out
    h = out[0] if isinstance(out, tuple) else out; h2 = HOOK['f'](h)
    return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
block.register_forward_hook(hook)
def fwd(prompts, fn=None, grad=False, full=False):
    enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=1024).to(dev)
    HOOK['f'] = fn
    try:
        with torch.set_grad_enabled(grad):
            lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
    finally: HOOK['f'] = None
    return lg if full else lg[:, letters]
@torch.no_grad()
def collect(prompts):
    Hs, Pr = [], []
    def cap(h): Hs.append(h[:, -1].float().clone()); return h
    for i in range(0, len(prompts), a.bs):
        Pr.append(fwd(prompts[i:i + a.bs], cap).argmax(-1).cpu())
    return torch.cat(Hs), torch.cat(Pr)
H, pred = collect(P_mmlu); Hb, _ = collect(P_alp)
print('clean acc', (pred == gold).float().mean().item(), f'{time.time()-t0:.0f}s', flush=True)
# ---------------- selections on the training fold ----------------
def orth(M):
    U, Sv, _ = torch.linalg.svd(M.double(), full_matrices=False); return U[:, Sv > Sv[0] * 1e-6].float()
Xtr = H[tr].double(); mu = Xtr.mean(0); Xc = Xtr - mu; Y = Fn.one_hot(pred[tr], 4).double().to(dev); Yc = Y - Y.mean(0)
Sig = Xc.T @ Xc / len(tr); Sxy = Xc.T @ Yc / len(tr)
beta = torch.linalg.solve(Sig + 1e-2 * torch.trace(Sig) / d * torch.eye(d, dtype=Sig.dtype, device=dev), Sxy)
def somp(T, k):
    T = (T / T.norm()).float(); R = T.clone(); Q = torch.zeros(d, 0, device=dev); Sel = []
    for _ in range(k):
        Rw = W - Q @ (Q.T @ W); nr = (Rw ** 2).sum(0); sc = ((R.T @ Rw) ** 2).sum(0) / nr.clamp_min(1e-10); sc[nr < 1e-8] = -1
        if Sel: sc[Sel] = -1
        i = int(sc.argmax()); Sel.append(i); q = Rw[:, i] / nr[i].sqrt(); Q = torch.cat([Q, q[:, None]], 1); R = R - q[:, None] @ (q[None] @ R)
    return Sel
Ztr, Zb = encode(H[tr]), encode(Hb)
md = (Ztr.mean(0) - Zb.mean(0)).abs()
# attribution patching over SAE latents: score_i = E | (zbar_i - z_i) * ||d_i|| * <grad_h m, w_i> |
zbar = Ztr.mean(0); score = torch.zeros(m, device=dev); sub = tr[:512]
for i in range(0, len(sub), 8):
    b = sub[i:i + 8]; delta = torch.zeros(len(b), d, device=dev, requires_grad=True)
    def addd(h, delta=delta): h = h.clone(); h[:, -1] = h[:, -1] + delta.to(h.dtype); return h
    lg = fwd([P_mmlu[j] for j in b], addd, grad=True); y = pred[b].to(dev)
    (lg.log_softmax(-1)[torch.arange(len(b)), y]).sum().backward()
    g = delta.grad.float(); z = encode(H[b])
    score += ((zbar - z) * dnorm * (g @ W)).abs().sum(0)
atp = score.argsort(descending=True)
sub_ = {'dense_beta|0': orth(beta), 'dense_cov|0': orth(Sxy)}
oc = somp(Sxy, 50)
for k in [5, 20, 50]:
    sub_[f'md_task|{k}'] = orth(W[:, md.argsort(descending=True)[:k]]); sub_[f'atp|{k}'] = orth(W[:, atp[:k]])
    sub_[f'somp_cov|{k}'] = orth(W[:, oc[:k]]); sub_[f'rand_atom|{k}'] = orth(W[:, torch.randperm(m)[:k]])
print('selections done', f'{time.time()-t0:.0f}s', flush=True)
# ---------------- DAS: learn an orthonormal k-dim subspace by interchange-intervention training ----------------
def das(k, steps):
    A = torch.nn.Parameter(torch.randn(d, k, device=dev) * 0.01); opt = torch.optim.Adam([A], lr=5e-3)
    rng = np.random.RandomState(k)
    for s in range(steps):
        b = rng.choice(tr, 8); src = rng.choice(tr, 8)
        Q, _ = torch.linalg.qr(A); hs = H[src]
        def iv(h, Q=Q, hs=hs):
            h = h.clone(); cur = h[:, -1].float(); h[:, -1] = (cur + ((hs - cur) @ Q) @ Q.T).to(h.dtype); return h
        lg = fwd([P_mmlu[j] for j in b], iv, grad=True)
        loss = Fn.cross_entropy(lg, pred[src].to(dev)); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): Q, _ = torch.linalg.qr(A)
    return Q.detach()
for k in [1, 4, 16]: sub_[f'das|{k}'] = das(k, a.das_steps); print('das', k, f'{time.time()-t0:.0f}s', flush=True)
# ---------------- causal evaluation on the test fold ----------------
Pte = [P_mmlu[j] for j in te]; Hte = H[te]; src = np.roll(np.arange(len(te)), 7)
@torch.no_grad()
def letters_pred(fn):
    return torch.cat([fwd(Pte[i:i + a.bs], fn).argmax(-1).cpu() for i in range(0, len(Pte), a.bs)])
@torch.no_grad()
def alp_logp(fn):
    return torch.cat([fwd(P_alp[i:i + a.bs], fn, full=True).log_softmax(-1).cpu() for i in range(0, 200, a.bs)])
clean = letters_pred(None); clean_alp = alp_logp(None)
res = dict(cell=a.cell, model=MODEL, layer=L, fold=a.fold, n_test=len(te), clean_acc=float((clean == gold[te]).float().mean()), methods={})
for key, Q in sub_.items():
    Q = Q.float()
    abl = lambda h, Q=Q: (h.float() - (h.float() @ Q) @ Q.T).to(h.dtype)
    pr = letters_pred(abl); kl = float((clean_alp.exp() * (clean_alp - alp_logp(abl))).sum(-1).mean())
    out = []
    for i in range(0, len(Pte), a.bs):
        hs = Hte[src[i:i + a.bs]]
        def sw(h, hs=hs, Q=Q):
            h = h.clone(); cur = h[:, -1].float(); h[:, -1] = (cur + ((hs - cur) @ Q) @ Q.T).to(h.dtype); return h
        out.append(fwd(Pte[i:i + a.bs], sw).argmax(-1).cpu())
    ps = torch.cat(out); cs = clean[src]; diff = cs != clean
    res['methods'][key] = dict(dim=int(Q.shape[1]), flip=float((pr != clean).float().mean()), acc=float((pr == gold[te]).float().mean()),
                               swap=float((ps[diff] == cs[diff]).float().mean()), kl=kl)
    print(key, res['methods'][key], flush=True)
res['secs'] = time.time() - t0
json.dump(res, open(OUTF + '.tmp', 'w')); os.replace(OUTF + '.tmp', OUTF); print('saved', f'{time.time()-t0:.0f}s')
