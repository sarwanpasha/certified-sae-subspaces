"""Build protein dataset (Swiss-Prot, structure-annotated) and extract ESM-2-650M masked-position hidden states."""
import os, re, io, gzip, json, random, argparse, urllib.request
import numpy as np, torch
from transformers import AutoTokenizer, EsmForMaskedLM
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.environ.get('CERTSAE_ROOT', './outputs'))
ap.add_argument('--nprot', type=int, default=3000); ap.add_argument('--per', type=int, default=2); ap.add_argument('--bs', type=int, default=16)
a = ap.parse_args()
OUT = f'{a.root}/data/esm650'; os.makedirs(OUT, exist_ok=True)
AA = 'ACDEFGHIKLMNPQRSTVWY'
GROUPS = ['AVILM', 'FWY', 'STNQ', 'KRH', 'DE', 'GPC']
g_of = {c: i for i, g in enumerate(GROUPS) for c in g}
LAYERS = [1, 9, 18, 24, 30, 33]
tsv = f'{OUT}/uniprot.tsv.gz'
if not os.path.exists(tsv):
    url = ('https://rest.uniprot.org/uniprotkb/stream?query=%28reviewed%3Atrue%29%20AND%20%28structure_3d%3Atrue%29%20AND%20%28length%3A%5B60%20TO%20400%5D%29'
           '&fields=accession%2Csequence%2Cft_helix%2Cft_strand&format=tsv&compressed=true')
    urllib.request.urlretrieve(url, tsv + '.tmp'); os.rename(tsv + '.tmp', tsv)
rows = []
with gzip.open(tsv, 'rt') as fh:
    next(fh)
    for line in fh:
        p = line.rstrip('\n').split('\t')
        if len(p) < 4: continue
        acc, seq, hel, strd = p[0], p[1], p[2], p[3]
        if set(seq) - set(AA): continue
        H = [(int(s), int(e)) for s, e in re.findall(r'HELIX (\d+)\.\.(\d+)', hel)]
        S = [(int(s), int(e)) for s, e in re.findall(r'STRAND (\d+)\.\.(\d+)', strd)]
        if len(H) + len(S) < 3: continue
        rows.append((acc, seq, H, S))
print('usable proteins', len(rows))
rng = random.Random(0); rng.shuffle(rows); rows = rows[:a.nprot]
samples = []
for pi, (acc, seq, H, S) in enumerate(rows):
    ss = np.zeros(len(seq), dtype=np.int64)  # 0 coil, 1 helix, 2 strand (1-based UniProt coords)
    for s, e in H: ss[s - 1:e] = 1
    for s, e in S: ss[s - 1:e] = 2
    lo = max(5, min(x[0] for x in H + S) - 1); hi = min(len(seq) - 5, max(x[1] for x in H + S))
    if hi - lo < 10: continue
    for r in rng.sample(range(lo, hi), min(a.per, hi - lo)):
        samples.append(dict(prot=pi, acc=acc, seq=seq, pos=r, gold=g_of[seq[r]], ss=int(ss[r]), aa=seq[r]))
print('samples', len(samples))
dev = 'cuda'
tok = AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D')
model = EsmForMaskedLM.from_pretrained('facebook/esm2_t33_650M_UR50D').to(dev).eval()
aa_ids = torch.tensor(tok.convert_tokens_to_ids(list(AA)), device=dev)
grp = torch.tensor([g_of[c] for c in AA], device=dev)
Hm = {L: [] for L in LAYERS}; Hb = {L: [] for L in LAYERS}; logits20 = []; brng = np.random.RandomState(1)
with torch.no_grad():
    for i in range(0, len(samples), a.bs):
        B = samples[i:i + a.bs]
        enc = tok([s['seq'] for s in B], return_tensors='pt', padding=True).to(dev)
        ids = enc['input_ids'].clone()
        mpos = torch.tensor([s['pos'] + 1 for s in B], device=dev)
        bpos = []
        for s in B:
            while True:
                q = brng.randint(0, len(s['seq']))
                if q != s['pos']: break
            bpos.append(q + 1)
        bpos = torch.tensor(bpos, device=dev)
        ar = torch.arange(len(B), device=dev)
        ids[ar, mpos] = tok.mask_token_id
        out = model(input_ids=ids, attention_mask=enc['attention_mask'], output_hidden_states=True)
        for L in LAYERS:
            Hm[L].append(out.hidden_states[L][ar, mpos].half().cpu()); Hb[L].append(out.hidden_states[L][ar, bpos].half().cpu())
        logits20.append(out.logits[ar, mpos][:, aa_ids].float().cpu())
lg = torch.cat(logits20)
pg = torch.zeros(len(lg), len(GROUPS)).index_add_(1, grp.cpu(), lg.softmax(-1))
pred = pg.argmax(1)
gold = torch.tensor([s['gold'] for s in samples])
print('clean group acc', (pred == gold).float().mean().item(), 'aa acc', (lg.argmax(1) == torch.tensor([AA.index(s['aa']) for s in samples])).float().mean().item())
nprot = max(s['prot'] for s in samples) + 1
perm = np.random.RandomState(0).permutation(nprot); fold_of_prot = np.zeros(nprot, dtype=np.int64); fold_of_prot[perm] = np.arange(nprot) % 5
torch.save(dict(H={L: torch.cat(Hm[L]) for L in LAYERS}, Hbase={L: torch.cat(Hb[L]) for L in LAYERS}, logits20=lg, pred=pred, gold=gold,
                ss=torch.tensor([s['ss'] for s in samples]), fold=torch.tensor(fold_of_prot[[s['prot'] for s in samples]]),
                seqs=[s['seq'] for s in samples], pos=[s['pos'] for s in samples], acc=[s['acc'] for s in samples], groups=GROUPS, layers=LAYERS), f'{OUT}/data.pt')
print('saved', f'{OUT}/data.pt')
