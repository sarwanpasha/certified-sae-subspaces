"""Functional-site dataset for ESM-2: reviewed Swiss-Prot proteins with 3D structure and binding/active-site annotations.
Per protein we mask one annotated site residue and one non-site residue, and store hidden states at several layers."""
import os, re, gzip, random, argparse, urllib.request
import numpy as np, torch
from transformers import AutoTokenizer, EsmForMaskedLM
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.environ.get('CERTSAE_ROOT', './outputs'))
ap.add_argument('--nprot', type=int, default=4000); ap.add_argument('--bs', type=int, default=16)
a = ap.parse_args(); OUT = f'{a.root}/data/esm2_sites'; os.makedirs(OUT, exist_ok=True)
AA = 'ACDEFGHIKLMNPQRSTVWY'; GROUPS = ['AVILM', 'FWY', 'STNQ', 'KRH', 'DE', 'GPC']; g_of = {c: i for i, g in enumerate(GROUPS) for c in g}
LAYERS = [9, 18, 24, 30]
tsv = f'{OUT}/uniprot_func.tsv.gz'
if not os.path.exists(tsv):
    url = ('https://rest.uniprot.org/uniprotkb/stream?query=%28reviewed%3Atrue%29%20AND%20%28structure_3d%3Atrue%29%20AND%20%28length%3A%5B60%20TO%20400%5D%29'
           '&fields=accession%2Csequence%2Cft_binding%2Cft_act_site%2Cft_helix%2Cft_strand&format=tsv&compressed=true')
    urllib.request.urlretrieve(url, tsv + '.tmp'); os.rename(tsv + '.tmp', tsv)
rows = []
with gzip.open(tsv, 'rt') as fh:
    next(fh)
    for line in fh:
        p = line.rstrip('\n').split('\t')
        if len(p) < 6 or set(p[1]) - set(AA): continue
        acc, seq = p[0], p[1]; sites = {}
        for kind, field in [('binding', p[2]), ('active', p[3])]:
            for chunk in field.split('BINDING' if kind == 'binding' else 'ACT_SITE')[1:]:
                m = re.match(r'\s*(\d+)(?:\.\.(\d+))?', chunk)
                if not m: continue
                lig = re.search(r'/ligand="([^"]+)"', chunk); lig = lig.group(1) if lig else ('catalytic' if kind == 'active' else 'unknown')
                s, e = int(m.group(1)), int(m.group(2) or m.group(1))
                for r in range(s, min(e, len(seq)) + 1): sites[r - 1] = (kind, lig)
        ss = np.zeros(len(seq), dtype=np.int64)
        for s, e in re.findall(r'HELIX (\d+)\.\.(\d+)', p[4]): ss[int(s) - 1:int(e)] = 1
        for s, e in re.findall(r'STRAND (\d+)\.\.(\d+)', p[5]): ss[int(s) - 1:int(e)] = 2
        if sites: rows.append((acc, seq, sites, ss))
print('proteins with sites', len(rows), flush=True)
rng = random.Random(0); rng.shuffle(rows); rows = rows[:a.nprot]; S = []
for pi, (acc, seq, sites, ss) in enumerate(rows):
    cand = [r for r in sites if 3 <= r < len(seq) - 3]
    non = [r for r in range(3, len(seq) - 3) if r not in sites and all(abs(r - q) > 3 for q in sites)]
    if not cand or not non: continue
    for r, site in [(rng.choice(cand), 1), (rng.choice(non), 0)]:
        kind, lig = sites.get(r, ('none', 'none'))
        S.append(dict(prot=pi, acc=acc, seq=seq, pos=r, site=site, kind=kind, ligand=lig, aa=seq[r], gold=g_of[seq[r]], ss=int(ss[r])))
print('samples', len(S), flush=True)
dev = 'cuda'; tok = AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D')
model = EsmForMaskedLM.from_pretrained('facebook/esm2_t33_650M_UR50D').to(dev).eval()
aa_ids = torch.tensor(tok.convert_tokens_to_ids(list(AA)), device=dev); grp = torch.tensor([g_of[c] for c in AA], device=dev)
Hm = {L: [] for L in LAYERS}; Hb = {L: [] for L in LAYERS}; LG = []; brng = np.random.RandomState(1)
with torch.no_grad():
    for i in range(0, len(S), a.bs):
        B = S[i:i + a.bs]; enc = tok([s['seq'] for s in B], return_tensors='pt', padding=True).to(dev); ids = enc['input_ids'].clone()
        ar = torch.arange(len(B), device=dev); mp = torch.tensor([s['pos'] + 1 for s in B], device=dev)
        bp = torch.tensor([1 + next(q for q in iter(lambda: brng.randint(0, len(s['seq'])), None) if q != s['pos']) for s in B], device=dev)
        ids[ar, mp] = tok.mask_token_id
        out = model(input_ids=ids, attention_mask=enc['attention_mask'], output_hidden_states=True)
        for L in LAYERS: Hm[L].append(out.hidden_states[L][ar, mp].half().cpu()); Hb[L].append(out.hidden_states[L][ar, bp].half().cpu())
        LG.append(out.logits[ar, mp][:, aa_ids].float().cpu())
lg = torch.cat(LG); pred = torch.zeros(len(lg), 6).index_add_(1, grp.cpu(), lg.softmax(-1)).argmax(1)
nprot = max(s['prot'] for s in S) + 1; perm = np.random.RandomState(0).permutation(nprot); fp = np.zeros(nprot, dtype=np.int64); fp[perm] = np.arange(nprot) % 5
torch.save(dict(H={L: torch.cat(Hm[L]) for L in LAYERS}, Hbase={L: torch.cat(Hb[L]) for L in LAYERS}, logits20=lg, pred=pred,
                gold=torch.tensor([s['gold'] for s in S]), site=torch.tensor([s['site'] for s in S]), ss=torch.tensor([s['ss'] for s in S]),
                fold=torch.tensor(fp[[s['prot'] for s in S]]), seqs=[s['seq'] for s in S], pos=[s['pos'] for s in S], aa=[s['aa'] for s in S],
                kind=[s['kind'] for s in S], ligand=[s['ligand'] for s in S], acc=[s['acc'] for s in S], groups=GROUPS, layers=LAYERS), f'{OUT}/data.pt')
print('saved; clean group acc', float((pred == torch.tensor([s['gold'] for s in S])).float().mean()))
