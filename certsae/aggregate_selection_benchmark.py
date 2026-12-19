"""Aggregate the selection benchmark: per-cell means over folds, Pareto frontier of effect against
collateral damage, and a verdict on whether any proposed rule dominates every baseline."""
import json, glob, os, sys, collections
import numpy as np
R = sys.argv[1] if len(sys.argv) > 1 else './results'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'selection_summary.txt'
OURS = ('cert', 'certsig', 'certr30', 'certr100')
G = collections.defaultdict(list)
for f in sorted(glob.glob(R + '/llm_sel/*.json')):
    r = json.load(open(f)); G[r['cell']].append(r)
out = []
def agg(rs, sec, key, field):
    v = [r[sec][key].get(field) for r in rs if key in r[sec] and r[sec][key].get(field) is not None]
    v = [x for x in v if not (isinstance(x, float) and np.isnan(x))]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float('nan'), 0.0, 0)
for cell, rs in sorted(G.items()):
    ch = rs[0]['chance']; out.append(f'\n=== {cell}  folds={len(rs)}  chance={ch:.3f} ===')
    rows = []
    for sec in ('dense', 'sel'):
        keys = []
        for r in rs:
            for k in r.get(sec, {}):
                if k not in keys: keys.append(k)
        for k in keys:
            d = {f: agg(rs, sec, k, f)[0] for f in ('flip', 'acc', 'swap', 'steer', 'kl', 'dmargin', 'eta_sigma', 'secs', 'dim')}
            d['sd_flip'] = agg(rs, sec, k, 'flip')[1]; d['dch'] = abs(d['acc'] - ch)
            d['name'] = ('DENSE ' + k) if sec == 'dense' else k
            d['ours'] = any(d['name'].split('|')[0] == o for o in OURS)
            rows.append(d)
    rows.sort(key=lambda d: -(0 if np.isnan(d['dmargin']) else d['dmargin']))
    out.append(f"{'method':24s} {'dim':>4s} {'flip':>12s} {'|acc-ch|':>8s} {'swap':>6s} {'steer':>6s} {'collKL':>8s} {'dmargin':>8s} {'eta':>6s} {'train_s':>7s}")
    for d in rows:
        out.append(f"{d['name']:24s} {d['dim']:4.0f} {d['flip']:7.3f}+-{d['sd_flip']:.3f} {d['dch']:8.3f} {d['swap']:6.3f} {d['steer']:6.3f} {d['kl']:8.4f} {d['dmargin']:8.2f} {d['eta_sigma']:6.3f} {d['secs']:7.0f}")
    # Pareto frontier: maximise effect, minimise collateral. Effect = margin drop (flip saturates at the
    # independence floor, so it cannot separate strong methods).
    for eff in ('dmargin', 'swap'):
        cand = [d for d in rows if not np.isnan(d[eff]) and not np.isnan(d['kl'])]
        front = [d for d in cand if not any((e[eff] >= d[eff] + 1e-9 and e['kl'] <= d['kl'] - 1e-9) or
                                            (e[eff] >= d[eff] - 1e-9 and e['kl'] <= d['kl'] + 1e-9 and (e[eff] > d[eff] or e['kl'] < d['kl'])) for e in cand if e is not d)]
        front.sort(key=lambda d: -d[eff])
        out.append(f'  PARETO on ({eff} high, collKL low): ' + ', '.join(f"{d['name']}[{d[eff]:.2f},{d['kl']:.4f}]" for d in front))
    # sparse-only comparison at matched budget
    for k in (5, 20):
        cand = [d for d in rows if d['name'].endswith(f'|{k}') and not np.isnan(d['dmargin'])]
        if not cand: continue
        front = [d for d in cand if not any(e['dmargin'] >= d['dmargin'] and e['kl'] <= d['kl'] and (e['dmargin'] > d['dmargin'] or e['kl'] < d['kl']) for e in cand if e is not d)]
        front.sort(key=lambda d: -d['dmargin'])
        ours_on = [d['name'] for d in front if d['ours']]
        out.append(f"  k={k} sparse frontier: " + ', '.join(f"{d['name']}[{d['dmargin']:.2f},{d['kl']:.4f}]" for d in front))
        out.append(f"  k={k} ours on frontier: {ours_on if ours_on else 'NONE'}")
open(OUT, 'w').write('\n'.join(out)); print('\n'.join(out[:60])); print('...\nwrote', OUT, len(out), 'lines')
