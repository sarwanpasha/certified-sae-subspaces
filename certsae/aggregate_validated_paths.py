import json, os, glob, re, sys, numpy as np
# usage: python aggregate_validated_paths.py <llm results root> [<protein results root>]
R = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('CERTSAE_ROOT', './outputs')
RP = sys.argv[2] if len(sys.argv) > 2 else R
def se(x): return np.std(x, ddof=1) / len(x) ** .5 if len(x) > 1 else 0
ST = [100, 200, 400, 800]
def pick(M, keys, rule):
    # choose a checkpoint using validation numbers only
    if rule == 'swap':
        best = max(M[k]['v_swap'] if M[k]['v_swap'] == M[k]['v_swap'] else -1 for k in keys)
        return next(k for k in keys if (M[k]['v_swap'] if M[k]['v_swap'] == M[k]['v_swap'] else -1) >= best - 1e-9)
    if rule == 'swap02':   # fewest steps within 0.02 of the best validation interchange rate
        best = max(M[k]['v_swap'] if M[k]['v_swap'] == M[k]['v_swap'] else -1 for k in keys)
        return next(k for k in keys if (M[k]['v_swap'] if M[k]['v_swap'] == M[k]['v_swap'] else -1) >= best - 0.02)
    if rule == 'dm':       # best validation margin drop among checkpoints within 0.02 of the best validation interchange rate
        best = max(M[k]['v_swap'] if M[k]['v_swap'] == M[k]['v_swap'] else -1 for k in keys)
        ok = [k for k in keys if (M[k]['v_swap'] if M[k]['v_swap'] == M[k]['v_swap'] else -1) >= best - 0.02]
        return max(ok, key=lambda k: M[k]['v_dmargin'])
def steps(k): return 0 if '|' not in k else int(k.split('|')[1])
def rep(name, runs):
    need = ['cov'] + ['cov|%d' % s for s in ST] + ['rand|%d' % s for s in ST]
    runs = [r for r in runs if all(k in r for k in need)]
    if not runs: print(name, 'n=0'); return
    out = [name, 'n=%d' % len(runs)]
    for m in need + ['ridge|30.0', 'ridge|3.0', 'ridge|0.3']:
        out.append('%s %.3f/%.4f/%.2f' % (m, np.mean([r[m]['dmargin'] for r in runs]), np.mean([r[m]['kl'] for r in runs]), np.nanmean([r[m]['swap'] for r in runs])))
    print(' | '.join(out))
    wk = ['cov'] + ['cov|%d' % s for s in ST]; rk = ['rand|%d' % s for s in ST]
    for rule in ['swap', 'swap02', 'dm']:
        o = ['  ' + rule]
        sw = [pick(r, wk, rule) for r in runs]; sr = [pick(r, rk, rule) for r in runs]
        for lab, ref in [('w-r', sr), ('w-r800', ['rand|800'] * len(runs))]:
            dd = [r[a]['dmargin'] - r[b]['dmargin'] for r, a, b in zip(runs, sw, ref)]; dk = [r[a]['kl'] - r[b]['kl'] for r, a, b in zip(runs, sw, ref)]
            ds = [r[a]['swap'] - r[b]['swap'] for r, a, b in zip(runs, sw, ref)]
            o.append('%s dm %+.3f(%.3f) kl %+.4f(%.4f) sw %+.3f(%.3f)' % (lab, np.mean(dd), se(dd), np.mean(dk), se(dk), np.nanmean(ds), se(ds)))
        o.append('steps w %.0f r %.0f' % (np.mean([steps(k) for k in sw]), np.mean([steps(k) for k in sr])))
        o.append('w %.3f/%.4f/%.2f r %.3f/%.4f/%.2f' % (np.mean([r[a]['dmargin'] for r, a in zip(runs, sw)]), np.mean([r[a]['kl'] for r, a in zip(runs, sw)]), np.nanmean([r[a]['swap'] for r, a in zip(runs, sw)]),
                                                 np.mean([r[a]['dmargin'] for r, a in zip(runs, sr)]), np.mean([r[a]['kl'] for r, a in zip(runs, sr)]), np.nanmean([r[a]['swap'] for r, a in zip(runs, sr)])))
        print(' | '.join(o))
G = {}
for p in sorted(glob.glob(R + '/results/llm_sel/sel_*.json')):
    m = re.match(r'sel_(\w+?)_(gemma|goodfire|llamascope|qwen)_L(\d+)_f(\d)', os.path.basename(p)); J = json.load(open(p))
    if 'chance' not in J: continue
    G.setdefault('%s %s L%s r%s' % (m.group(1), m.group(2), m.group(3), J.get('rank')), []).append(J['dense'])
for k in G: rep(k, G[k])
P = {}
for p in sorted(glob.glob(RP + '/results/prot_path/L*_f*.json')):
    J = json.load(open(p))
    if not J.get('done'): continue
    P.setdefault('prot L%d r%s' % (J['layer'], J['rank']), []).append(J['methods'])
for k in P: rep(k, P[k])
