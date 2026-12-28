import json, os, glob, re, sys, numpy as np
# usage: python aggregate_generalization.py <llm results root> [<protein results root>]
R = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('CERTSAE_ROOT', './outputs')
RP = sys.argv[2] if len(sys.argv) > 2 else R
def se(x): return np.std(x, ddof=1) / len(x) ** .5 if len(x) > 1 else 0
def rep(name, runs, key):
    # runs: list of method dicts per fold
    runs = [r for r in runs if all(k in r for k in ('cov', 'das_ci', 'das', 'das_ri800', 'das16'))]
    if not runs: print(name, 'n=0'); return
    out = [name, 'n=%d' % len(runs)]
    for m in ['cov', 'das_ci', 'das', 'das_ri800', 'das16'] + [x for x in ('readout', 'gauss') if x in runs[0]]:
        out.append('%s %.3f/%.4f/%.2f/%.2f' % (m, np.mean([r[m]['dmargin'] for r in runs]), np.mean([r[m]['kl'] for r in runs]),
                                               np.nanmean([r[m].get('swap', np.nan) for r in runs]), np.mean([r[m]['flip'] for r in runs])))
    for ref in ['das', 'das_ri800', 'das16', 'cov']:
        dd = [r['das_ci']['dmargin'] - r[ref]['dmargin'] for r in runs]; dk = [r['das_ci']['kl'] - r[ref]['kl'] for r in runs]
        out.append('ci-%s %+.3f(%.3f) %+.4f(%.4f)' % (ref, np.mean(dd), se(dd), np.mean(dk), se(dk)))
    dd = [r['cov']['dmargin'] - r['das']['dmargin'] for r in runs]; dk = [r['cov']['kl'] - r['das']['kl'] for r in runs]
    out.append('cov-das %+.3f(%.3f) %+.4f(%.4f)' % (np.mean(dd), se(dd), np.mean(dk), se(dk)))
    out.append('cosci %.2f' % np.mean([np.mean(r['das_ci']['cos_cov']) for r in runs]))
    print(' | '.join(out))
G = {}
for p in sorted(glob.glob(R + '/results/llm_sel/sel_*.json')):
    m = re.match(r'sel_(\w+?)_(gemma|goodfire|llamascope|qwen)_L(\d+)_f(\d)', os.path.basename(p)); J = json.load(open(p))
    if 'chance' not in J: continue
    G.setdefault('%s %s L%s r%s' % (m.group(1), m.group(2), m.group(3), J.get('rank')), []).append(J['dense'])
for k in G: rep(k, G[k], 'dense')
P = {}
for p in sorted(glob.glob(RP + '/results/prot_das/L*_f*.json')):
    J = json.load(open(p))
    if not J.get('done'): continue
    P.setdefault('prot L%d r%s acc%.2f' % (J['layer'], J['rank'], J['clean_acc']), []).append(J['methods'])
for k in P: rep(k, P[k], 'methods')
