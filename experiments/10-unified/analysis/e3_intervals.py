"""E3 pilot: paired group-bootstrap intervals (2,000 resamples of problem groups, assessment half of U2's
group-disjoint split) for AURC differences between cross-scoring, own probability, self-consistency and P(True).

    python experiments/10-unified/analysis/e3_intervals.py   # writes experiments/10-unified/results/e3_pilot_intervals.json
"""
import argparse
import json, sys, numpy as np
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from slm_decomposition import unified_metrics as M
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=Path('experiments/10-unified/results/e3_pilot_intervals.json'))
args = parser.parse_args()
U = Path('runs/v100/u2-v100-eval-1/out')
_, items = M.load_run(U/'full', U/'panels/inputs.json.gz', U/'panels/references.json.gz')
out = {}
for task in ['quantity','kinship','rules','calculator','hops']:
    samples = {r['id']: r for r in json.load(open(f'runs/v100/e3-u1-{task}-pilot-1/out/uncertainty/samples.json'))}
    rows = [r for r in items if r['task'] == task]
    for r in rows:
        r['scores']['self_consistency'] = (samples[r['id']]['agreement'], None)
        r['scores']['p_true'] = (samples[r['id']]['p_true'], None)
    _, test = M.dev_split(rows)
    groups = defaultdict(list)
    for r in test: groups[r['group']].append(r)
    keys = list(groups)
    rng = np.random.default_rng(17)
    pairs = [('cross','self_consistency'), ('combined','self_consistency'), ('own','self_consistency'), ('cross','own'), ('cross','p_true'), ('combined','final'), ('combined','own'), ('own','final'), ('cross','final')]
    point = {m: M.aurc(test, m) for m in ('own','cross','combined','self_consistency','p_true','final')}
    boots = defaultdict(list)
    for _ in range(2000):
        pick = rng.integers(0, len(keys), len(keys))
        sample = [r for i in pick for r in groups[keys[i]]]
        a = {m: M.aurc(sample, m) for m in ('own','cross','combined','self_consistency','p_true','final')}
        for x, y in pairs: boots[(x, y)].append(a[x] - a[y])
    out[task] = {'n': len(test), 'groups': len(keys), 'aurc': point,
                 'diff': {f'{x}-{y}': [point[x]-point[y], *np.percentile(boots[(x,y)], [2.5, 97.5]).tolist()] for x, y in pairs}}
    print(task, len(test), {k: round(v,3) for k,v in point.items()})
    for k, v in out[task]['diff'].items(): print('   ', k, [round(z,3) for z in v])
with args.output.open('w') as f:
    json.dump(out, f, indent=1)
