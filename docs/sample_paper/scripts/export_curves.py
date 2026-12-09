"""Export risk-coverage curves for the sample paper (development data, E3 pilot on U2's answers).

Same items, split and tie handling as experiments/10-unified/analysis/e3_intervals.py: the assessment half of
U2's group-disjoint split, tied scores averaged, unscored answers ranked last as one block.

    PYTHONPATH=src .venv/bin/python docs/sample_paper/scripts/export_curves.py
    # writes docs/sample_paper/data/risk_coverage.json

    PYTHONPATH=src .venv/bin/python docs/sample_paper/scripts/export_curves.py --final-version
    # the final version, seed 17 (A6000 run e3e5-e2d-a6000-1, all-theory rule), as in
    # experiments/10-unified/analysis/e3_final_version.py; writes docs/sample_paper/data/risk_coverage_final.json
"""
import json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from slm_decomposition import unified_metrics as M

METHODS = ('final', 'own', 'cross', 'combined', 'self_consistency', 'p_true')


def curve(rows, method):
    """Selective risk at each coverage, with tied scores sharing their average error (as in M.aurc)."""
    groups = defaultdict(list)
    for row in rows:
        score = M.score_of(row, method)
        groups[score if row['answered'] and score is not None else -1].append(not row['right'])
    cov, risk, n, errors, total = [], [], 0, 0, len(rows)
    for _, group in sorted(groups.items(), reverse=True):
        avg = sum(group) / len(group)
        for j in range(1, len(group) + 1):
            cov.append((n + j) / total)
            risk.append((errors + j * avg) / (n + j))
        n += len(group)
        errors += sum(group)
    return cov, risk


def main():
    final = '--final-version' in sys.argv[1:]
    if final:
        U = ROOT / 'runs/a6000/e3e5-e2d-a6000-1/out'
        _, items = M.load_run(U / 'full', U / 'panels/inputs.json.gz', U / 'panels/references.json.gz', all_theory=True)
        sample_path = lambda task: U / f'uncertainty-s17/{task}/samples.json'
    else:
        U = ROOT / 'runs/v100/u2-v100-eval-1/out'
        _, items = M.load_run(U / 'full', U / 'panels/inputs.json.gz', U / 'panels/references.json.gz')
        sample_path = lambda task: ROOT / f'runs/v100/e3-u1-{task}-pilot-1/out/uncertainty/samples.json'
    out = {}
    for task in ['quantity', 'kinship', 'rules', 'calculator', 'hops']:
        samples = {r['id']: r for r in json.load(open(sample_path(task)))}
        rows = [r for r in items if r['task'] == task]
        for r in rows:
            r['scores']['self_consistency'] = (samples[r['id']]['agreement'], None)
            r['scores']['p_true'] = (samples[r['id']]['p_true'], None)
        _, test = M.dev_split(rows)
        out[task] = {'n': len(test), 'errors': sum(not r['right'] for r in test),
                     'aurc': {m: M.aurc(test, m) for m in METHODS}, 'curves': {}}
        for m in METHODS:
            cov, risk = curve(test, m)
            step = max(1, len(cov) // 200)   # thin to about 200 points per curve
            idx = sorted(set(list(range(0, len(cov), step)) + [len(cov) - 1]))
            out[task]['curves'][m] = {'coverage': [round(cov[i], 5) for i in idx], 'risk': [round(risk[i], 5) for i in idx]}
        print(task, out[task]['n'], {k: round(v, 4) for k, v in out[task]['aurc'].items()})
    dest = ROOT / f"docs/sample_paper/data/risk_coverage{'_final' if final else ''}.json"
    dest.write_text(json.dumps(out, indent=1))
    print('wrote', dest)


if __name__ == '__main__':
    main()
