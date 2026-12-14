"""Aggregate train_speaker_gate.py runs into result tables (markdown).

  python report_results.py --runs runs/speaker_gate                                  # Session 5 fold
  python report_results.py --runs runs/speaker_gate --folds 1 2 3 4 5 --out results/speaker_gate_loso.md

Epoch selection per fold:
  dev  - main result. One epoch per fold: first maximum of full-modality validation WF1.
  test - for reference only, as in the released code of GCNet, SDR-GNN and MoMKE: rule 1 picks each rate's epoch by its
         test WF1 (accuracy by accuracy), rule 2 picks each subset's epoch by test accuracy and reports UA at that epoch.
Runs that train on dev have no validation set: use --modes test.
Aggregation: mean over folds (if several) -> mean over rates / subsets -> mean +- sample SD over seeds.
Comparisons: mean paired difference over seeds [wins / seeds, paired t-test p if scipy is installed].
"""
import argparse
import json
from pathlib import Path

import numpy as np

RATES = [f'{r / 10:.1f}' for r in range(8)]
PATS = ['A', 'T', 'V', 'TA', 'AV', 'TV']
ACC, WF1, UA = 0, 1, 2
METRICS = [('Full-modality WF1', ['L1_0.0'], WF1, WF1),
           ('Full-modality Acc', ['L1_0.0'], ACC, ACC),
           ('Rule 1 WF1 (mean of 8 rates)', [f'L1_{r}' for r in RATES], WF1, WF1),
           ('Rule 1 Acc (mean of 8 rates)', [f'L1_{r}' for r in RATES], ACC, ACC),
           ('Rule 2 WA (mean of 6 subsets)', [f'L2_{p}' for p in PATS], ACC, ACC),
           ('Rule 2 UA (mean of 6 subsets)', [f'L2_{p}' for p in PATS], ACC, UA)] + \
          [(f'Rule 2 WA, only {p}', [f'L2_{p}'], ACC, ACC) for p in PATS] + \
          [(f'Rule 1 WF1, rate {r}', [f'L1_{r}'], WF1, WF1) for r in RATES] + \
          [(f'Rule 1 Acc, rate {r}', [f'L1_{r}'], ACC, ACC) for r in RATES]
TITLES = {'dev': 'epoch selected on validation (main result)', 'test': 'epoch selected on test (reference only)'}


def pick(h, cond, mode, key):
    if mode == 'dev':
        e = max(range(len(h)), key=lambda i: (h[i]['dev_wf1'], -i))
    else:
        e = max(range(len(h)), key=lambda i: (h[i]['test'][cond][key], -i))
    return h[e]['test'][cond]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=Path, default=Path('runs/speaker_gate'))
    ap.add_argument('--variants', nargs='+', default=['baseline_ls', 'speaker_gate_ls'])
    ap.add_argument('--pairs', nargs='*', default=['speaker_gate_ls:baseline_ls'])
    ap.add_argument('--datasets', nargs='+', default=['iemocap4', 'iemocap6'], help='iemocap4, iemocap6, meld')
    ap.add_argument('--seeds', type=int, nargs='+', default=[42, 1234, 31415, 777, 2026])
    ap.add_argument('--folds', type=int, nargs='+', default=[5])
    ap.add_argument('--out', type=Path, default=Path('results/speaker_gate_session5.md'))
    ap.add_argument('--modes', nargs='+', choices=['dev', 'test'], default=['dev', 'test'], help='epoch selection tables, in this order')
    ap.add_argument('--title', default='Results')
    a = ap.parse_args()
    try:
        from scipy.stats import ttest_rel
    except ImportError:
        ttest_rel = None
    pairs = [p.split(':') for p in a.pairs]

    def per_seed(H, conds, mode, key, met):
        return np.array([np.mean([np.mean([pick(H[s][f], c, mode, key)[met] for f in a.folds]) for c in conds]) for s in a.seeds])

    ms = lambda v: f'{v.mean():.2f} ± {v.std(ddof=1):.2f}'

    def delta(x, y):
        d = x - y
        p = f', p={ttest_rel(x, y).pvalue:.3f}' if ttest_rel else ''
        return f'{d.mean():+.2f} [{int((d > 0).sum())}/{len(d)}{p}]'

    where = 'Official MELD split' if a.datasets == ['meld'] else ('Session 5 test fold' if a.folds == [5] else f'LOSO folds {a.folds}')
    lines = [f'# {a.title}', '', f'{where}; seeds {a.seeds}. Mean ± SD over seeds.', '']
    for ds in a.datasets:
        fold_dir = lambda f: 'official' if ds == 'meld' else f'fold_S{f}'
        H = {v: {s: {f: json.loads((a.runs / ds / v / f'seed_{s}' / fold_dir(f) / 'history.json').read_text())
                     for f in a.folds} for s in a.seeds} for v in a.variants}
        for mode in a.modes:
            title = TITLES[mode]
            head =' | '.join(a.variants) + ''.join(f' | Δ {x} − {y}' for x, y in pairs)
            lines += [f'## {ds}, {title}', '', f'| Metric | {head} |', '|---' * (1 + len(a.variants) + len(pairs)) + '|']
            for name, conds, key, met in METRICS:
                v = {k: per_seed(H[k], conds, mode, key, met) for k in a.variants}
                lines.append(f'| {name} | ' + ' | '.join(ms(v[k]) for k in a.variants)
                             + ''.join(f' | {delta(v[x], v[y])}' for x, y in pairs) + ' |')
            lines.append('')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
