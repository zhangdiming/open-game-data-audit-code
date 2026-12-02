import csv
import itertools
import json
import platform
import sys
import time
from pathlib import Path
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_controlled_features import GROUPS, Accumulator, sha
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/kaggle-window-audit'
PROTOCOL = ROOT / 'source/protocol-kaggle-window-audit.json'
WINDOWS = ['distributed', 'pre_checkpoint']

def elapsed(r):
    return float(r['elapsed_time']) if r['elapsed_time'] else np.nan

def window_stats(rows):
    ordered = sorted(rows, key=lambda r: int(r['index']))
    cps = [r for r in ordered if r['event_name'] == 'checkpoint']
    cut = int(cps[0]['index']) if cps else None
    pre = [r for r in rows if cut is None or int(r['index']) < cut]
    before = [r for r in ordered if cut is None or int(r['index']) < cut]
    out = {'n_rows': len(rows), 'n_checkpoint': len(cps), 'cp_fqid': cps[0]['fqid'] if cps else '', 'cp_is_last': bool(cps) and cut == int(ordered[-1]['index']), 'rows_after_cp': 0 if cut is None else sum((int(r['index']) > cut for r in rows)), 'pre_rows': len(pre), 'gap': np.nan, 'file_order_differs': ordered != rows, 'first_elapsed': elapsed(ordered[0]), 'last_elapsed': elapsed(ordered[-1])}
    if cps and before:
        out['gap'] = elapsed(cps[0]) - elapsed(before[-1])
    vectors = {}
    for name, part in [('distributed', rows), ('pre_checkpoint', pre)]:
        acc = Accumulator()
        for r in part:
            acc.add(r)
        times = [float(r['elapsed_time']) for r in part if r['elapsed_time']]
        vectors[name] = acc.vector() + [max(times) - min(times) if times else np.nan]
    return (out, vectors)

def extract(spec, ids):
    rank = {s: i for i, s in enumerate(ids)}
    n = len(ids)
    x = {w: np.full((n, 3, 12), np.nan) for w in WINDOWS}
    keys = ['n_rows', 'n_checkpoint', 'cp_is_last', 'rows_after_cp', 'pre_rows', 'gap', 'file_order_differs', 'first_elapsed', 'last_elapsed']
    stats = {k: np.full((n, 3), np.nan) for k in keys}
    fqids = [[''] * 3 for _ in range(n)]
    seen = set()
    start = time.monotonic()
    with (ROOT / 'cache/train.csv').open(newline='', encoding='utf-8') as f:
        for sid, it in itertools.groupby(csv.DictReader(f), lambda r: r['session_id']):
            assert sid in rank and sid not in seen
            i = rank[sid]
            seen.add(sid)
            by = {g: [] for g in GROUPS}
            for r in it:
                by[r['level_group']].append(r)
            for gi, g in enumerate(GROUPS):
                s, v = window_stats(by[g])
                for k in keys:
                    stats[k][i, gi] = s[k]
                fqids[i][gi] = s['cp_fqid']
                for w in WINDOWS:
                    x[w][i, gi] = v[w]
            if len(seen) % 3000 == 0:
                print(json.dumps({'sessions': len(seen), 'seconds': round(time.monotonic() - start, 1)}), flush=True)
    assert seen == set(ids) and stats['n_rows'].sum() == spec['data']['events']
    return (x, stats, np.array(fqids))

def quantiles(v):
    v = v[np.isfinite(v)]
    return {'n': int(v.size), 'median': float(np.median(v)), 'q25': float(np.quantile(v, 0.25)), 'q75': float(np.quantile(v, 0.75))}

def structure(stats, fqids, y, spec):
    out = {}
    for gi, g in enumerate(GROUPS):
        has = stats['n_checkpoint'][:, gi] > 0
        gap = stats['gap'][:, gi]
        d = {'sessions': int(len(has)), 'with_checkpoint': int(has.sum()), 'checkpoint_fqids': dict(zip(*[a.tolist() for a in np.unique(fqids[has, gi], return_counts=True)])), 'multiple_checkpoints': int((stats['n_checkpoint'][:, gi] > 1).sum()), 'file_order_differs_from_index': int(stats['file_order_differs'][:, gi].sum()), 'checkpoint_is_last_row': int(stats['cp_is_last'][:, gi][has].sum()), 'rows_after_first_checkpoint': int(np.nansum(stats['rows_after_cp'][:, gi])), 'empty_pre_window': int((stats['pre_rows'][:, gi] == 0).sum()), 'checkpoint_gap_ms': quantiles(gap)}
        if gi < 2:
            d['boundary_gap_ms'] = quantiles(stats['first_elapsed'][:, gi + 1] - stats['last_elapsed'][:, gi])
        qs = spec['question_groups'][g]
        ok = np.isfinite(gap)
        d['gap_auroc_short_gap_correct'] = {str(q): float(roc_auc_score(y[ok, q - 1], -gap[ok])) for q in qs}
        correct = y[ok][:, [q - 1 for q in qs]].sum(axis=1)
        d['gap_spearman_n_correct'] = float(pd.Series(gap[ok]).corr(pd.Series(correct), method='spearman'))
        d['gap_median_by_n_correct'] = {str(k): float(np.median(gap[ok][correct == k])) for k in np.unique(correct) if (correct == k).sum() >= 30}
        out[g] = d
    return out

def fit_cells(spec, x, y, session_fold):
    n = len(y)
    preds = {}
    rf = spec['models']['random_forest']['params']
    lg = spec['models']['lightgbm']['params']
    for gi, g in enumerate(GROUPS):
        qs = np.array(spec['question_groups'][g])
        k = len(qs)
        yy = y[:, qs - 1].ravel()
        qq = np.tile(qs, n)
        fold = np.repeat(session_fold, k)
        prior = np.full(len(yy), np.nan)
        for f in range(5):
            tr = fold != f
            for q in qs:
                prior[~tr & (qq == q)] = (yy[tr & (qq == q)].sum() + 1) / ((tr & (qq == q)).sum() + 2)
        preds[g, 'prior'] = prior
        for w in WINDOWS:
            for fs, cols in [('jeon11', slice(0, 11)), ('jeon11_duration', slice(0, 12))]:
                xx = np.column_stack([qq, np.repeat(x[w][:, gi, cols], k, axis=0)])
                for m in ['random_forest', 'lightgbm']:
                    p = np.full(len(yy), np.nan)
                    tick = time.monotonic()
                    for f in range(5):
                        tr = fold != f
                        va = ~tr
                        imp = SimpleImputer(strategy='median', keep_empty_features=True)
                        xt = imp.fit_transform(xx[tr])
                        xv = imp.transform(xx[va])
                        model = RandomForestClassifier(**rf) if m == 'random_forest' else LGBMClassifier(**lg)
                        model.fit(xt, yy[tr])
                        p[va] = model.predict_proba(xv)[:, 1]
                    assert np.isfinite(p).all()
                    preds[g, w, fs, m] = p
                    print(json.dumps({'cell': [g, w, fs, m], 'seconds': round(time.monotonic() - tick, 1)}), flush=True)
    return preds

def evaluate(spec, y, preds, n):
    rng = np.random.default_rng(spec['uncertainty']['seed'])
    B = 2000
    counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float64)

    def per_session(g, p):
        k = len(spec['question_groups'][g])
        yy = y[:, np.array(spec['question_groups'][g]) - 1]
        return (p.reshape(n, k) - yy) ** 2

    def summary(point, boot):
        return {'estimate': float(point), 'ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    out = {}
    for g in GROUPS:
        qs = spec['question_groups'][g]
        yy = y[:, np.array(qs) - 1]
        e_prior = per_session(g, preds[g, 'prior'])
        b_prior = e_prior.mean(axis=0).mean()
        bb_prior = (counts @ e_prior).mean(axis=1) / n
        cells = {'prior_brier': float(b_prior)}
        for fs in ['jeon11', 'jeon11_duration']:
            for m in ['random_forest', 'lightgbm']:
                r = {}
                boot = {}
                for w in WINDOWS:
                    p = preds[g, w, fs, m]
                    e = per_session(g, p)
                    r[w] = {'brier': float(e.mean(axis=0).mean()), 'auroc': {str(q): float(roc_auc_score(yy[:, j], p.reshape(n, -1)[:, j])) for j, q in enumerate(qs)}}
                    boot[w] = (counts @ e).mean(axis=1) / n
                gain = {w: b_prior - r[w]['brier'] for w in WINDOWS}
                bgain = {w: bb_prior - boot[w] for w in WINDOWS}
                r['contrast_pre_minus_distributed'] = summary(r['pre_checkpoint']['brier'] - r['distributed']['brier'], boot['pre_checkpoint'] - boot['distributed'])
                for w in WINDOWS:
                    r[w]['gain_over_prior'] = summary(gain[w], bgain[w])
                r['gain_ratio_distributed_over_pre'] = summary(gain['distributed'] / gain['pre_checkpoint'], bgain['distributed'] / bgain['pre_checkpoint'])
                cells[f'{fs}/{m}'] = r
        out[g] = cells
    return out

def main():
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'results.json').exists(), 'Do not overwrite a completed audit'
    spec = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    assert sha(ROOT / 'cache/train.csv') == spec['data']['train_sha256']
    assert sha(ROOT / 'cache/train_labels.csv') == spec['data']['labels_sha256']
    ref = np.load(ROOT / 'build/controlled-audit/features.npz', allow_pickle=False)
    assert sha(ROOT / 'build/controlled-audit/features.npz') == spec['data']['reference_features'].split()[-1]
    ids = ref['session_ids'].tolist()
    y = ref['y'].astype(int)
    n = len(ids)
    assert n == spec['data']['sessions'] and np.isin(y, [0, 1]).all()
    x, stats, fqids = extract(spec, ids)
    same = np.isclose(x['distributed'][:, :, :11], ref['stage_features'], rtol=0, atol=0, equal_nan=True)
    if not same.all():
        bad = np.argwhere(~same)[:5].tolist()
        print(json.dumps({'differing_cells': int((~same).sum()), 'examples': bad, 'values': [[x['distributed'][i, g, k], ref['stage_features'][i, g, k]] for i, g, k in bad]}), flush=True)
        raise AssertionError('Distributed window differs from controlled-audit features')
    session_fold = np.full(n, -1, dtype=np.int8)
    for f, (_, va) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(n))):
        session_fold[va] = f
    np.savez_compressed(OUT / 'window-stats.npz', session_ids=np.array(ids), fold=session_fold, checkpoint_fqid=fqids, **{f'x_{w}': x[w] for w in WINDOWS}, **{f'stat_{k}': v for k, v in stats.items()})
    struct = structure(stats, fqids, y, spec)
    print(json.dumps({'structure': struct}, indent=1), flush=True)
    preds = fit_cells(spec, x, y, session_fold)
    np.savez_compressed(OUT / 'oof-predictions.npz', **{'|'.join(k): v for k, v in preds.items()})
    report = {'date': time.strftime('%Y-%m-%d'), 'protocol_sha256': sha(PROTOCOL), 'code_sha256': sha(__file__), 'feature_code_sha256': sha(ROOT / 'source/build_controlled_features.py'), 'window_stats_sha256': sha(OUT / 'window-stats.npz'), 'oof_sha256': sha(OUT / 'oof-predictions.npz'), 'sessions': n, 'events': int(stats['n_rows'].sum()), 'distributed_equals_controlled_features': True, 'structure': struct, 'models': evaluate(spec, y, preds, n), 'seconds': time.monotonic() - start, 'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'lightgbm': lightgbm.__version__}}
    (OUT / 'results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('done', round(report['seconds'], 1), flush=True)
if __name__ == '__main__':
    main()
