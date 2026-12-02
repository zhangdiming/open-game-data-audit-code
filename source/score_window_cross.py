import json
import platform
import time
from pathlib import Path
import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from audit_official_answers import sha
from boundary_utils import GROUPS, grouped_brier, joint_scores, dump
from train_transfer_jowilder import load
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/transfer-validation/jowilder/prediction'
PROTOCOL = ROOT / 'source/protocol-level4-cross-scoring.json'
WINDOWS = {'ck': 'checkpoint', 'cap': 'capped_checkpoint'}
CELLS = [('ck', 'ck'), ('ck', 'cap'), ('cap', 'ck'), ('cap', 'cap')]
COMPONENTS = {'total': (3, 0), 'test_window_ck_model': (1, 0), 'refitting_cap_windows': (3, 1), 'test_window_cap_model': (3, 2), 'refitting_ck_windows': (2, 0)}

def main():
    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    train, test, arrays, features, configs, cohort = load()
    qte = test.question.to_numpy()
    yte = test.y.to_numpy()
    primary = pd.read_csv(OUT / 'primary-predictions.csv', float_precision='round_trip')
    assert sha(OUT / 'primary-predictions.csv') == protocol['inputs']['primary_predictions']['sha256']
    assert primary[['session_key', 'question', 'y']].equals(test[['session_key', 'question', 'y']])
    assert sha(OUT / 'session-resamples.npz') == protocol['inputs']['session_resamples']['sha256']
    resamples = np.load(OUT / 'session-resamples.npz')
    codes, keys = pd.factorize(test.session_key, sort=True)
    assert list(keys) == resamples['test_session_keys'].tolist()
    weights = resamples['test_counts'].reshape(-1, len(keys)).astype(float)
    assert weights.shape[0] == 2000
    unchanged = np.isin(qte, GROUPS['level12'] + GROUPS['level22'])
    assert np.array_equal(arrays['checkpoint'][1][unchanged], arrays['capped_checkpoint'][1][unchanged])
    frozen = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))['primary_brier']
    report = {}
    for family in ['lightgbm', 'logistic_regression']:
        pred = {}
        for m, mw in WINDOWS.items():
            spec = protocol['inputs']['models'][f'{mw}_{family}']
            assert sha(ROOT / spec['path']) == spec['sha256']
            saved = joblib.load(ROOT / spec['path'])
            assert saved['feature_names'] == features
            for w, ww in WINDOWS.items():
                x = arrays[ww][1]
                if saved['scaler'] is not None:
                    x = saved['scaler'].transform(x)
                pred[m, w] = saved['model'].predict_proba(np.column_stack([np.eye(19)[qte], x]))[:, 1]
            assert np.abs(pred[m, m] - primary[f'{mw}_{family}'].to_numpy()).max() < 1e-09
        matrix = np.column_stack([pred[c] for c in CELLS])
        point = grouped_brier(matrix, yte, qte)
        joint = joint_scores(matrix, yte, qte, codes, weights)
        out = {}
        for g, group in enumerate(GROUPS):
            reported = frozen[group][f'capped_checkpoint_{family}'] - frozen[group][f'checkpoint_{family}']
            assert abs(point[g, 3] - point[g, 0] - reported) < 1e-09
            cells = {f'{m}_model/{w}_windows': float(point[g, j]) for j, (m, w) in enumerate(CELLS)}
            parts = {}
            for name, (a, b) in COMPONENTS.items():
                draws = joint[:, g, a] - joint[:, g, b]
                parts[name] = {'estimate': float(point[g, a] - point[g, b]), 'test_resample_percentile95': np.quantile(draws, [0.025, 0.975]).tolist(), 'positive_draws': int((draws > 0).sum())}
            if group in ('level12', 'level22'):
                assert parts['test_window_ck_model']['estimate'] == 0 and parts['test_window_cap_model']['estimate'] == 0
            out[group] = {'brier': cells, 'components': parts}
        report[family] = out
    inputs = [PROTOCOL, Path(__file__), ROOT / 'source/boundary_utils.py', ROOT / 'source/train_transfer_jowilder.py', OUT / 'results.json', OUT / 'primary-predictions.csv', OUT / 'session-resamples.npz', *[ROOT / s['path'] for s in protocol['inputs']['models'].values()]]
    result = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'status': 'post hoc diagnostic; checks passed', 'scope': 'February common cohort, saved full-data models, no refitting; intervals conditional on the fitted models', 'test_resamples': int(weights.shape[0]), 'rows': int(len(test)), 'results': report, 'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in inputs}, 'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'lightgbm': lightgbm.__version__}}
    dump(OUT / 'window-cross-scoring.json', result)
    print(json.dumps({f: {g: {k: round(v['estimate'], 6) for k, v in report[f][g]['components'].items()} for g in ['all', 'level4']} for f in report}, indent=1))
if __name__ == '__main__':
    main()
