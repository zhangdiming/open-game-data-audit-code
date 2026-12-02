import csv
import hashlib
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import lightgbm
from audit_official_answers import sha
from boundary_utils import WINDOWS, FAMILIES, MODELS, GROUPS, fit, question_prior, grouped_brier, joint_scores, dump
from run_transfer_jowilder import verify_adapter
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'build/transfer-validation/jowilder'
OUT = DATA / 'prediction'

def load():
    verify_adapter()
    excluded = set()
    for month in ['202409', '202410']:
        excluded.update(pd.read_csv(ROOT / f'build/monthly-validation/{month}/targets.csv').session_key)
    with (ROOT / 'cache/train_labels.csv').open(encoding='utf-8', newline='') as f:
        excluded.update((hashlib.sha256(r['session_id'].rsplit('_', 1)[0].encode()).hexdigest() for r in csv.DictReader(f)))
    trtargets = pd.read_csv(DATA / '202401/targets.csv')
    tetargets = pd.read_csv(DATA / '202402/targets.csv')
    train_ids = set(trtargets.session_key)
    bases = {}
    arrays = {}
    metadata = {}
    features = None
    for month in ['202401', '202402']:
        prefix = pd.read_csv(DATA / month / 'prefix-features.csv')
        checkpoint = pd.read_csv(DATA / month / 'checkpoint-features.csv')
        assert prefix[['session_key', 'question', 'y']].equals(checkpoint[['session_key', 'question', 'y']])
        numeric = prefix.columns[3:].tolist()
        if features is None:
            features = numeric
        assert features == numeric
        tt = (trtargets if month == '202401' else tetargets).set_index(['session_key', 'question'])
        keys = pd.MultiIndex.from_frame(prefix[['session_key', 'question']])
        timing = tt.loc[keys]
        change = timing.checkpoint_position.to_numpy() + 1 > timing.trigger_position.to_numpy()
        a = prefix[features].to_numpy(float)
        b = checkpoint[features].to_numpy(float)
        capped = np.where(change[:, None], a, b)
        forbidden = excluded | (train_ids if month == '202402' else set())
        keep = ~prefix.session_key.isin(forbidden).to_numpy()
        bases[month] = prefix.loc[keep, ['session_key', 'question', 'y']].reset_index(drop=True)
        arrays[month] = {'prefix': a[keep], 'checkpoint': b[keep], 'capped_checkpoint': capped[keep]}
        metadata[month] = {'eligible_rows_before_exclusion': len(prefix), 'rows_removed': int((~keep).sum()), 'sessions_removed': int(prefix.loc[~keep, 'session_key'].nunique()), 'rows': int(keep.sum()), 'sessions': int(prefix.loc[keep, 'session_key'].nunique()), 'capped_rows_changed': int(change[keep].sum()), 'observed_questions': sorted(bases[month].question.unique().tolist()), 'exclusion_basis': 'all prior inspected session IDs and additionally all January sessions on test side'}
    assert not set(bases['202401'].session_key) & set(bases['202402'].session_key)
    upstream = json.loads((ROOT / 'build/monthly-validation/prediction/training-complete.json').read_text())
    configs = {f: next((r['parameters'] for r in upstream['models'] if r['run'].endswith(f))) for f in FAMILIES}
    return (bases['202401'], bases['202402'], {w: (arrays['202401'][w], arrays['202402'][w]) for w in WINDOWS}, features, configs, metadata)

def main():
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'training-complete.json').exists()
    train, test, arrays, features, configs, cohort = load()
    if set(test.question) != set(range(19)):
        dump(OUT / 'not-estimable.json', {'reason': 'Primary 19-question estimand lacks test support', 'cohort': cohort})
        raise RuntimeError('Primary metric not estimable; no silent question removal')
    qtr = train.question.to_numpy()
    qte = test.question.to_numpy()
    ytr = train.y.to_numpy()
    yte = test.y.to_numpy()
    assert set(ytr) == {0, 1}
    (OUT / 'models').mkdir(exist_ok=True)
    primary = np.empty((len(test), len(MODELS)))
    primary[:, 0] = question_prior(qtr, ytr, qte)
    full = []
    for window in WINDOWS:
        for family in FAMILIES:
            name = f'{window}_{family}'
            p, model, scaler, it = fit(family, configs[family], *arrays[window], qtr, qte, ytr)
            primary[:, MODELS.index(name)] = p
            path = OUT / 'models' / f'{name}.joblib'
            joblib.dump({'model': model, 'scaler': scaler, 'feature_names': features}, path)
            full.append({'run': name, 'parameters': model.get_params(), 'iterations': it, 'model_sha256': sha(path)})
    frame = test.copy()
    for j, name in enumerate(MODELS):
        frame[name] = primary[:, j]
    frame.to_csv(OUT / 'primary-predictions.csv', index=False, float_format='%.17g')
    tc, tk = pd.factorize(train.session_key, sort=True)
    ec, ek = pd.factorize(test.session_key, sort=True)
    ns = len(tk)
    nt = len(ek)
    R = 100
    tw = np.random.default_rng(20261027).multinomial(ns, np.full(ns, 1 / ns), size=R)
    ew = np.random.default_rng(20261028).multinomial(nt, np.full(nt, 1 / nt), size=(R, 20))
    np.savez_compressed(OUT / 'session-resamples.npz', train_counts=tw.astype(np.uint16), test_counts=ew.astype(np.uint16), train_session_keys=np.array(tk, dtype='U64'), test_session_keys=np.array(ek, dtype='U64'))
    predictions = np.empty((R, len(test), len(MODELS)))
    training = np.empty((R, 4, len(MODELS)))
    joint = np.empty((R, 20, 4, len(MODELS)))
    fits = []
    for r in range(R):
        ix = np.repeat(np.arange(len(train)), tw[r, tc])
        qt = qtr[ix]
        yt = ytr[ix]
        predictions[r, :, 0] = question_prior(qt, yt, qte)
        for window in WINDOWS:
            a, b = arrays[window]
            for family in FAMILIES:
                name = f'{window}_{family}'
                p, _, _, it = fit(family, configs[family], a[ix], b, qt, qte, yt)
                predictions[r, :, MODELS.index(name)] = p
                fits.append({'replicate': r, 'run': name, 'train_rows': len(ix), 'iterations': it})
        training[r] = grouped_brier(predictions[r], yte, qte)
        joint[r] = joint_scores(predictions[r], yte, qte, ec, ew[r])
        if (r + 1) % 10 == 0:
            print(json.dumps({'replicates': r + 1, 'fits': len(fits) + len(full), 'seconds': time.monotonic() - started}), flush=True)
    np.savez_compressed(OUT / 'bootstrap-predictions.npz', predictions=predictions, model_names=np.array(MODELS))
    np.savez_compressed(OUT / 'bootstrap-scores.npz', training_only=training, joint=joint, groups=np.array(list(GROUPS)))
    scores = grouped_brier(primary, yte, qte)
    contrasts = []
    comparisons = [('capped_checkpoint_lightgbm', 'checkpoint_lightgbm', 'primary'), ('prefix_logistic_regression', 'question_prior', 'secondary'), ('prefix_lightgbm', 'question_prior', 'secondary')]
    for left, right, role in comparisons:
        a = MODELS.index(left)
        b = MODELS.index(right)
        for g, group in enumerate(GROUPS):
            t = training[:, g, a] - training[:, g, b]
            j = (joint[:, :, g, a] - joint[:, :, g, b]).ravel()
            contrasts.append({'left': left, 'right': right, 'role': role if group == 'all' else 'secondary_group', 'group': group, 'primary_difference': float(scores[g, a] - scores[g, b]), 'training_negative': int((t < 0).sum()), 'training_positive': int((t > 0).sum()), 'training_only_percentile95': np.quantile(t, [0.025, 0.975]).tolist(), 'joint_percentile95': np.quantile(j, [0.025, 0.975]).tolist()})
    results = {'primary_brier': {g: {name: float(scores[i, j]) for j, name in enumerate(MODELS)} for i, g in enumerate(GROUPS)}, 'contrasts': contrasts, 'cohort': cohort, 'training_replicates': R, 'joint_evaluations': R * 20, 'interpretation': 'held-out historical release block; 100 different training draws; secondary intervals pointwise; not student-disjoint or future-deployment evidence'}
    dump(OUT / 'results.json', results)
    inputs = [ROOT / 'source/protocol-transfer-validation.json', Path(__file__), ROOT / 'source/boundary_utils.py', ROOT / 'build/transfer-validation/jowilder-adapter-freeze.json', ROOT / 'build/monthly-validation/prediction/training-complete.json', ROOT / 'cache/train_labels.csv', *[ROOT / f'build/monthly-validation/{m}/targets.csv' for m in ['202409', '202410']]]
    inputs.extend((DATA / m / n for m in ['202401', '202402'] for n in ['targets.csv', 'prefix-features.csv', 'checkpoint-features.csv', 'audit.json']))
    receipt = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'fit_count': len(full) + len(fits), 'full_data_fits': full, 'bootstrap_fits': fits, 'fixed_parameters': configs, 'features': features, 'cohort': cohort, 'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in inputs}, 'output_sha256': {p.name: sha(p) for p in [OUT / 'primary-predictions.csv', OUT / 'session-resamples.npz', OUT / 'bootstrap-predictions.npz', OUT / 'bootstrap-scores.npz', OUT / 'results.json']}, 'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'lightgbm': lightgbm.__version__}, 'seconds': time.monotonic() - started}
    dump(OUT / 'training-complete.json', receipt)
    print(json.dumps({'complete': True, 'fit_count': receipt['fit_count'], 'results': results}, indent=2), flush=True)
if __name__ == '__main__':
    main()
