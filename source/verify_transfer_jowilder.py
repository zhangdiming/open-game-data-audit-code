import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from audit_official_answers import sha
from jowilder_log_order import rows
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/transfer-validation/jowilder'
CACHE = ROOT / 'cache'

def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def verify_features(months):
    from run_transfer_jowilder import verify_core
    verify_core()
    rules = json.loads((ROOT / 'build/target-contract/target-audit.json').read_text(encoding='utf-8'))['question_rules']
    feedback = {}
    for q, rule in rules.items():
        for y, k in [(0, 'failure_commands'), (1, 'success_commands')]:
            for cmd in rule[k]:
                assert cmd not in feedback
                feedback[cmd] = (q, str(y))
    results = {}
    inputs = [Path(__file__)]
    populations = {}
    all_targets = {}
    for month in months:
        dest = OUT / month
        audit = json.loads((dest / 'audit.json').read_text(encoding='utf-8'))
        for name, digest in audit['input_sha256'].items():
            assert sha(ROOT / name) == digest
        for name, digest in audit['output_sha256'].items():
            assert sha(dest / name) == digest
        target_rows = read_csv(dest / 'targets.csv')
        targets = {(r['session_key'], r['question']): r for r in target_rows}
        populations[month] = {r['session_key'] for r in target_rows}
        all_targets[month] = target_rows
        wanted = defaultdict(list)
        observed_feedback = {}
        count_checks = 0
        max_error = 0
        for window in ['prefix', 'checkpoint']:
            frows = read_csv(dest / f'{window}-features.csv')
            assert len(frows) == audit['eligible_rows']
            assert {(r['session_key'], r['question']) for r in frows} == {k for k, t in targets.items() if t['eligibility'] == 'eligible'}
            for r in frows:
                t = targets[r['session_key'], r['question']]
                assert t['y'] == r['y']
                assert int(t['trigger_position']) < int(t['first_feedback_position'])
                count = int(t['trigger_position'] if window == 'prefix' else t['checkpoint_position']) + int(window == 'checkpoint')
                assert abs(float(r['log_total_events']) - math.log1p(count)) < 1e-12
                wanted[r['session_key'], count].append(r)
        states = {}
        session_keys = {}

        def check(sk, record_count, counts, levels, last_level):
            nonlocal count_checks, max_error
            for expected in wanted.get((sk, record_count), []):
                raw_counts = [counts[f'CUSTOM.{i}'] for i in range(31)]
                numeric = [math.log1p(n) for n in raw_counts]
                numeric += [math.log1p(record_count - sum(raw_counts)), math.log1p(record_count), math.log1p(len(levels)), last_level]
                error = max((abs(float(expected[k]) - v) for k, v in zip(audit['features'], numeric)))
                max_error = max(max_error, error)
                assert error < 1e-12
                count_checks += 1
        raw = CACHE / f'jowilder-{month}-events.zip'
        for r in rows(raw):
            sid = r['session_id']
            if sid not in states:
                sk = hashlib.sha256(sid.encode()).hexdigest()
                session_keys[sid] = sk
                states[sid] = [0, Counter(), set(), -1]
                check(sk, 0, Counter(), set(), -1)
            sk = session_keys[sid]
            s = states[sid]
            pos = s[0]
            if r['event_name'] in ('CUSTOM.11', 'CUSTOM.20'):
                e = json.loads(r['event_data'])
                if e.get('cur_cmd_type') == 1 and e.get('cur_cmd_fqid') in feedback:
                    q, y = feedback[e['cur_cmd_fqid']]
                    observed_feedback.setdefault((sk, q), (pos, y, e['cur_cmd_fqid'], r['event_name']))
            level = json.loads(r['game_state']).get('level')
            s[0] += 1
            s[1][r['event_name']] += 1
            if isinstance(level, (int, float)) and (not isinstance(level, bool)):
                s[2].add(level)
                s[3] = level
            check(sk, *s)
        assert count_checks == 2 * audit['eligible_rows']
        for k, t in targets.items():
            obs = observed_feedback.get(k)
            if obs is None:
                assert t['y'] == t['first_feedback_position'] == t['feedback_command'] == ''
            else:
                assert obs == (int(t['first_feedback_position']), t['y'], t['feedback_command'], t['feedback_source_event'])
        results[month] = {'feature_rows_recounted': count_checks, 'maximum_absolute_feature_error': max_error, 'target_rows_checked': len(targets), 'first_feedback_events_checked': len(observed_feedback)}
        inputs.extend([dest / 'audit.json', raw, dest / 'targets.csv', dest / 'prefix-features.csv', dest / 'checkpoint-features.csv'])
    overlap = set.intersection(*populations.values()) if len(populations) > 1 else set()
    result = {'status': 'verified', 'months': results, 'session_id_overlap': len(overlap), 'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in inputs}}
    (OUT / ('feature-verification-' + '-'.join(months) + '.json')).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'input_sha256'}, indent=2))

def verify_prediction():
    import joblib
    import numpy as np
    import pandas as pd
    from train_transfer_jowilder import load, OUT as prediction_out
    from boundary_utils import MODELS, WINDOWS, FAMILIES, GROUPS, fit
    p = prediction_out
    receipt = json.loads((p / 'training-complete.json').read_text())
    for name, h in receipt['input_sha256'].items():
        assert sha(ROOT / name) == h
    for name, h in receipt['output_sha256'].items():
        assert sha(p / name) == h
    train, test, arrays, features, configs, cohort = load()
    assert cohort == receipt['cohort'] and receipt['fit_count'] == 606
    saved = pd.read_csv(p / 'primary-predictions.csv', float_precision='round_trip')
    assert saved[['session_key', 'question', 'y']].equals(test)
    qtr = train.question.to_numpy()
    qte = test.question.to_numpy()
    ytr = train.y.to_numpy()
    yte = test.y.to_numpy()
    primary = saved[MODELS].to_numpy()
    max_reload = 0.0
    for r in receipt['full_data_fits']:
        name = r['run']
        path = p / 'models' / f'{name}.joblib'
        assert sha(path) == r['model_sha256']
        obj = joblib.load(path)
        window = next((w for w in WINDOWS if name == w + '_logistic_regression' or name == w + '_lightgbm'))
        x = arrays[window][1]
        if obj['scaler'] is not None:
            x = obj['scaler'].transform(x)
        pred = obj['model'].predict_proba(np.column_stack([np.eye(19)[qte], x]))[:, 1]
        max_reload = max(max_reload, float(np.max(abs(pred - primary[:, MODELS.index(name)]))))
    assert max_reload < 1e-14
    tc, tk = pd.factorize(train.session_key, sort=True)
    ec, ek = pd.factorize(test.session_key, sort=True)
    draws = np.load(p / 'session-resamples.npz')
    tw = draws['train_counts']
    ew = draws['test_counts']
    assert np.array_equal(tw, np.random.default_rng(20261027).multinomial(len(tk), np.full(len(tk), 1 / len(tk)), size=100))
    assert np.array_equal(ew, np.random.default_rng(20261028).multinomial(len(ek), np.full(len(ek), 1 / len(ek)), size=(100, 20)))
    assert np.array_equal(draws['train_session_keys'], tk) and np.array_equal(draws['test_session_keys'], ek)
    pred = np.load(p / 'bootstrap-predictions.npz')['predictions']
    stored = np.load(p / 'bootstrap-scores.npz')

    def brier(prob, weights):
        per = np.stack([np.average((prob[qte == q] - yte[qte == q, None]) ** 2, axis=0, weights=weights[qte == q]) for q in range(19)])
        return np.stack([per[questions].mean(axis=0) for questions in GROUPS.values()])
    full = brier(primary, np.ones(len(test)))
    training = np.empty_like(stored['training_only'])
    joint = np.empty_like(stored['joint'])
    for r in range(100):
        counts = np.bincount(qtr, weights=tw[r, tc], minlength=19)
        positive = np.bincount(qtr, weights=tw[r, tc] * ytr, minlength=19)
        assert np.max(abs(pred[r, :, 0] - (positive[qte] + 1) / (counts[qte] + 2))) == 0
        training[r] = brier(pred[r], np.ones(len(test)))
        for k in range(20):
            joint[r, k] = brier(pred[r], ew[r, k, ec])
    error = max(float(np.max(abs(training - stored['training_only']))), float(np.max(abs(joint - stored['joint']))))
    assert error < 1e-12
    results = json.loads((p / 'results.json').read_text())
    range_error = 0.0
    for g, group in enumerate(GROUPS):
        for j, name in enumerate(MODELS):
            assert abs(full[g, j] - results['primary_brier'][group][name]) < 1e-12
    for c in results['contrasts']:
        g = list(GROUPS).index(c['group'])
        a = MODELS.index(c['left'])
        b = MODELS.index(c['right'])
        ci = np.quantile((joint[:, :, g, a] - joint[:, :, g, b]).ravel(), [0.025, 0.975])
        range_error = max(range_error, float(np.max(abs(ci - c['joint_percentile95']))))
    assert range_error < 1e-12
    refit_error = 0.0
    refits = 0
    for r in [0, 99]:
        ix = np.repeat(np.arange(len(train)), tw[r, tc])
        for w in WINDOWS:
            for f in FAMILIES:
                actual, _, _, _ = fit(f, configs[f], arrays[w][0][ix], arrays[w][1], qtr[ix], qte, ytr[ix])
                refit_error = max(refit_error, float(np.max(abs(actual - pred[r, :, MODELS.index(w + '_' + f)]))))
                refits += 1
    assert refit_error < 1e-14
    report = {'status': 'verified', 'reloaded_models': 6, 'max_reload_error': max_reload, 'bootstrap_score_max_error': error, 'range_max_error': range_error, 'independent_refits': refits, 'max_refit_prediction_error': refit_error, 'training_receipt_sha256': sha(p / 'training-complete.json'), 'verifier_sha256': sha(Path(__file__))}
    (p / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['features', 'prediction'])
    p.add_argument('--months', nargs='+', default=['202401', '202402'])
    args = p.parse_args()
    if args.action == 'features':
        verify_features(args.months)
    else:
        verify_prediction()
