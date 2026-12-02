import json
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from audit_official_answers import sha
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'build/monthly-validation'
OUT = ROOT / 'build/boundary-stability'
WINDOWS = ['prefix', 'checkpoint', 'capped_checkpoint']
FAMILIES = ['logistic_regression', 'lightgbm']
MODELS = ['question_prior'] + [f'{w}_{f}' for w in WINDOWS for f in FAMILIES]
GROUPS = {'all': list(range(19)), 'level4': list(range(4)), 'level12': list(range(4, 14)), 'level22': list(range(14, 19))}

def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def load_data():
    manifest = json.loads((OUT / 'feature-manifest.json').read_text(encoding='utf-8'))
    upstream = json.loads((DATA / 'prediction/training-complete.json').read_text(encoding='utf-8'))
    for section in ['input_sha256', 'output_sha256']:
        for p, h in manifest[section].items():
            assert sha(ROOT / p) == h, p
    for p, h in upstream['input_sha256'].items():
        assert sha(ROOT / p) == h, p
    assert sha(DATA / 'prediction/predictions.csv') == upstream['prediction_sha256']
    check = json.loads((DATA / 'prediction/verification.json').read_text(encoding='utf-8'))
    assert check['status'] == 'verified'
    for p, h in check['input_sha256'].items():
        assert sha(ROOT / p) == h, p
    train_base = pd.read_csv(DATA / '202409/prefix-features.csv')
    test_base = pd.read_csv(DATA / 'prediction/predictions.csv', float_precision='round_trip')
    all_train_ids = set(pd.read_csv(DATA / '202409/targets.csv').session_key)
    assert not set(test_base.session_key) & all_train_ids
    features = upstream['feature_names']
    arrays = {}
    for window in WINDOWS:
        if window == 'capped_checkpoint':
            trpath = OUT / '202409/capped-features.csv'
            tepath = OUT / '202410/capped-features.csv'
        else:
            trpath = DATA / f'202409/{window}-features.csv'
            tepath = DATA / f'202410/{window}-features.csv'
        tr = pd.read_csv(trpath)
        te = pd.read_csv(tepath)
        te = te.loc[~te.session_key.isin(all_train_ids)].reset_index(drop=True)
        key = ['session_key', 'question', 'y']
        assert tr[key].equals(train_base[key]) and te[key].equals(test_base[key])
        arrays[window] = (tr[features].to_numpy(float), te[features].to_numpy(float))
    configs = {}
    for family in FAMILIES:
        matched = [r['parameters'] for r in upstream['models'] if r['run'].endswith(family)]
        assert len(matched) == 2 and matched[0] == matched[1]
        configs[family] = matched[0]
    return (train_base, test_base, arrays, features, configs)

def fit(family, config, xtr, xte, qtr, qte, y):
    if family == 'logistic_regression':
        scaler = StandardScaler()
        a = scaler.fit_transform(xtr)
        b = scaler.transform(xte)
        model = LogisticRegression(**config)
    else:
        scaler = None
        a = xtr
        b = xte
        model = LGBMClassifier(**config)
    assert model.get_params() == config
    a = np.column_stack([np.eye(19)[qtr], a])
    b = np.column_stack([np.eye(19)[qte], b])
    model.fit(a, y)
    iterations = int(model.n_iter_.max()) if family == 'logistic_regression' else int(model.n_estimators_)
    if family == 'logistic_regression':
        assert iterations < config['max_iter']
    else:
        assert iterations == config['n_estimators']
    p = model.predict_proba(b)[:, 1]
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    return (p, model, scaler, iterations)

def question_prior(qtrain, ytrain, qtest):
    count = np.bincount(qtrain, minlength=19)
    positive = np.bincount(qtrain, weights=ytrain, minlength=19)
    return ((positive + 1) / (count + 2))[qtest]

def grouped_brier(pred, y, q):
    per_question = np.stack([((pred[q == k] - y[q == k, None]) ** 2).mean(axis=0) for k in range(19)])
    return np.stack([per_question[questions].mean(axis=0) for questions in GROUPS.values()])

def joint_scores(pred, y, q, session_codes, weights):
    ns = weights.shape[1]
    counts = np.zeros((ns, 19))
    np.add.at(counts, (session_codes, q), 1)
    denominator = weights @ counts
    assert (denominator > 0).all()
    result = np.empty((len(weights), len(GROUPS), pred.shape[1]))
    for j in range(pred.shape[1]):
        loss = np.zeros((ns, 19))
        np.add.at(loss, (session_codes, q), (pred[:, j] - y) ** 2)
        brier = weights @ loss / denominator
        for g, questions in enumerate(GROUPS.values()):
            result[:, g, j] = brier[:, questions].mean(axis=1)
    return result
