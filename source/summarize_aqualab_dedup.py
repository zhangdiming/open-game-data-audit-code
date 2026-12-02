import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from audit_official_answers import sha
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/dedup-validation'

def read(path):
    return {x['unit_id']: x for x in map(json.loads, path.read_text().splitlines())}

def counts(episodes):
    result = defaultdict(lambda: np.zeros(3, dtype=int))
    for e in episodes:
        result[e['session_key']][2 if e['label'] is None else e['label']] += 1
    return np.stack(list(result.values())) if result else np.zeros((0, 3), dtype=int)

def rates(c):
    v = np.asarray(c)
    total = v.sum(axis=-1)
    resolved = v[..., :2].sum(axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.concatenate([v / total[..., None], (v[..., 0] / resolved)[..., None]], axis=-1)

def run(month):
    old_path = (ROOT / 'build/transfer-validation/aqualab' / month if month in ('202605', '202606') else OUT / 'strict' / month) / 'episodes.jsonl'
    new_path = OUT / 'exact' / month / 'episodes.jsonl'
    old = read(old_path)
    new = read(new_path)
    assert set(old) <= set(new)
    for key in old:
        assert old[key] == new[key]
    cohorts = {'old': [e for e in old.values() if not e['split_excluded']], 'restored': [e for k, e in new.items() if k not in old and (not e['split_excluded'])], 'combined': [e for e in new.values() if not e['split_excluded']]}
    names = ['rejection_fraction_all', 'completion_fraction_all', 'unresolved_fraction_all', 'rejection_fraction_resolved']
    matrices = {k: counts(es) for k, es in cohorts.items()}
    table = {}
    for k, m in matrices.items():
        v = m.sum(axis=0)
        table[k] = {'sessions': len(m), 'episodes': int(v.sum()), 'rejection': int(v[0]), 'completion': int(v[1]), 'unresolved': int(v[2]), 'rates': dict(zip(names, [float(x) if np.isfinite(x) else None for x in rates(v)]))}
    intervals = None
    if len(matrices['old']) and len(matrices['restored']):
        assert not {e['session_key'] for e in cohorts['old']} & {e['session_key'] for e in cohorts['restored']}
        rng = np.random.default_rng(20261029)
        draws = {}
        for k in ['old', 'restored']:
            m = matrices[k]
            weights = rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=2000)
            draws[k] = rates(weights @ m)
        diff = draws['restored'] - draws['old']
        intervals = {name: {'point': float(rates(matrices['restored'].sum(axis=0))[j] - rates(matrices['old'].sum(axis=0))[j]), 'percentile95': [float(x) for x in np.nanquantile(diff[:, j], [0.025, 0.975])], 'valid_draws': int(np.isfinite(diff[:, j]).sum())} for j, name in enumerate(names)}
    result = {'month': month, 'scope': 'Post-test sensitivity on May/June; frozen-policy confirmation on August. Composition change is not causal.', 'cohorts': table, 'restored_minus_old': intervals, 'bootstrap': {'seed': 20261029, 'draws': 2000, 'cluster': 'session', 'groups': 'disjoint old and restored sessions; independent resampling', 'numpy': np.__version__}, 'input_sha256': {'strict_episodes': sha(old_path), 'exact_episodes': sha(new_path), 'source': sha(__file__)}}
    (OUT / f'comparison-{month}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2), flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('month', choices=['202605', '202606', '202608'])
    run(p.parse_args().month)
