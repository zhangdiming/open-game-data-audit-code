import argparse
import json
from pathlib import Path
import numpy as np
from audit_official_answers import sha
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/dedup-validation'

def run(month):
    result = json.loads((OUT / f'comparison-{month}.json').read_text())
    baseline = (ROOT / 'build/transfer-validation/aqualab' / month if month in ('202605', '202606') else OUT / 'strict' / month) / 'episodes.jsonl'
    old = {e['unit_id']: e for e in map(json.loads, baseline.read_text().splitlines())}
    new = {e['unit_id']: e for e in map(json.loads, (OUT / 'exact' / month / 'episodes.jsonl').read_text().splitlines())}
    groups = {'old': [e for e in old.values() if not e['split_excluded']], 'restored': [e for k, e in new.items() if k not in old and (not e['split_excluded'])], 'combined': [e for e in new.values() if not e['split_excluded']]}
    names = ['rejection_fraction_all', 'completion_fraction_all', 'unresolved_fraction_all', 'rejection_fraction_resolved']
    max_error = 0.0
    matrices = {}

    def rates(v):
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.array([v[0] / sum(v), v[1] / sum(v), v[2] / sum(v), v[0] / (v[0] + v[1])])
    for name, es in groups.items():
        totals = np.array([sum((e['label'] == 0 for e in es)), sum((e['label'] == 1 for e in es)), sum((e['label'] is None for e in es))])
        expected = result['cohorts'][name]
        assert len(es) == expected['episodes']
        for label, num in zip(['rejection', 'completion', 'unresolved'], totals):
            assert expected[label] == num
        for label, value in zip(names, rates(totals)):
            if np.isfinite(value):
                max_error = max(max_error, abs(value - expected['rates'][label]))
            else:
                assert expected['rates'][label] is None
        by = {}
        for e in es:
            by.setdefault(e['session_key'], []).append(e['label'])
        matrices[name] = np.array([[ls.count(0), ls.count(1), ls.count(None)] for ls in by.values()])
    if result['restored_minus_old'] is not None:
        rng = np.random.default_rng(20261029)
        draws = {}
        for name in ['old', 'restored']:
            m = matrices[name]
            w = rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=2000)
            draws[name] = np.stack([rates(m[np.repeat(np.arange(len(m)), row)].sum(axis=0)) for row in w])
        delta = draws['restored'] - draws['old']
        for j, name in enumerate(names):
            expected = result['restored_minus_old'][name]
            maximum = float(np.max(abs(np.nanquantile(delta[:, j], [0.025, 0.975]) - expected['percentile95'])))
            max_error = max(max_error, maximum)
            assert np.isfinite(delta[:, j]).sum() == expected['valid_draws']
    else:
        assert not len(matrices['old']) or not len(matrices['restored'])
    assert max_error < 1e-12
    verification = {'month': month, 'status': 'passed', 'maximum_rate_or_interval_error': float(max_error), 'input_sha256': {'comparison': sha(OUT / f'comparison-{month}.json'), 'verifier': sha(__file__)}}
    (OUT / f'comparison-verification-{month}.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps(verification), flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('month', choices=['202605', '202606', '202608'])
    run(p.parse_args().month)
