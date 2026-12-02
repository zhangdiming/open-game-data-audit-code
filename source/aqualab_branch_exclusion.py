import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_official_answers import rows, sha
from summarize_aqualab_dedup import read, counts, rates
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/dedup-validation'
BASE = ROOT / 'build/transfer-validation/aqualab'
DEST = OUT / 'production-branch'
PROTOCOL = ROOT / 'source/protocol-aqualab-branch-exclusion.json'
KEEP = {'production', ''}
NAMES = ['rejection_fraction_all', 'completion_fraction_all', 'unresolved_fraction_all', 'rejection_fraction_resolved']
PRIOR = {'202605': [], '202606': ['202605'], '202608': ['202605', '202606']}

def old_path(month):
    return (BASE / month if month in ('202605', '202606') else OUT / 'strict' / month) / 'episodes.jsonl'

def branches(month):
    seen = defaultdict(set)
    keys = {}
    for r in rows(ROOT / f'cache/aqualab-{month}-events.zip'):
        sid = r['session_id']
        if sid not in keys:
            keys[sid] = hashlib.sha256(sid.encode()).hexdigest()
        seen[keys[sid]].add(r['app_branch'])
    return seen

def comparison(old, new, drop):
    cohorts = {'old': [e for e in old.values() if not e['split_excluded'] and e['session_key'] not in drop], 'restored': [e for k, e in new.items() if k not in old and (not e['split_excluded']) and (e['session_key'] not in drop)], 'combined': [e for e in new.values() if not e['split_excluded'] and e['session_key'] not in drop]}
    matrices = {k: counts(es) for k, es in cohorts.items()}
    table = {}
    for k, m in matrices.items():
        v = m.sum(axis=0)
        table[k] = {'sessions': len(m), 'episodes': int(v.sum()), 'rejection': int(v[0]), 'completion': int(v[1]), 'unresolved': int(v[2]), 'rates': dict(zip(NAMES, [float(x) if np.isfinite(x) else None for x in rates(v)]))}
    intervals = None
    if len(matrices['old']) and len(matrices['restored']):
        rng = np.random.default_rng(20261029)
        draws = {}
        for k in ['old', 'restored']:
            m = matrices[k]
            weights = rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=2000)
            draws[k] = rates(weights @ m)
        diff = draws['restored'] - draws['old']
        intervals = {name: {'point': float(rates(matrices['restored'].sum(axis=0))[j] - rates(matrices['old'].sum(axis=0))[j]), 'percentile95': [float(x) for x in np.nanquantile(diff[:, j], [0.025, 0.975])], 'valid_draws': int(np.isfinite(diff[:, j]).sum())} for j, name in enumerate(NAMES)}
    return (table, intervals)

def semantics(new, records, drop):
    c = Counter()
    for r in records:
        ep = new[r['unit_id']]
        if ep['split_excluded'] or ep['session_key'] in drop:
            continue
        c['episodes'] += 1
        c[r['identity_evidence']] += 1
        c['job_source_present'] += int(r['job_source_present'])
        c['job_declares_multiple_arguments'] += int(r['job_declares_multiple_arguments'])
        c['completed_segments'] += int(ep['completed'])
        c['rejection_then_completion'] += int(r['rejection_then_completion'])
        c['completion_without_recorded_submission'] += int(r['completion_without_recorded_submission'])
        for x in r['rejection_fact_screens']:
            c['rejected_' + x['classification']] += 1
            c['rejected_with_prior_same_fact_submission'] += int(x['prior_same_fact_submission_in_segment'])
    return dict(c)

def split_dependence(month, drop_prior, groups):
    previous = {}
    kept = {}
    for prior in PRIOR[month]:
        g = json.loads((BASE / prior / 'groups.json').read_text())
        previous.update(g)
        kept.update({k: v for k, v in g.items() if k not in drop_prior})
    all_groups = {g['group'] for g in previous.values() if g['group'] is not None}
    kept_groups = {g['group'] for g in kept.values() if g['group'] is not None}
    dependent = [sk for sk, g in groups.items() if (sk in previous or g['group'] in all_groups) and g['group'] is not None and (not (sk in kept or g['group'] in kept_groups))]
    return dependent

def run(month):
    target = DEST / f'{month}.json'
    assert not target.exists(), target
    dest = OUT / 'exact' / month
    audit = json.loads((dest / 'audit.json').read_text())
    assert sha(dest / 'episodes.jsonl') == audit['output_sha256']['episodes.jsonl']
    old = read(old_path(month))
    new = read(dest / 'episodes.jsonl')
    records = [json.loads(x) for x in (dest / 'semantic-records.jsonl').read_text().splitlines()]
    stored = json.loads((OUT / f'comparison-{month}.json').read_text())
    stored_semantics = json.loads((dest / 'semantic-evidence.json').read_text())['counts']['evaluation']
    table, intervals = comparison(old, new, set())
    assert table == stored['cohorts'] and intervals == stored['restored_minus_old'], 'comparison self-check failed'
    assert semantics(new, records, set()) == stored_semantics, 'semantic self-check failed'
    assert table['combined']['rejection'] == audit['evaluation_negative'] and table['combined']['completion'] == audit['evaluation_positive']
    seen = branches(month)
    assert {e['session_key'] for e in new.values()} <= set(seen)
    drop = {sk for sk, b in seen.items() if b - KEEP}
    empty_only = {sk for sk, b in seen.items() if b == {''}}
    cohort_sessions = {e['session_key'] for e in new.values() if not e['split_excluded']}
    table, intervals = comparison(old, new, drop)
    empty_table, empty_intervals = comparison(old, new, drop | empty_only)
    drop_prior = set()
    for prior in PRIOR[month]:
        drop_prior |= {sk for sk, b in branches(prior).items() if b - KEEP}
    groups = json.loads((dest / 'groups.json').read_text())
    dependent = split_dependence(month, drop_prior, groups) if PRIOR[month] else []
    result = {'month': month, 'protocol_sha256': sha(PROTOCOL), 'rule': 'exclude evaluated sessions with any app_branch outside {production, empty}', 'nonproduction_sessions': {'all': len(drop), 'by_branch_set': dict(Counter((' + '.join(sorted(seen[sk])) for sk in drop))), 'evaluated': len(drop & cohort_sessions), 'evaluated_units': sum((1 for e in new.values() if not e['split_excluded'] and e['session_key'] in drop)), 'evaluated_old_units': sum((1 for e in old.values() if not e['split_excluded'] and e['session_key'] in drop)), 'evaluated_restored_units': sum((1 for k, e in new.items() if k not in old and (not e['split_excluded']) and (e['session_key'] in drop)))}, 'cohorts': table, 'restored_minus_old': intervals, 'semantic_evaluation_counts': semantics(new, records, drop), 'empty_branch_only': {'sessions': len(empty_only), 'evaluated': len(empty_only & cohort_sessions), 'cohorts': empty_table, 'restored_minus_old': empty_intervals}, 'split_history': {'prior_nonproduction_sessions': len(drop_prior), 'sessions_excluded_only_by_prior_nonproduction': len(dependent), 'units_in_those_sessions': sum((1 for e in new.values() if e['session_key'] in set(dependent)))}, 'self_check': 'empty exclusion set reproduced stored comparison, audit evaluation counts and semantic evaluation counts exactly', 'bootstrap': {'seed': 20261029, 'draws': 2000, 'cluster': 'session', 'numpy': np.__version__}, 'input_sha256': {'raw': sha(ROOT / f'cache/aqualab-{month}-events.zip'), 'exact_episodes': sha(dest / 'episodes.jsonl'), 'old_episodes': sha(old_path(month)), 'semantic_records': sha(dest / 'semantic-records.jsonl'), 'stored_comparison': sha(OUT / f'comparison-{month}.json'), 'source': sha(__file__)}}
    DEST.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ['nonproduction_sessions', 'split_history']} | {'combined': table['combined'], 'rejection': intervals and intervals['rejection_fraction_all']}, indent=2), flush=True)

def split_check():
    target = DEST / 'split-dependence.json'
    assert not target.exists(), target
    nonprod = {m: {sk for sk, b in branches(m).items() if b - KEEP} for m in PRIOR}
    result = {}
    for month in ['202606', '202608']:
        drop_prior = set().union(*(nonprod[p] for p in PRIOR[month]))
        dependent = set(split_dependence(month, drop_prior, json.loads((OUT / 'exact' / month / 'groups.json').read_text())))
        new = read(OUT / 'exact' / month / 'episodes.jsonl')
        result[month] = {'dependent_sessions': len(dependent), 'dependent_sessions_nonproduction': len(dependent & nonprod[month]), 'units_admitted_under_alternative_rule': sum((1 for e in new.values() if e['session_key'] in dependent - nonprod[month]))}
    result['input_sha256'] = {'protocol': sha(PROTOCOL), 'source': sha(__file__)}
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)

def sessions():
    target = DEST / 'nonproduction-sessions.json'
    assert not target.exists(), target
    result = {'protocol_sha256': sha(PROTOCOL), 'source': sha(__file__), 'months': {m: {sk: sorted(b) for sk, b in sorted(branches(m).items()) if b - KEEP} for m in PRIOR}}
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({m: len(v) for m, v in result['months'].items()}), flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('month', choices=['202605', '202606', '202608', 'split-check', 'sessions'])
    a = p.parse_args()
    split_check() if a.month == 'split-check' else sessions() if a.month == 'sessions' else run(a.month)
