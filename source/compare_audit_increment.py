import csv
import hashlib
import importlib.metadata
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import pandera.pandas as pa
B = Path(__file__).resolve().parents[1]
OUT = B / 'build/audit-increment'
PROTOCOL = B / 'source/protocol-audit-increment.json'
RULES = ('schema', 'feature_availability', 'pre_outcome_timing', 'target_agreement', 'missingness', 'task_mapping', 'online_eligibility', 'deployment_version')

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def native_bad(df, predicate, name):
    if df.empty:
        return set()
    schema = pa.DataFrameSchema(checks=pa.Check(predicate, name=name, ignore_na=False))
    try:
        schema.validate(df, lazy=True)
        return set()
    except pa.errors.SchemaErrors as exc:
        fc = exc.failure_cases
        if fc['index'].isna().any():
            raise RuntimeError(f'Non-row Pandera failure in {name}: {fc}') from exc
        return set((int(x) for x in fc['index']))

def structural(df):
    columns = {k: pa.Column(str, nullable=False) for k in ('unit_id', 'target_id', 'window')}
    columns['window'] = pa.Column(str, checks=pa.Check.isin(['prefix', 'checkpoint', 'capped_checkpoint']))
    for k in ('label', 'candidate_label', 'reference_label'):
        columns[k] = pa.Column(float, checks=pa.Check.isin([0.0, 1.0]), nullable=True)
    for k in ('cutoff', 'outcome_position', 'feature_latest_available'):
        columns[k] = pa.Column(float, checks=[pa.Check.ge(-1 if k == 'feature_latest_available' else 0), pa.Check(lambda s: s.dropna().mod(1).eq(0))], nullable=True)
    for k in ('feature_trace_complete', 'intended_pre_outcome', 'outcome_scan_complete'):
        columns[k] = pa.Column(bool)
    schema = pa.DataFrameSchema(columns, unique=['unit_id', 'window'], strict=False)
    schema.validate(df, lazy=True)
    return pd.Series('supported', index=df.index)

def evaluate(df):
    s = {'schema': structural(df)}

    def run(name, known, predicate, applicable=None):
        applicable = pd.Series(True, index=df.index) if applicable is None else applicable
        known = known & applicable
        states = pd.Series('unknown', index=df.index)
        states.loc[~applicable] = 'not_applicable'
        states.loc[known] = 'supported'
        bad = native_bad(df.loc[known], predicate, name)
        states.loc[list(bad)] = 'violated'
        s[name] = states
    run('feature_availability', df.cutoff.notna() & df.feature_latest_available.notna() & df.feature_trace_complete, lambda x: x.feature_latest_available.lt(x.cutoff))
    run('pre_outcome_timing', df.cutoff.notna() & df.outcome_position.notna(), lambda x: x.cutoff.le(x.outcome_position), df.intended_pre_outcome)
    for name, a, b, evidence in [('target_agreement', 'candidate_label', 'reference_label', 'target_evidence'), ('task_mapping', 'target_id', 'source_target_id', 'mapping_evidence'), ('deployment_version', 'deployed_revision', 'reference_revision', 'version_evidence')]:
        run(name, df[a].notna() & df[b].notna() & df[evidence].map(bool), lambda x, a=a, b=b: x[a].eq(x[b]))
    known = df.outcome_scan_complete & ~(df.outcome_position.notna() & df.label.isna())
    run('missingness', known, lambda x: x.outcome_position.notna() | x.label.isna())
    known = df.eligible_at_boundary.notna() & df.reference_eligibility.notna() & df.cutoff.notna() & df.eligibility_evidence.map(bool) & df.eligibility_positions.map(lambda x: x is not None)
    run('online_eligibility', known, lambda x: x.eligible_at_boundary.eq(x.reference_eligibility) & x.apply(lambda r: all((p < r.cutoff for p in r.eligibility_positions)), axis=1))
    return pd.DataFrame(s)[list(RULES)]

def counts(series):
    return dict(Counter(series))

def verdict(states):
    return pd.Series(['violation' if 'violated' in v else 'unknown' if 'unknown' in v else 'supported' for v in states.itertuples(index=False, name=None)], index=states.index)

def compare(path):
    units, reference = ([], [])
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            units.append(r['unit'])
            reference.append({k: r['checks']['full'][k]['state'] for k in RULES})
    df = pd.DataFrame(units)
    for k in ('label', 'candidate_label', 'reference_label', 'cutoff', 'outcome_position', 'feature_latest_available'):
        df[k] = pd.to_numeric(df[k], errors='raise').astype(float)
    states = evaluate(df)
    expected = pd.DataFrame(reference)[list(RULES)]
    disagreements = states.ne(expected)
    assert not disagreements.any().any(), disagreements.sum().to_dict()
    configurations = {'structural': ['schema'], 'availability': list(RULES[:2]), 'timing': list(RULES[:3]), 'source_informed': list(RULES)}
    details = df[['unit_id', 'window']].join(states)
    for name, rules in configurations.items():
        details['configuration_' + name] = verdict(states[rules])
    no_source = df.copy(deep=True)
    for col in ('target_evidence', 'mapping_evidence', 'eligibility_evidence', 'version_evidence'):
        no_source[col] = [[] for _ in no_source.index]
    ablated = evaluate(no_source)
    witnesses, windows = ({}, {})
    for window, indices in df.groupby('window').groups.items():
        sub, d = (states.loc[indices], df.loc[indices])
        timing = sub.pre_outcome_timing.eq('violated')
        extra = sub.target_agreement.eq('violated') & ~timing
        known_extra = sub.target_agreement.eq('violated') & sub.pre_outcome_timing.eq('supported')
        windows[window] = {'records': len(indices), 'rules': {k: counts(sub[k]) for k in RULES}, 'configurations': {k: counts(details.loc[indices, 'configuration_' + k]) for k in configurations}, 'timing_violations_passing_feature_availability': int((timing & sub.feature_availability.eq('supported')).sum()), 'target_violations_outside_timing_violations': int(extra.sum()), 'target_violations_with_supported_timing': int(known_extra.sum()), 'target_violations_lost_after_removing_source_evidence': int((sub.target_agreement.eq('violated') & ablated.loc[indices, 'target_agreement'].eq('unknown')).sum())}
        witnesses[window] = {}
        for label, mask in [('timing_despite_available_features', timing & sub.feature_availability.eq('supported')), ('target_despite_supported_timing', known_extra)]:
            selected = list(mask[mask].index[:2])
            witnesses[window][label] = [{'unit': units[i], 'states': states.loc[i].to_dict()} for i in selected]
    tag = 'jowilder-202402' if 'jowilder' in str(path) else 'aqualab-202608'
    details.to_csv(OUT / (tag + '-states.csv'), index=False)
    return {'input': str(path.relative_to(B)), 'records': len(df), 'unique_units': df.unit_id.nunique(), 'compared_rule_cells': int(states.size), 'core_disagreements': int(disagreements.to_numpy().sum()), 'windows': windows, 'witnesses': witnesses}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text())
    paths = [B / x for x in protocol['inputs']]
    before = {str(p.relative_to(B)): sha(p) for p in paths + [PROTOCOL, Path(__file__), B / 'source/transfer_audit_core.py']}
    env = {p: importlib.metadata.version(p) for p in ['pandera', 'pandas', 'numpy', 'typeguard', 'pydantic']}
    freeze = {'time_utc': datetime.now(timezone.utc).isoformat(), 'design': protocol['design'], 'python': platform.python_version(), 'packages': env, 'sha256': before}
    (OUT / 'execution-inputs.json').write_text(json.dumps(freeze, indent=2) + '\n')
    results = [compare(p) for p in paths]
    semantic = json.loads((B / 'build/dedup-validation/exact/202608/semantic-evidence.json').read_text())
    witnesses = []
    for line in (B / 'build/dedup-validation/exact/202608/semantic-records.jsonl').open():
        r = json.loads(line)
        if not r['split_excluded'] and r['rejection_then_completion'] and (len(witnesses) < 3):
            witnesses.append(r)
    report = {'design': protocol['design'], 'configuration_scope': protocol['configurations'], 'results': results, 'aqualab_semantic_evaluation': semantic['counts']['evaluation'], 'semantic_witnesses': witnesses, 'limits': protocol['claims_excluded'], 'total_records': sum((r['records'] for r in results)), 'total_rule_cells': sum((r['compared_rule_cells'] for r in results)), 'core_disagreements': sum((r['core_disagreements'] for r in results))}
    assert before == {name: sha(B / name) for name in before}
    (OUT / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ['total_records', 'total_rule_cells', 'core_disagreements']}))
if __name__ == '__main__':
    main()
