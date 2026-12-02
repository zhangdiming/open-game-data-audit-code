import importlib.metadata
import json
import platform
from collections import Counter
import pandas as pd
from compare_audit_increment import B, RULES, evaluate, sha
D = B / 'build/shadowspect'

def main():
    path = D / 'confirmation/units.jsonl'
    before = {str(p.relative_to(B)): sha(p) for p in [path, B / 'source/compare_audit_increment.py', B / 'source/transfer_audit_core.py']}
    units, reference, families = ([], [], [])
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            units.append(r['unit'])
            reference.append(r['states'])
            families.append(r['family'])
    df = pd.DataFrame(units)
    for k in ('label', 'candidate_label', 'reference_label', 'cutoff', 'outcome_position', 'feature_latest_available'):
        df[k] = pd.to_numeric(df[k], errors='raise').astype(float)
    states = evaluate(df)
    expected = pd.DataFrame(reference)[list(RULES)]
    disagreements = states.ne(expected)
    fam = pd.Series(families)
    report = {'input': str(path.relative_to(B)), 'records': len(df), 'unique_units': int(df.unit_id.nunique()), 'compared_rule_cells': int(states.size), 'core_disagreements': int(disagreements.to_numpy().sum()), 'disagreements_by_rule': {k: int(v) for k, v in disagreements.sum().items() if v}, 'states_by_family': {f: {k: dict(Counter(states.loc[fam.eq(f), k])) for k in RULES} for f in sorted(fam.unique())}, 'python': platform.python_version(), 'packages': {p: importlib.metadata.version(p) for p in ['pandera', 'pandas', 'numpy']}, 'sha256': before, 'scope': 'Same-evidence implementation agreement; predicates are not a discovery test'}
    assert before == {name: sha(B / name) for name in before}
    (D / 'confirmation/pandera-agreement.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('records', 'compared_rule_cells', 'core_disagreements')}))
if __name__ == '__main__':
    main()
