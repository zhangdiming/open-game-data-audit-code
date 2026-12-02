import argparse
import ast
import csv
import datetime
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from audit_official_answers import literal, sha
from build_target_contract import compile_rules
from jowilder_transfer_adapter import build, write_json, write_csv
from transfer_audit_core import audit, verdict_stratum
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'cache'
OUT = ROOT / 'build/transfer-validation'
REVS = {'202401': 'df72162', '202402': 'e74c4cb'}

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def verify_core():
    freeze = json.loads((OUT / 'core-freeze.json').read_text())
    for p, h in freeze['source_sha256'].items():
        assert sha(ROOT / p) == h, p

class APIrename(ast.NodeTransformer):
    names = {'ExtractorParameters': 'GeneratorParameters', '_extractFromEvent': '_updateFromEvent', '_extractFromFeatureData': '_updateFromFeatureData', '_getEventDependencies': '_eventFilter', '_getFeatureDependencies': '_featureFilter'}

    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None

    def visit_Name(self, node):
        node.id = self.names.get(node.id, node.id)
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.name = self.names.get(node.name, node.name)
        return node

def normalized(path):
    return ast.dump(APIrename().visit(ast.parse(path.read_text(encoding='utf-8'))), include_attributes=False)

def source_check():
    verify_core()
    report = {'created_utc': now(), 'normalization': APIrename.names, 'normalization_scope': 'Remove import declarations and rename inspected framework API symbols; retain all function bodies, constants, branches and annotations otherwise', 'comparisons': {}, 'commits': {}}
    for rev in REVS.values():
        commit = json.loads((CACHE / f'ogd-commit-{rev}.json').read_text())['sha']
        report['commits'][rev] = commit
        for name in ['QuestionAnswers', 'Enumerators', 'PerCountFeature']:
            p = CACHE / f'ogd-{name}-{rev}.py'
            ref = CACHE / f'ogd-{name}-0be246f.py'
            equal = normalized(p) == normalized(ref)
            report['comparisons'][f'{name}-{rev}'] = {'normalized_ast_equal': equal, 'sha256': sha(p), 'reference_sha256': sha(ref)}
            assert equal, (name, rev)
    report['deployed_game_revision'] = 'unknown; historical script agreement is conditional evidence'
    write_json(OUT / 'jowilder-source-compatibility.json', report)
    return report

def freeze_adapter():
    verify_core()
    assert not (OUT / 'jowilder-adapter-freeze.json').exists()
    assert (OUT / 'jowilder/202401/audit.json').exists(), 'Validate development release first'
    assert not (OUT / 'jowilder/202402/audit.json').exists(), 'Held-out outcomes already opened'
    paths = ['source/jowilder_transfer_adapter.py', 'source/run_transfer_jowilder.py', 'source/jowilder_log_order.py', 'cache/ogd-Event-df72162.py', 'source/build_target_contract.py', 'source/audit_official_answers.py', 'source/train_transfer_jowilder.py', 'source/boundary_utils.py', 'source/verify_transfer_jowilder.py', 'build/transfer-validation/jowilder-source-compatibility.json', 'build/transfer-validation/core-freeze.json']
    for rev in REVS.values():
        paths.extend((f'cache/ogd-{n}-{rev}.py' for n in ['QuestionAnswers', 'Enumerators', 'PerCountFeature']))
    paths.extend((f'cache/jowilder-{m}-{k}.zip' for m in REVS for k in ['events', 'session-features']))
    mapping = literal('_answer_fqid_to_q_num', CACHE / 'ogd-Enumerators-df72162.py')
    _, files = compile_rules(mapping)
    paths.extend(('cache/' + n for n, _ in files))
    receipt = {'created_utc': now(), 'phase': 'after January development, before February outcome scan', 'input_and_code_sha256': {p: sha(ROOT / p) for p in paths}, 'rule_changes_from_development': ['January export has nonmonotone file row order; use documented unique EventSequenceIndex within each session. Reject ambiguous duplicate indices or reopened session blocks. Core unchanged.', 'Quantify published-list disagreement under file and documented sequence order; neither order is assumed to reproduce every released list. This source-pipeline discrepancy is retained, not silently repaired. First explicit feedback remains the independently defined operational prediction target.'], 'target_scope': 'first recorded explicit feedback; first saved choice checked separately against corresponding feedback'}
    write_json(OUT / 'jowilder-adapter-freeze.json', receipt)
    return receipt

def verify_adapter():
    verify_core()
    f = json.loads((OUT / 'jowilder-adapter-freeze.json').read_text())
    for p, h in f['input_and_code_sha256'].items():
        assert sha(ROOT / p) == h, p

def value(row, key):
    return None if row[key] == '' else int(row[key])

def normalized_units(month):
    with (OUT / f'jowilder/{month}/targets.csv').open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            t = value(r, 'trigger_position')
            if t is None:
                continue
            cp = value(r, 'checkpoint_position')
            q = int(r['question'])
            branch = r['branch_at_trigger']
            eligible = branch == str(q) if q in (2, 3) and branch in ('2', '3') else None if q in (2, 3) else True
            for window, cutoff in [('prefix', t), ('checkpoint', cp + 1 if cp is not None else None), ('capped_checkpoint', min(cp + 1, t) if cp is not None else None)]:
                unit = {'unit_id': r['session_key'] + ':' + str(q), 'target_id': str(q), 'window': window, 'label': value(r, 'y'), 'cutoff': cutoff, 'feature_latest_available': cutoff - 1 if cutoff is not None else None, 'feature_trace_complete': r['source_index_order_valid'] == 'True', 'outcome_position': value(r, 'first_feedback_position'), 'intended_pre_outcome': True, 'candidate_label': value(r, 'first_candidate'), 'reference_label': value(r, 'first_append_feedback'), 'target_evidence': ['historical-script accepted choices and matching explicit feedback command'], 'outcome_scan_complete': True, 'source_target_id': str(q), 'mapping_evidence': ['exact normalized source mapping ' + REVS[month]], 'eligible_at_boundary': eligible, 'reference_eligibility': eligible, 'eligibility_positions': json.loads(r['branch_witness_positions']) if q in (2, 3) else [], 'eligibility_evidence': ['observed branch commands before question trigger'] if q in (2, 3) else ['unconditional task in inspected script'], 'deployed_revision': None, 'reference_revision': 'b4d2be9cdf111969e6b193e5525a7a37a0544ff1', 'version_evidence': [], 'trigger_position': t, 'session_key': r['session_key']}
                yield unit

def run_audit(month):
    verify_core()
    if month == '202402':
        verify_adapter()
    dest = OUT / f'jowilder/{month}'
    assert not (dest / 'contract-audit.json').exists()
    counts = defaultdict(Counter)
    units = {}
    n = 0
    with (dest / 'contract-records.jsonl').open('w', encoding='utf-8') as f:
        for unit in normalized_units(month):
            n += 1
            checks = {mode: audit(unit, mode) for mode in ['generic', 'boundary', 'full']}
            f.write(json.dumps({'unit': unit, 'checks': checks}, ensure_ascii=False) + '\n')
            for mode, cs in checks.items():
                for rule, v in cs.items():
                    counts[unit['window'] + '/' + mode + '/' + rule][v['state']] += 1
            old = units.setdefault(unit['unit_id'], {})
            old.update({unit['window'] + '/' + k: v for k, v in checks['full'].items()})
    groups = defaultdict(list)
    for key, checks in units.items():
        groups[verdict_stratum(checks)].append(key)
    sample = []
    for group, limit in [('violation', 80), ('supported', 80), ('unknown', 40)]:
        keys = sorted(groups[group], key=lambda k: hashlib.sha256(('20261026:' + month + ':' + k).encode()).hexdigest())
        for key in keys[:limit]:
            sample.append({'unit_id': key, 'stratum': group, 'stratum_population': len(keys), 'sample_size': min(limit, len(keys)), 'inclusion_probability': min(limit, len(keys)) / len(keys)})
    write_csv(dest / 'reference-sample.csv', sample, ['unit_id', 'stratum', 'stratum_population', 'sample_size', 'inclusion_probability'])
    report = {'month': month, 'unit_window_records': n, 'triggered_units': len(units), 'counts': {k: dict(v) for k, v in counts.items()}, 'reference_sample_strata': {k: len(v) for k, v in groups.items()}, 'reference_sample_rows': len(sample), 'reference_annotation_status': 'pending; automated rule outputs are not reference truth', 'source_binding': 'schema/extractor verified; deployed game revision unresolved', 'core_sha256': sha(ROOT / 'source/transfer_audit_core.py'), 'outputs_sha256': {p.name: sha(p) for p in [dest / 'contract-records.jsonl', dest / 'reference-sample.csv']}}
    write_json(dest / 'contract-audit.json', report)
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['sources', 'build', 'freeze', 'audit'])
    p.add_argument('--month', choices=list(REVS))
    args = p.parse_args()
    if args.action == 'sources':
        r = source_check()
    elif args.action == 'freeze':
        r = freeze_adapter()
    elif args.action == 'audit':
        r = run_audit(args.month)
    else:
        verify_core()
        if args.month == '202402':
            verify_adapter()
        mapping = literal('_answer_fqid_to_q_num', CACHE / f'ogd-Enumerators-{REVS[args.month]}.py')
        rules, _ = compile_rules(mapping)
        r, _ = build(args.month, rules, mapping)
    print(json.dumps(r, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
