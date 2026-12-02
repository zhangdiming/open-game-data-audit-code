import ast
import csv
import hashlib
import json
import math
import time
import zipfile
from collections import Counter
from pathlib import Path
from audit_official_answers import literal, sha
from jowilder_log_order import rows, REPORTS, FILE_ORDER_ANSWERS
from build_target_contract import BRANCH_COMMANDS, branch_at, compile_rules, feedback
from transfer_audit_core import PrefixAccumulator
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'cache'
OUT = ROOT / 'build/transfer-validation/jowilder'
PROTOCOL = ROOT / 'source/protocol-transfer-validation.json'
EVENTS = [f'CUSTOM.{i}' for i in range(31)]
EVENT_INDEX = {name: i for i, name in enumerate(EVENTS)}
FEATURES = [f'log_count_custom_{i}' for i in range(31)] + ['log_count_other', 'log_total_events', 'log_distinct_levels', 'last_numeric_level']
REVISIONS = {'202401': 'df72162', '202402': 'e74c4cb'}

def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)

def write_csv(path, records, fields):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
    temp.replace(path)

def snapshot(s):
    assert sum(s['counts']) == s['n']
    legacy = [math.log1p(x) for x in s['counts']] + [math.log1p(s['n']), math.log1p(len(s['levels'])), s['level']]
    current = list(s['accumulator'].snapshot())
    assert current == legacy
    return current

def compare_records(aa):
    result = Counter()
    for a in aa:
        result['records'] += 1
        if a['feedback'] is None:
            result['unknown_feedback'] += 1
            continue
        result[f"reference_{a['candidate']}_feedback_{a['feedback']}"] += 1
        if a['candidate'] != a['feedback']:
            result['reference_disagreement'] += 1
        if a['click'] is None:
            result['missing_click'] += 1
        else:
            result[f"click_{a['click']}_feedback_{a['feedback']}"] += 1
            if a['click'] != a['feedback']:
                result['click_disagreement'] += 1
    return dict(result)

def build(month, rules, mapping):
    started = time.monotonic()
    dest = OUT / month
    dest.mkdir(parents=True, exist_ok=True)
    assert not (dest / 'audit.json').exists(), 'Completed release is immutable'
    raw = CACHE / f'jowilder-{month}-events.zip'
    published = CACHE / f'jowilder-{month}-session-features.zip'
    for p in [raw, published]:
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None
    official = {r['SessionID']: [ast.literal_eval(r[f'Q{q}_QuestionAnswers']) for q in range(19)] for r in rows(published)}
    feedback_commands = {}
    for q, rule in rules.items():
        for y, name in [(0, 'failure_commands'), (1, 'success_commands')]:
            for command in rule[name]:
                assert command not in feedback_commands
                feedback_commands[command] = (q, y)
    state = {}
    versions = Counter()
    event_counts = Counter()
    unmapped = Counter()
    index_decreases = 0
    for r in rows(raw):
        sid = r['session_id']
        event = r['event_name']
        versions[r['log_version']] += 1
        event_counts[event] += 1
        s = state.setdefault(sid, {'n': 0, 'counts': [0] * 32, 'levels': set(), 'level': -1, 'last_index': -1, 'current': [None] * 19, 'pending': [None] * 19, 'last_click': [None] * 19, 'answers': [[] for _ in range(19)], 'trigger': {}, 'prefix': {}, 'checkpoint': {}, 'cp_features': {}, 'first_feedback': {}, 'branch_history': [], 'branch_at_trigger': {}, 'accumulator': PrefixAccumulator(tuple(EVENTS))})
        pos = s['n']
        idx = int(r['index'])
        index_decreases += idx < s['last_index']
        s['last_index'] = idx
        gs = json.loads(r['game_state'])
        level = gs.get('level')
        e = None
        if event in ('CUSTOM.11', 'CUSTOM.20', 'CUSTOM.0'):
            e = json.loads(r['event_data'])
        if event in ('CUSTOM.11', 'CUSTOM.20'):
            assert r['log_version'] == '10', r['log_version']
            cmd = e.get('cur_cmd_type')
            fqid = e.get('cur_cmd_fqid')
            mapped = None
            if cmd == 1:
                if fqid in BRANCH_COMMANDS:
                    s['branch_history'].append((pos, BRANCH_COMMANDS[fqid]))
                if fqid in feedback_commands:
                    q, y = feedback_commands[fqid]
                    s['first_feedback'].setdefault(q, (pos, y, fqid, event))
            if cmd == 2:
                lookup = f'{fqid}{level}'
                if lookup not in mapping:
                    unmapped[lookup] += 1
                else:
                    mapped = mapping[lookup]
                    if mapped not in s['trigger']:
                        s['trigger'][mapped] = pos
                        s['prefix'][mapped] = snapshot(s)
                        s['branch_at_trigger'][mapped] = branch_at(s['branch_history'], pos)
                    if event == 'CUSTOM.11' and e.get('interacted_fqid'):
                        s['last_click'][mapped] = e['interacted_fqid']
            if cmd != 2 or mapped is not None:
                for q in range(19):
                    if event == 'CUSTOM.20':
                        valid = s['current'][q] == q and q in (10, 16)
                    else:
                        if cmd == 2:
                            s['current'][q] = mapped
                        valid = s['current'][q] == q
                    if not valid:
                        continue
                    if event == 'CUSTOM.20' and s['pending'][q] and fqid:
                        s['pending'][q] = e.get('interacted_fqid')
                        continue
                    if cmd == 2:
                        s['current'][q] = mapped
                        s['pending'][q] = e.get('interacted_fqid')
                    elif cmd == 1 and s['pending'][q]:
                        a = s['pending'][q]
                        click = s['last_click'][q]
                        s['answers'][q].append({'answer': a, 'position': pos, 'candidate': int(a in rules[q]['accepted']), 'feedback': feedback(rules[q], fqid), 'click': int(click in rules[q]['accepted']) if click else None})
                        s['pending'][q] = None
                        s['last_click'][q] = None
        s['accumulator'].observe(event, level, pos)
        s['counts'][EVENT_INDEX.get(event, 31)] += 1
        s['n'] += 1
        if isinstance(level, (int, float)) and (not isinstance(level, bool)):
            assert math.isfinite(level)
            s['levels'].add(level)
            s['level'] = level
        if event == 'CUSTOM.0':
            assert e['type'] == 'checkpoint'
            cp = e['fqid']
            if cp not in s['checkpoint']:
                s['checkpoint'][cp] = pos
                s['cp_features'][cp] = snapshot(s)
    assert not unmapped and (not index_decreases)
    assert set(state) == set(official)
    targets = []
    prefix_rows = []
    cp_rows = []
    trigger_rows = []
    coverage = Counter()
    eligibility = Counter()
    timing = Counter()
    matched = 0
    first = []
    all_answers = []
    per_q = {}
    branch_checks = 0
    direct_vs_append = Counter()
    file_matches = 0
    order_differences = Counter()
    order_examples = []
    file_differences = Counter()
    for q in range(19):
        per_q[q] = {'first': [], 'all': []}
    for sid, s in sorted(state.items()):
        sk = hashlib.sha256(sid.encode()).hexdigest()
        branch_end = branch_at(s['branch_history'])
        for q in range(19):
            aa = s['answers'][q]
            file_answers = FILE_ORDER_ANSWERS[raw.name][sid][q]
            file_matches += file_answers == official[sid][q]
            if file_answers != official[sid][q]:
                file_differences[str(q)] += 1
            sequence_answers = [a['answer'] for a in aa]
            matched += sequence_answers == official[sid][q]
            if sequence_answers != official[sid][q]:
                order_differences[str(q)] += 1
                if len(order_examples) < 20:
                    order_examples.append({'session_key': sk, 'question': q, 'published': official[sid][q], 'sequence_order': sequence_answers})
            trigger = s['trigger'].get(q)
            observed = s['first_feedback'].get(q)
            if trigger is not None:
                assert s['branch_at_trigger'][q] == branch_at(s['branch_history'], trigger)
                branch_checks += 1
            if branch_end == 'conflict' and q in (2, 3):
                cov = 'branch_conflict'
            elif aa:
                cov = 'answer_observed'
            elif trigger is not None:
                cov = 'command_observed_no_answer'
            elif q in (2, 3) and isinstance(branch_end, int):
                cov = 'selected_branch_not_observed' if branch_end == q else 'other_branch_not_selected'
            else:
                cov = 'not_observed_unknown_reach'
            coverage[cov] += 1
            chapter = 'chap1_finale_c' if q < 4 else 'chap2_finale_c' if q < 14 else 'chap4_finale_c'
            cp = s['checkpoint'].get(chapter)
            reasons = []
            if observed is None:
                reasons.append('no_observed_feedback')
            if trigger is None:
                reasons.append('no_question_trigger')
            if cp is None:
                reasons.append('no_checkpoint')
            if observed is not None and trigger is not None and (observed[0] <= trigger):
                reasons.append('feedback_not_after_trigger')
            status = 'eligible' if not reasons else ';'.join(reasons)
            eligibility[status] += 1
            record = {'session_key': sk, 'question': q, 'coverage_state': cov, 'branch_at_trigger': s['branch_at_trigger'].get(q), 'branch_at_session_end': branch_end, 'trigger_position': trigger, 'checkpoint_position': cp, 'first_feedback_position': observed[0] if observed else None, 'y': observed[1] if observed else None, 'feedback_command': observed[2] if observed else None, 'feedback_source_event': observed[3] if observed else None, 'eligibility': status, 'extracted_answer_count': len(aa), 'first_candidate': aa[0]['candidate'] if aa else None, 'first_append_feedback': aa[0]['feedback'] if aa else None, 'first_append_position': aa[0]['position'] if aa else None, 'first_companion_click': aa[0]['click'] if aa else None, 'branch_witness_positions': json.dumps([p for p, _ in s['branch_history'] if trigger is not None and p < trigger]), 'source_index_order_valid': index_decreases == 0, 'published_sequence_list_agreement': sequence_answers == official[sid][q], 'published_first_candidate': int(official[sid][q][0] in rules[q]['accepted']) if official[sid][q] else None}
            targets.append(record)
            if trigger is not None:
                trigger_rows.append({'session_key': sk, 'question': q, 'y': observed[1] if observed else None, **dict(zip(FEATURES, s['prefix'][q]))})
            if aa:
                first.append(aa[0])
                all_answers.extend(aa)
                per_q[q]['first'].append(aa[0])
                per_q[q]['all'].extend(aa)
                if observed is None:
                    direct_vs_append['no_direct_feedback'] += 1
                else:
                    direct_vs_append['same_position' if observed[0] == aa[0]['position'] else 'earlier_feedback' if observed[0] < aa[0]['position'] else 'later_feedback'] += 1
                    direct_vs_append['same_label' if observed[1] == aa[0]['feedback'] else 'different_label'] += 1
            if status == 'eligible':
                base = {'session_key': sk, 'question': q, 'y': observed[1]}
                prefix_rows.append({**base, **dict(zip(FEATURES, s['prefix'][q]))})
                cp_rows.append({**base, **dict(zip(FEATURES, s['cp_features'][chapter]))})
                timing[f"{rules[q]['level']}_feedback_already_recorded" if observed[0] <= cp else f"{rules[q]['level']}_feedback_not_yet_recorded"] += 1
    for name, records, fields in [('targets.csv', targets, list(targets[0])), ('prefix-features.csv', prefix_rows, ['session_key', 'question', 'y', *FEATURES]), ('checkpoint-features.csv', cp_rows, ['session_key', 'question', 'y', *FEATURES]), ('trigger-features.csv', trigger_rows, ['session_key', 'question', 'y', *FEATURES])]:
        write_csv(dest / name, records, fields)
    report = {'month': month, 'events': sum(event_counts.values()), 'sessions': len(state), 'log_versions': dict(versions), 'export_order': REPORTS[raw.name], 'event_counts': dict(event_counts), 'index_decreases': index_decreases, 'unmapped_commands': dict(unmapped), 'exact_answer_lists': matched, 'coverage': dict(coverage), 'prefix_branch_checks': branch_checks, 'file_order_exact_answer_lists': file_matches, 'sequence_order_list_disagreements': dict(order_differences), 'file_order_list_disagreements': dict(file_differences), 'order_difference_examples': order_examples, 'first_answers': compare_records(first), 'all_answers': compare_records(all_answers), 'per_question': {q: {k: compare_records(v) for k, v in data.items()} for q, data in per_q.items()}, 'direct_feedback_vs_first_append': dict(direct_vs_append), 'eligibility': dict(eligibility), 'first_feedback_observed': sum((t['y'] is not None for t in targets)), 'eligible_rows': len(prefix_rows), 'eligible_sessions': len({r['session_key'] for r in prefix_rows}), 'checkpoint_feedback_availability': dict(timing), 'features': FEATURES, 'numeric_level_missing_sentinel': -1, 'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [PROTOCOL, Path(__file__), raw, published]}, 'core_sha256': sha(ROOT / 'source/transfer_audit_core.py'), 'output_sha256': {p.name: sha(p) for p in [dest / 'targets.csv', dest / 'prefix-features.csv', dest / 'checkpoint-features.csv', dest / 'trigger-features.csv']}, 'seconds': time.monotonic() - started}
    write_json(dest / 'audit.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ['per_question', 'event_counts', 'features', 'input_sha256', 'output_sha256']}), flush=True)
    return (report, {hashlib.sha256(sid.encode()).hexdigest() for sid in state})
