import ast
import csv
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from audit_official_answers import literal, rows, sha
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'cache'
BRANCH_COMMANDS = {'tunic.capitol_0.hall.boss.chap1_finale_slipfirst_0': 2, 'tunic.capitol_0.hall.boss.chap1_finale_plaquefirst_0': 3}

def branch_at(history, cutoff=None):
    seen = {q for pos, q in history if cutoff is None or pos < cutoff}
    return next(iter(seen)) if len(seen) == 1 else 'conflict' if seen else None

def compile_rules(mapping):
    files = [('jowilder-b4d2be9-chap1-wildcard.meta', 4), ('jowilder-b4d2be9-chap2-wildcard.meta', 12), ('jowilder-b4d2be9-chap2-teddy-wildcard.meta', 12), ('jowilder-b4d2be9-chap4-wildcard.meta', 22)]
    result = {}
    for name, level in files:
        text = (CACHE / name).read_text(encoding='utf-8')
        commands = text.split('tmp_wildcard.commands = [', 1)[1].split('];', 1)[0]
        parsed = []
        for line in commands.splitlines():
            if '{ command:' not in line:
                continue
            if 'command:FINALE_WILDCARD_COMMAND_SPEAK' in line:
                parsed.append({'kind': 'speak', 'fqid': re.search('speak_fqid:"([^"]+)"', line)[1]})
            elif 'command:FINALE_WILDCARD_COMMAND_NOTEBOOK' in line:
                entry = re.search('entry_fqid:"([^"]+)"', line)[1]
                fail = re.findall('"([^"]+)"', re.search('fail:\\[(.*?)\\]', line)[1])
                parsed.append({'kind': 'question', 'entry': entry, 'fail': fail, 'q': mapping[f'{entry}{level}']})
            else:
                raise ValueError(line)
        for i, c in enumerate(parsed):
            if c['kind'] != 'question':
                continue
            assert parsed[i + 1]['kind'] == 'speak'
            accepted = [c['entry']]
            success = [parsed[i + 1]['fqid']]
            if c['entry'] == 'HACKME':
                assert 'self.commands.splice(7,3)' in text and 'self.commands.splice(4,3)' in text
                accepted = ['tunic.entry_cleanerslip', 'tunic.entry_basketballplaque']
                success = list(BRANCH_COMMANDS)
                assert all((x in text for x in success))
            result[c['q']] = {'accepted': accepted, 'failure_commands': c['fail'], 'success_commands': success, 'level': level, 'game_script': name}
    assert set(result) == set(range(19))
    return (result, files)

def feedback(rule, command):
    if command in rule['failure_commands']:
        return 0
    if command in rule['success_commands']:
        return 1
    return None

def main():
    started = time.monotonic()
    out = ROOT / 'build/target-contract'
    out.mkdir(exist_ok=True)
    contract = ROOT / 'source/target-contract.json'
    mapping = literal('_answer_fqid_to_q_num', CACHE / 'ogd-Enumerators-0be246f.py')
    rules, game_files = compile_rules(mapping)
    official = {r['SessionID']: [ast.literal_eval(r[f'Q{q}_QuestionAnswers']) for q in range(19)] for r in rows(CACHE / 'jowilder-202410-session-features.zip')}
    states = {}
    unmapped = Counter()
    for r in rows(CACHE / 'jowilder-202410-events.zip'):
        sid = r['session_id']
        event = r['event_name']
        s = states.setdefault(sid, {'position': -1, 'current': [None] * 19, 'pending': [None] * 19, 'answers': [[] for _ in range(19)], 'last_click': [None] * 19, 'trigger': {}, 'branch_at_trigger': {}, 'branch_history': [], 'checkpoints': {}})
        s['position'] += 1
        pos = s['position']
        if event not in ('CUSTOM.0', 'CUSTOM.11', 'CUSTOM.20'):
            continue
        assert r['log_version'] == '10'
        e = json.loads(r['event_data'])
        if event == 'CUSTOM.0':
            assert e['type'] == 'checkpoint'
            s['checkpoints'].setdefault(e['fqid'], pos)
            continue
        level = json.loads(r['game_state'])['level']
        cmd = e.get('cur_cmd_type')
        fqid = e.get('cur_cmd_fqid')
        if cmd == 1 and fqid in BRANCH_COMMANDS:
            s['branch_history'].append((pos, BRANCH_COMMANDS[fqid]))
        mapped = None
        if cmd == 2:
            lookup = f'{fqid}{level}'
            if lookup not in mapping:
                unmapped[lookup] += 1
                continue
            mapped = mapping[lookup]
            if event == 'CUSTOM.11' and e.get('interacted_fqid'):
                s['last_click'][mapped] = {'answer': e['interacted_fqid'], 'position': pos}
            if mapped not in s['trigger']:
                s['trigger'][mapped] = pos
                s['branch_at_trigger'][mapped] = branch_at(s['branch_history'])
        for q in range(19):
            if event == 'CUSTOM.20':
                valid = s['current'][q] == q and q in (10, 16)
            else:
                if cmd == 2:
                    s['current'][q] = mapped
                valid = s['current'][q] == q
            if not valid:
                continue
            if event == 'CUSTOM.20' and s['pending'][q] and s['pending'][q]['answer'] and fqid:
                s['pending'][q] = {'answer': e.get('interacted_fqid'), 'source_position': pos, 'source_event': event, 'source_command': fqid}
                continue
            if cmd == 2:
                s['current'][q] = mapped
                s['pending'][q] = {'answer': e.get('interacted_fqid'), 'source_position': pos, 'source_event': event, 'source_command': fqid}
            elif cmd == 1 and s['pending'][q] and s['pending'][q]['answer']:
                click = s['last_click'][q]
                a = {**s['pending'][q], 'append_position': pos, 'feedback_command': fqid, 'candidate_accepted': int(s['pending'][q]['answer'] in rules[q]['accepted']), 'feedback_accepted': feedback(rules[q], fqid), 'last_click_answer': click['answer'] if click else None, 'last_click_position': click['position'] if click else None, 'last_click_accepted': int(click['answer'] in rules[q]['accepted']) if click else None}
                s['answers'][q].append(a)
                s['pending'][q] = None
                s['last_click'][q] = None
    assert set(states) == set(official) and (not unmapped)
    records = []
    first_audit = Counter()
    all_audit = Counter()
    coverage = Counter()
    by_question = {}
    mismatches = []
    branch_prefix = Counter()
    checkpoint = Counter()
    exact_replay = 0
    prefix_checks = 0
    ledger = []
    for q in range(19):
        by_question[q] = {'answers': 0, 'first_accepted': 0, 'last_accepted': 0, 'first_feedback_known': 0, 'first_disagreement': 0}
    for sid, s in sorted(states.items()):
        final_branch = branch_at(s['branch_history'])
        for q in range(19):
            answers = s['answers'][q]
            trigger = s['trigger'].get(q)
            assert [a['answer'] for a in answers] == official[sid][q]
            exact_replay += 1
            prefix_branch = s['branch_at_trigger'].get(q)
            if trigger is not None:
                assert prefix_branch == branch_at(s['branch_history'], trigger)
                prefix_checks += 1
            if final_branch == 'conflict' and q in (2, 3):
                status = 'branch_conflict'
            elif answers:
                status = 'answer_observed'
            elif trigger is not None:
                status = 'command_observed_no_answer'
            elif q in (2, 3) and isinstance(final_branch, int):
                status = 'selected_branch_not_observed' if final_branch == q else 'other_branch_not_selected'
            else:
                status = 'not_observed_unknown_reach'
            coverage[status] += 1
            if q in (2, 3) and trigger is not None:
                branch_prefix['selected' if prefix_branch == q else 'unknown' if prefix_branch is None else 'conflict_or_opposite'] += 1
            ck = 'chap1_finale_c' if q < 4 else 'chap2_finale_c' if q < 14 else 'chap4_finale_c'
            cp = s['checkpoints'].get(ck)
            first = answers[0] if answers else None
            last = answers[-1] if answers else None
            rec = {'session_key': hashlib.sha256(sid.encode()).hexdigest(), 'ogd_question': q, 'coverage_state': status, 'trigger_position': trigger, 'branch_at_trigger': prefix_branch, 'branch_at_session_end': final_branch, 'first_answer': first['answer'] if first else None, 'first_source_position': first['source_position'] if first else None, 'first_append_position': first['append_position'] if first else None, 'first_candidate_accepted': first['candidate_accepted'] if first else None, 'first_feedback_accepted': first['feedback_accepted'] if first else None, 'first_feedback_command': first['feedback_command'] if first else None, 'last_candidate_accepted': last['candidate_accepted'] if last else None, 'answer_count': len(answers), 'checkpoint_position': cp}
            records.append(rec)
            if first:
                assert trigger is not None and trigger <= first['source_position'] <= first['append_position']
                if cp is not None:
                    checkpoint[f"{rules[q]['level']}_label_already_recorded" if first['append_position'] <= cp else f"{rules[q]['level']}_label_not_yet_recorded"] += 1
                else:
                    checkpoint[f"{rules[q]['level']}_checkpoint_absent"] += 1
                bq = by_question[q]
                bq['answers'] += 1
                bq['first_accepted'] += first['candidate_accepted']
                bq['last_accepted'] += last['candidate_accepted']
                for i, a in enumerate(answers):
                    ledger.append({'session_key': rec['session_key'], 'question': q, 'answer_index': i, **a})
                    category = 'feedback_unknown' if a['feedback_accepted'] is None else 'agreement' if a['candidate_accepted'] == a['feedback_accepted'] else 'disagreement'
                    all_audit[category] += 1
                    if i == 0:
                        first_audit[category] += 1
                        bq['first_feedback_known'] += a['feedback_accepted'] is not None
                        bq['first_disagreement'] += category == 'disagreement'
                    if category != 'agreement' and len(mismatches) < 30:
                        mismatches.append({'session_key': rec['session_key'], 'question': q, 'answer_index': i, **a})
    assert len(records) == 2049 * 19
    fields = list(records[0])
    with (out / 'observed-targets.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
    with (out / 'answer-ledger.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(ledger[0]))
        w.writeheader()
        w.writerows(ledger)
    inputs = [contract, ROOT / 'source/target-diagnostic-protocol.json', Path(__file__), ROOT / 'source/audit_official_answers.py', CACHE / 'ogd-Enumerators-0be246f.py', CACHE / 'jowilder-202410-events.zip', CACHE / 'jowilder-202410-session-features.zip', *(CACHE / n for n, _ in game_files)]
    total = sum((v['answers'] for v in by_question.values()))
    result = {'date': '2026-10-23', 'task_id': json.loads(contract.read_text(encoding='utf-8'))['task_id'], 'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in inputs}, 'observed_targets_sha256': sha(out / 'observed-targets.csv'), 'answer_ledger_sha256': sha(out / 'answer-ledger.csv'), 'question_rules': rules, 'sessions': len(states), 'session_question_rows': len(records), 'exact_answer_list_matches': exact_replay, 'prefix_branch_checks': prefix_checks, 'coverage_states': dict(coverage), 'branch_at_trigger': dict(branch_prefix), 'first_answer_feedback_audit': dict(first_audit), 'all_answer_feedback_audit': dict(all_audit), 'per_question': by_question, 'first_vs_last': {'observed_answer_cells': total, 'first_accepted': sum((v['first_accepted'] for v in by_question.values())), 'last_accepted': sum((v['last_accepted'] for v in by_question.values()))}, 'checkpoint_label_availability': dict(checkpoint), 'nonagreement_examples': mismatches, 'limits': ['Candidate acceptance uses inspected historical scripts; exact deployed version per session is unknown.', 'Feedback is an observable consistency check, not independent human annotation.', 'First extracted answer can differ from first nonempty click or true first attempt.', 'Coverage categories concern observed records; missing events and unseen reach cannot be resolved from absence alone.', 'No mapping to Kaggle targets or student identity has been established.'], 'seconds': time.monotonic() - started}
    (out / 'target-audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ['question_rules', 'input_sha256', 'nonagreement_examples']}, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
