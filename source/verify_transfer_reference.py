import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from audit_official_answers import rows, literal, sha
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'build/transfer-validation/jowilder/202402'

def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def main():
    sample = read_csv(DEST / 'reference-sample.csv')
    targets = {x['session_key'] + ':' + x['question']: x for x in read_csv(DEST / 'targets.csv')}
    illustrated = [key for key, r in targets.items() if r['first_candidate'] and r['first_append_feedback'] and (r['first_candidate'] != r['first_append_feedback'])][:3]
    keys = {x['unit_id'] for x in sample} | set(illustrated)
    wanted = {k.split(':')[0] for k in keys}
    mapping = literal('_answer_fqid_to_q_num', ROOT / 'cache/ogd-Enumerators-e74c4cb.py')
    rules = json.loads((ROOT / 'build/target-contract/target-audit.json').read_text())['question_rules']
    raw = ROOT / 'cache/jowilder-202402-events.zip'
    data = defaultdict(list)
    sk_cache = {}
    n = 0
    for r in rows(raw):
        sid = r['session_id']
        if sid not in sk_cache:
            sk_cache[sid] = hashlib.sha256(sid.encode()).hexdigest()
        sk = sk_cache[sid]
        if sk not in wanted:
            continue
        ed = json.loads(r['event_data'])
        gs = json.loads(r['game_state'])
        data[sk].append({'index': int(r['index']), 'event': r['event_name'], 'command_type': ed.get('cur_cmd_type'), 'command': ed.get('cur_cmd_fqid'), 'interacted': ed.get('interacted_fqid'), 'checkpoint': ed.get('fqid'), 'level': gs.get('level')})
        n += 1
    official = {}
    for r in rows(ROOT / 'cache/jowilder-202402-session-features.zip'):
        sk = hashlib.sha256(r['SessionID'].encode()).hexdigest()
        if sk in wanted:
            official[sk] = [ast.literal_eval(r[f'Q{q}_QuestionAnswers']) for q in range(19)]
    records = []
    totals = defaultdict(Counter)
    for key in sorted(keys):
        sk, qstr = key.split(':')
        q = int(qstr)
        r = targets[key]
        trace = data[sk]
        rule = rules[qstr]
        assert all((a['index'] < b['index'] for a, b in zip(trace, trace[1:]))), sk
        cp_name = 'chap1_finale_c' if q < 4 else 'chap2_finale_c' if q < 14 else 'chap4_finale_c'
        triggers = [i for i, x in enumerate(trace) if x['event'] in ('CUSTOM.11', 'CUSTOM.20') and x['command_type'] == 2 and (mapping.get(str(x['command']) + str(x['level'])) == q)]
        cps = [i for i, x in enumerate(trace) if x['event'] == 'CUSTOM.0' and x['checkpoint'] == cp_name]
        outcome = []
        for i, x in enumerate(trace):
            if x['event'] not in ('CUSTOM.11', 'CUSTOM.20') or x['command_type'] != 1:
                continue
            if x['command'] in rule['failure_commands']:
                outcome.append((i, 0))
            elif x['command'] in rule['success_commands']:
                outcome.append((i, 1))
        trigger = triggers[0]
        cp = cps[0] if cps else None
        fb = outcome[0][0] if outcome else None
        assert str(trigger) == r['trigger_position']
        assert (str(cp) if cp is not None else '') == r['checkpoint_position']
        assert (str(fb) if fb is not None else '') == r['first_feedback_position']
        assert (str(outcome[0][1]) if outcome else '') == r['y']
        first = official[sk][q][0] if official[sk][q] else None
        candidate = int(first in rule['accepted']) if first is not None else None
        assert (str(candidate) if candidate is not None else '') == r['first_candidate']
        append = int(r['first_append_position']) if r['first_append_position'] else None
        append_y = None
        if append is not None:
            x = trace[append]
            assert x['command_type'] == 1
            append_y = 0 if x['command'] in rule['failure_commands'] else 1 if x['command'] in rule['success_commands'] else None
        assert (str(append_y) if append_y is not None else '') == r['first_append_feedback']
        target_state = 'unknown' if candidate is None or append_y is None else 'supported' if candidate == append_y else 'violated'
        timing = {}
        for w, cut in [('prefix', trigger), ('checkpoint', cp + 1 if cp is not None else None), ('capped_checkpoint', min(trigger, cp + 1) if cp is not None else None)]:
            timing[w] = 'unknown' if cut is None or fb is None else 'violated' if cut > fb else 'supported'
        positions = {trigger, max(0, trigger - 1)} | {p for p in (cp, fb, append) if p is not None}
        records.append({'unit_id': key, 'role': 'stratified_sample' if any((x['unit_id'] == key for x in sample)) else 'illustrative_disagreement', 'conditional_reference': {'target_agreement': target_state, 'pre_outcome_timing': timing, 'deployment_version': 'unknown'}, 'candidate_answer': first, 'accepted_answers': rule['accepted'], 'candidate_score': candidate, 'append_feedback_score': append_y, 'source_script': rule['game_script'], 'witnesses': [{'position': i, **trace[i]} for i in sorted(positions)]})
    ref = {r['unit_id']: r for r in records}
    checked = 0
    with (DEST / 'contract-records.jsonl').open() as f:
        for line in f:
            d = json.loads(line)
            u = d['unit']
            key = u['unit_id']
            if key not in keys:
                continue
            expected = ref[key]['conditional_reference']
            actual = d['checks']['full']
            w = u['window']
            assert actual['target_agreement']['state'] == expected['target_agreement']
            assert actual['pre_outcome_timing']['state'] == expected['pre_outcome_timing'][w]
            assert actual['deployment_version']['state'] == 'unknown'
            checked += 1
    for s in sample:
        c = ref[s['unit_id']]['conditional_reference']
        alert = c['target_agreement'] == 'violated' or 'violated' in c['pre_outcome_timing'].values()
        assert alert == (s['stratum'] == 'violation')
        totals[s['stratum']]['recorded_requirement_conflict_confirmed' if alert else 'no_conflict_in_checked_requirements'] += 1
        totals[s['stratum']]['deployment_unresolved'] += 1
        totals[s['stratum']]['candidate_feedback_conflict'] += int(c['target_agreement'] == 'violated')
    assert checked == 3 * len(keys)
    (DEST / 'reference-replay.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
    report = {'status': 'passed', 'sample_units': len(sample), 'additional_illustrations': len(keys) - len(sample), 'raw_sample_events': n, 'checked_unit_windows': checked, 'sample_strata': {k: dict(v) for k, v in totals.items()}, 'scope': 'Raw positions, published candidate and explicit source-command consistency; source version and true first-attempt semantics remain unresolved.', 'reference_status': 'Automated separate implementation after freeze, same research process; not independent or blinded human annotation. No semantic precision/recall estimated.', 'input_sha256': {'raw': sha(raw), 'sample': sha(DEST / 'reference-sample.csv'), 'source': sha(__file__)}, 'reference_replay_sha256': sha(DEST / 'reference-replay.json')}
    (DEST / 'reference-verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
if __name__ == '__main__':
    main()
