import argparse
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from transfer_audit_core import PrefixAccumulator, audit, group_isolation
B = Path(__file__).resolve().parents[1]
PROTOCOL = B / 'source/protocol-shadowspect-transfer.json'
SCHEMA = B / 'cache/shadowspect-docs/0cf0d57/schemas/SHADOWSPECT.json.template'
CATEGORIES = tuple(json.loads(SCHEMA.read_text())['events'])
STARTS = {'start_level', 'puzzle_started'}
CLOSE = {'exit_to_menu', 'disconnect', 'puzzle_complete'}
csv.field_size_limit(sys.maxsize)

def digest(x):
    return hashlib.sha256(str(x).encode()).hexdigest()

def value(v):
    if isinstance(v, dict):
        for k in ('string_value', 'int_value', 'double_value', 'float_value'):
            if v.get(k) is not None:
                return v[k]
        return None
    return v

def as_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None

def parse_correct(x):
    if x is None:
        return None
    parts = [p.strip().lower() for p in str(x).split(',')]
    if not parts or any((p not in ('true', 'false') for p in parts)):
        return None
    return [p == 'true' for p in parts]

def archives(months):
    record = json.loads((B / 'build/shadowspect/archives.json').read_text())
    for month in months:
        r = record[month]
        path = B / r['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r['sha256'], month
        yield (month, path)

def read_sessions(months):
    sessions = defaultdict(list)
    identities = defaultdict(set)
    summary = Counter()
    versions = Counter()
    for month, path in archives(months):
        with zipfile.ZipFile(path) as z:
            member = [i for i in z.infolist() if i.filename.endswith('.tsv')][0]
            for row in csv.DictReader(io.TextIOWrapper(z.open(member), encoding='utf-8-sig'), delimiter='\t'):
                sk = digest(row['session_id'])
                rowhash = hashlib.sha256(json.dumps(list(row.values()), ensure_ascii=False, separators=(',', ':')).encode()).digest()
                try:
                    raw = json.loads(row['event_data'] or '{}')
                except ValueError:
                    raw = {}
                    summary['unparsed_event_data'] += 1
                d = {k: value(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
                event = row['event_name']
                facts = {'task_id': d.get('task_id'), 'action_index': as_int(d.get('actionIndex'))}
                if event == 'check_solution':
                    facts['correct_raw'] = d.get('correct')
                if row['user_id'] not in (None, '', 'null', 'None'):
                    identities[sk].add('export_user:' + digest(row['user_id']))
                if d.get('group') not in (None, ''):
                    facts['group_token'] = digest('group:' + str(d['group']))[:16]
                sessions[sk].append((as_int(row['index']), row['timestamp'], event, facts, rowhash, month))
                summary['raw_events'] += 1
                versions[f"{row['app_version']}|{row['log_version']}|{month}"] += 1
    summary['raw_sessions'] = len(sessions)
    return (sessions, identities, summary, versions)

def order_report(rows):
    idx = [r[0] for r in rows]
    ts = [r[1] for r in rows]
    ai = [r[3]['action_index'] for r in rows if r[3]['action_index'] is not None]
    return {'index_decrease': any((b is not None and a is not None and (b < a) for a, b in zip(idx, idx[1:]))), 'index_duplicate': len([i for i in idx if i is not None]) != len({i for i in idx if i is not None}), 'timestamp_decrease': any((b < a for a, b in zip(ts, ts[1:]))), 'action_index_decrease': any((b < a for a, b in zip(ai, ai[1:])))}

def base_unit(sk, seg, family, cutoff, latest, outcome, label):
    target = family + ':' + str(seg['task'])
    return {'unit_id': sk + ':' + str(seg['ordinal']) + ':' + family, 'target_id': target, 'window': 'prefix', 'label': label, 'cutoff': cutoff, 'feature_latest_available': latest, 'feature_trace_complete': True, 'outcome_position': outcome, 'intended_pre_outcome': True, 'candidate_label': None, 'reference_label': None, 'target_evidence': [], 'outcome_scan_complete': True, 'source_target_id': family + ':' + str(seg['complete_task']) if seg['complete_task'] is not None else None, 'mapping_evidence': ['puzzle_complete task_id field in the ogd-core event schema'] if seg['complete_task'] is not None else [], 'eligible_at_boundary': True, 'reference_eligibility': True, 'eligibility_positions': [seg['start']], 'eligibility_evidence': ['every documented opening event and first check_solution is a trigger'], 'deployed_revision': None, 'reference_revision': None, 'version_evidence': []}

def segments(rows):
    out, active, ordinal = ([], None, 0)

    def close(reason, position):
        nonlocal active
        if active is not None:
            active.update(close_reason=reason, close_position=position)
            out.append(active)
            active = None
    for pos, (_, _, event, facts, _, _) in enumerate(rows):
        if event in STARTS:
            task = facts['task_id']
            if active is not None and active['task'] == task and (active['documented_since_start'] == 0):
                active['start_events'].append(pos)
                continue
            close('start', pos)
            ordinal += 1
            active = {'ordinal': ordinal, 'task': task, 'start': pos, 'start_events': [pos], 'documented_since_start': 0, 'checks': [], 'complete_position': None, 'complete_task': None}
            continue
        if active is None:
            continue
        if event in CATEGORIES:
            active['documented_since_start'] += 1
        if event == 'check_solution':
            active['checks'].append({'position': pos, 'correct': parse_correct(facts.get('correct_raw')), 'raw': facts.get('correct_raw')})
        elif event == 'puzzle_complete':
            active['complete_position'] = pos
            active['complete_task'] = facts['task_id']
            close('puzzle_complete', pos)
        elif event in CLOSE:
            close(event, pos)
    close('observed_session_end', None)
    return out

def run(stage, months, previous=None):
    started = time.monotonic()
    dest = B / 'build/shadowspect' / stage
    dest.mkdir(parents=True, exist_ok=True)
    sessions, ids, summary, versions = read_sessions(months)
    previous_groups = json.loads((B / f'build/shadowspect/{previous}/groups.json').read_text()) if previous else {}
    previous_ids = {x for v in previous_groups.values() for x in v} | set(previous_groups)
    rules = defaultdict(lambda: defaultdict(Counter))
    doc_rules = defaultdict(Counter)
    metrics = defaultdict(Counter)
    orders = Counter()
    evaluation_ids = set()
    groups = {}
    with (dest / 'units.jsonl').open('w') as uf, (dest / 'segments.jsonl').open('w') as sf:
        for sk, raw in sessions.items():
            seen, rows = (set(), [])
            for r in raw:
                if r[4] in seen:
                    summary['exact_rows_removed'] += 1
                else:
                    seen.add(r[4])
                    rows.append(r)
            had_duplicates = len(rows) != len(raw)
            summary['sessions_with_removed_rows'] += int(had_duplicates)
            rep = order_report(rows)
            for k, v in rep.items():
                orders[k] += int(v)
            orders['sessions'] += 1
            groups[sk] = sorted(ids[sk])
            excluded = sk in previous_groups or bool(ids[sk] & previous_ids)
            summary['split_excluded_sessions'] += int(excluded)
            if not excluded:
                evaluation_ids.update(ids[sk] or {'session:' + sk})
            acc = PrefixAccumulator(CATEGORIES)
            snaps = []
            for pos, r in enumerate(rows):
                snaps.append(list(acc.snapshot()))
                acc.observe(r[2], None, pos)
            snaps.append(list(acc.snapshot()))
            for seg in segments(rows):
                seg_label = {'puzzle_complete': 1, 'exit_to_menu': 0, 'disconnect': 0, 'start': 0}.get(seg['close_reason'])
                outcome = seg['close_position']
                unit = base_unit(sk, seg, 'completion', seg['start'] + 1, seg['start'], outcome, seg_label)
                records = [('completion', unit, snaps[seg['start'] + 1], None)]
                if seg['checks']:
                    first = seg['checks'][0]
                    cand = None if first['correct'] is None else int(all(first['correct']))
                    nxt = [c['position'] for c in seg['checks'][1:]]
                    if seg['close_reason'] == 'observed_session_end' and (not nxt):
                        doc_ref = None
                    elif seg['complete_position'] is not None and (not nxt):
                        doc_ref = 1
                    else:
                        doc_ref = 0
                    first_outcome = min((p for p in [first['position'], seg['complete_position']] if p is not None))
                    u2 = base_unit(sk, seg, 'first_submission', first['position'], first['position'] - 1, first_outcome, cand)
                    u2['candidate_label'] = cand
                    records.append(('first_submission', u2, snaps[first['position']], doc_ref))
                for family, u, feats, doc_ref in records:
                    checks = audit(u)
                    states = {k: v['state'] for k, v in checks.items()}
                    doc_states = None
                    if family == 'first_submission':
                        ud = dict(u, reference_label=doc_ref, target_evidence=['ogd-core LevelsOfDifficulty treats puzzle_complete as completion; next outcome event after the check'])
                        doc_states = {k: v['state'] for k, v in audit(ud).items()}
                    uf.write(json.dumps({'family': family, 'session_key': sk, 'split_excluded': excluded, 'unit': u, 'features': feats, 'states': states, 'documentation_reference': doc_ref, 'documentation_states': doc_states}, separators=(',', ':')) + '\n')
                    if excluded:
                        continue
                    metrics[family]['units'] += 1
                    metrics[family]['unresolved' if u['label'] is None else 'positive' if u['label'] else 'negative'] += 1
                    for k, s in states.items():
                        rules[family][k][s] += 1
                    if doc_states:
                        doc_rules['target_agreement'][doc_states['target_agreement']] += 1
                checks_seq = [c['correct'] for c in seg['checks']]
                seg_out = {'session_key': sk, 'ordinal': seg['ordinal'], 'task': seg['task'], 'start': seg['start'], 'start_events': len(seg['start_events']), 'close_reason': seg['close_reason'], 'close_position': seg['close_position'], 'complete_task': seg['complete_task'], 'checks': len(checks_seq), 'check_correct': checks_seq, 'raw_correct': [c['raw'] for c in seg['checks']][:20], 'split_excluded': excluded, 'session_had_duplicates': had_duplicates, 'session_order': rep}
                sf.write(json.dumps(seg_out, separators=(',', ':')) + '\n')
                if not excluded:
                    m = metrics['segments']
                    m['segments'] += 1
                    m['closed_by_' + seg['close_reason']] += 1
                    m['with_check'] += int(bool(checks_seq))
                    m['with_two_or_more_checks'] += int(len(checks_seq) >= 2)
                    m['complete_without_check'] += int(seg['close_reason'] == 'puzzle_complete' and (not checks_seq))
                    m['first_check_incorrect_then_complete'] += int(bool(checks_seq) and checks_seq[0] is not None and (not all(checks_seq[0])) and (seg['close_reason'] == 'puzzle_complete'))
                    m['complete_task_mismatch'] += int(seg['complete_task'] is not None and seg['complete_task'] != seg['task'])
                    for c in checks_seq:
                        m['checks'] += 1
                        m['checks_unparsed'] += int(c is None)
                        m['checks_mixed'] += int(c is not None and any(c) and (not all(c)))
                        m['checks_list_length_' + str(len(c) if c is not None else 'na')] += 1
    (dest / 'groups.json').write_text(json.dumps(groups) + '\n')
    isolation = group_isolation(previous_ids, evaluation_ids, identity_scope='hashed session keys and exported user tokens; not verified persons')
    result = {'stage': stage, 'months': months, 'previous': previous, 'summary': dict(summary), 'versions': dict(versions), 'order': dict(orders), 'task_metrics': {k: dict(v) for k, v in metrics.items()}, 'core_states': {k: {j: dict(v) for j, v in values.items()} for k, values in rules.items()}, 'documentation_reference_target_agreement': {k: dict(v) for k, v in doc_rules.items()}, 'identity_isolation': isolation, 'machine_elapsed_seconds': round(time.monotonic() - started, 1), 'scope': 'Author-executed prospective transfer; no game source; documentation-conditioned predicates'}
    (dest / 'audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['development', 'confirmation'])
    p.add_argument('--previous')
    a = p.parse_args()
    sel = json.loads(PROTOCOL.read_text())['release_selection']
    run(a.stage, sel['development_months'] if a.stage == 'development' else sel['confirmation_months'], a.previous)
