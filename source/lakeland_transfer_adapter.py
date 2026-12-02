import argparse
import csv
import hashlib
import io
import json
import math
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from transfer_audit_core import PrefixAccumulator, audit, group_isolation
B = Path(__file__).resolve().parents[1]
REV = 'f5cafbf06d4c371f67620d9f20ef70170a15dc74'
CATEGORIES = ('gamestate', 'startgame', 'checkpoint', 'selectbuy', 'buy', 'cancelbuy', 'endgame')
EVENTS = {0: 'gamestate', 1: 'startgame', 2: 'checkpoint', 6: 'selectbuy', 7: 'buy', 8: 'cancelbuy', 23: 'endgame', 40: 'reset'}
CLOSE = {'selectbuy', 'cancelbuy', 'startgame', 'endgame', 'reset'}

def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def flag(x):
    return int(x) if isinstance(x, (bool, int)) and x in (0, 1) else None

def digest(x):
    return hashlib.sha256(str(x).encode()).hexdigest()

def read_sessions(month):
    sessions = defaultdict(list)
    identities = defaultdict(set)
    summary = Counter()
    versions = Counter()
    with zipfile.ZipFile(B / f'cache/lakeland-{month}-events.zip') as z:
        member = max(z.infolist(), key=lambda v: v.file_size)
        rows = csv.DictReader(io.TextIOWrapper(z.open(member), encoding='utf-8-sig'), delimiter='\t')
        for ordinal, r in enumerate(rows):
            sk = digest(r['session_id'])
            try:
                idx = int(r['index'])
            except ValueError:
                idx = -1
            rawname = r['event_name']
            event = EVENTS.get(int(rawname.split('.')[1]), 'other') if rawname.startswith('CUSTOM.') else rawname.lower()
            data = {}
            if event in ('selectbuy', 'buy'):
                obj = json.loads(r['event_data'])
                data = {k: obj.get(k) for k in ('buy', 'success', 'cost', 'curr_money')}
            ud = json.loads(r['user_data'] or '{}')
            for kind, value in [('browser_cookie', ud.get('persistent_session_id')), ('export_user', r['user_id'])]:
                if value not in (None, '', 'null', 'None', '0', 0):
                    identities[sk].add(kind + ':' + digest(value))
            rowhash = hashlib.sha256(json.dumps(list(r.values()), ensure_ascii=False, separators=(',', ':')).encode()).digest()
            sessions[sk].append((idx, ordinal, event, data, r['log_version'], rowhash))
            summary['raw_events'] += 1
            versions[r['log_version']] += 1
    summary['raw_sessions'] = len(sessions)
    return (sessions, identities, summary, versions)

def base_unit(sk, ordinal, family, requested, cutoff, latest, outcome, label):
    target = family + ':' + str(requested)
    return {'unit_id': sk + ':' + str(ordinal) + ':' + family, 'target_id': target, 'window': 'prefix', 'label': label, 'cutoff': cutoff, 'feature_latest_available': latest, 'feature_trace_complete': True, 'outcome_position': outcome, 'intended_pre_outcome': True, 'candidate_label': None, 'reference_label': None, 'target_evidence': [], 'outcome_scan_complete': True, 'source_target_id': target if requested is not None else None, 'mapping_evidence': ['historical logger purchase ID; task-specific success interpretation'], 'eligible_at_boundary': True, 'reference_eligibility': True, 'eligibility_positions': [], 'eligibility_evidence': ['every recorded selectbuy is an analysis trigger; event kind is routing metadata'], 'deployed_revision': None, 'reference_revision': REV, 'version_evidence': []}

def run(month, previous=None):
    start = time.monotonic()
    dest = B / 'build/third-game' / month
    dest.mkdir(parents=True, exist_ok=True)
    sessions, ids, summary, versions = read_sessions(month)
    previous_groups = json.loads((B / f'build/third-game/{previous}/groups.json').read_text()) if previous else {}
    previous_ids = {x for values in previous_groups.values() for x in values}
    groups = {sk: sorted(ids[sk]) for sk in sessions}
    dump(dest / 'groups.json', groups)
    rules = defaultdict(lambda: defaultdict(Counter))
    metrics = defaultdict(Counter)
    quarantine = []
    examples = defaultdict(list)
    evaluation_ids = set()
    total_units = 0
    with (dest / 'units.jsonl').open('w') as uf, (dest / 'episodes.jsonl').open('w') as ef:
        for sk, raw in sessions.items():
            seen, rows = (set(), [])
            for r in raw:
                if r[5] in seen:
                    summary['exact_rows_removed'] += 1
                else:
                    seen.add(r[5])
                    rows.append(r)
            indices = [r[0] for r in rows]
            if any((i < 0 for i in indices)) or len(set(indices)) != len(indices):
                quarantine.append({'session_key': sk, 'events': len(rows), 'reason': 'missing index or nonidentical rows sharing index'})
                summary['quarantined_sessions'] += 1
                continue
            summary['reordered_sessions'] += int(any((b < a for a, b in zip(indices, indices[1:]))))
            summary['noncontiguous_sessions'] += int(bool(indices) and sorted(indices) != list(range(min(indices), max(indices) + 1)))
            rows.sort(key=lambda r: r[0])
            mixed = any((sum((x.startswith(kind + ':') for x in ids[sk])) > 1 for kind in ('browser_cookie', 'export_user')))
            excluded = mixed or sk in previous_groups or bool(ids[sk] & previous_ids)
            summary['split_excluded_sessions'] += int(excluded)
            summary['eligible_sessions'] += int(not excluded)
            if not excluded:
                evaluation_ids.update(ids[sk] or {'session:' + sk})
            acc = PrefixAccumulator(CATEGORIES)
            active = None
            ordinal = 0

            def save(unit, features, family):
                nonlocal total_units
                checks = audit(unit)
                states = {k: v['state'] for k, v in checks.items()}
                record = {'family': family, 'session_key': sk, 'split_excluded': excluded, 'unit': unit, 'features': features, 'states': states}
                uf.write(json.dumps(record, separators=(',', ':')) + '\n')
                total_units += 1
                if not excluded:
                    metrics[family]['units'] += 1
                    metrics[family]['unresolved' if unit['label'] is None else 'positive' if unit['label'] else 'negative'] += 1
                    for k, state in states.items():
                        rules[family][k][state] += 1

            def close(reason, position):
                nonlocal active
                if active is None:
                    return
                ep = active
                ep.update(close_reason=reason, close_position=position, split_excluded=excluded)
                unit = base_unit(sk, ep['episode'], 'placement', ep['requested_buy'], ep['start'] + 1, ep['start'], ep['first_buy_position'], ep['label'])
                unit['eligibility_positions'] = [ep['start']]
                unit['eligibility_evidence'] = ['selection event precedes the exclusive post-selection cutoff']
                unit['source_target_id'] = 'placement:' + str(ep['first_buy_type']) if ep['first_buy_type'] is not None else None
                unit['reference_label'] = None
                unit['target_evidence'] = ['buy.success is placement_valid; no independent full-board replay']
                save(unit, ep['features'], 'placement')
                ep['selection_flag_differs_from_placement'] = ep['label'] is not None and ep['selection_flag'] is not None and (ep['label'] != ep['selection_flag'])
                ef.write(json.dumps(ep, separators=(',', ':')) + '\n')
                if not excluded:
                    for k in ('selection_flag_differs_from_placement', 'rejected_then_valid', 'first_buy_type_mismatch'):
                        metrics['placement'][k] += int(ep[k])
                        if ep[k] and len(examples[k]) < 3:
                            examples[k].append(ep)
                    metrics['placement']['selection_flag_false_then_valid_placement'] += int(ep['selection_flag'] == 0 and ep['label'] == 1)
                active = None
            for pos, (idx, _, event, data, version, _) in enumerate(rows):
                if event in CLOSE:
                    close(event, pos)
                if event == 'selectbuy':
                    ordinal += 1
                    y = flag(data.get('success'))
                    unit = base_unit(sk, ordinal, 'affordability', data.get('buy'), pos, pos - 1, pos, y)
                    a, c = (data.get('curr_money'), data.get('cost'))
                    numeric = all((isinstance(v, (int, float)) and (not isinstance(v, bool)) and math.isfinite(v) for v in (a, c)))
                    unit['candidate_label'] = y
                    unit['reference_label'] = int(a >= c) if numeric and version == '20' else None
                    unit['target_evidence'] = ['logging.js buy_data: success = curr_money >= cost; historical logger version 20']
                    save(unit, list(acc.snapshot()), 'affordability')
                    active = {'unit_id': sk + ':' + str(ordinal) + ':placement', 'session_key': sk, 'episode': ordinal, 'start': pos, 'start_index': idx, 'requested_buy': data.get('buy'), 'selection_flag': y, 'selection_cost': c, 'selection_money': a, 'first_buy_position': None, 'first_buy_index': None, 'first_buy_type': None, 'first_buy_type_mismatch': False, 'label': None, 'buys': [], 'rejected_then_valid': False}
                elif event == 'buy' and active is not None:
                    y = flag(data.get('success'))
                    active['buys'].append({'position': pos, 'index': idx, 'buy': data.get('buy'), 'flag': y})
                    if active['first_buy_position'] is None:
                        active.update(first_buy_position=pos, first_buy_index=idx, first_buy_type=data.get('buy'))
                        active['first_buy_type_mismatch'] = data.get('buy') != active['requested_buy']
                        active['label'] = None if active['first_buy_type_mismatch'] else y
                    elif active['label'] == 0 and y == 1 and (data.get('buy') == active['requested_buy']):
                        active['rejected_then_valid'] = True
                elif event == 'buy':
                    summary['orphan_buy_events'] += 1
                acc.observe(event, None, pos)
                if event == 'selectbuy':
                    active['features'] = list(acc.snapshot())
            close('observed_session_end', len(rows))
    isolation = group_isolation(previous_ids, evaluation_ids, identity_scope='exported browser-cookie or user tokens; not verified persons')
    result = {'month': month, 'previous': previous, 'source_revision': REV, 'summary': dict(summary), 'log_versions': dict(versions), 'task_metrics': {k: dict(v) for k, v in metrics.items()}, 'core_states': {k: {j: dict(v) for j, v in values.items()} for k, values in rules.items()}, 'identity_isolation': isolation, 'all_units': total_units, 'machine_elapsed_seconds': time.monotonic() - start, 'scope': 'Author-executed transfer; machine elapsed time is not human authoring effort; source predicates are conditional on historical code'}
    dump(dest / 'audit.json', result)
    dump(dest / 'quarantine.json', quarantine)
    dump(dest / 'examples.json', examples)
    print(json.dumps(result, ensure_ascii=False))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('month')
    p.add_argument('--previous')
    a = p.parse_args()
    run(a.month, a.previous)
