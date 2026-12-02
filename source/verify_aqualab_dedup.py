import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from audit_official_answers import rows, sha
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/dedup-validation'
BASE = ROOT / 'build/transfer-validation/aqualab'
CATEGORIES = ('begin_argument', 'fact_submitted', 'fact_rejected', 'complete_argument', 'leave_argument', 'switch_job')

def verify(month, policy):
    dest = OUT / policy / month
    report = json.loads((dest / 'audit.json').read_text())
    for name, h in report['output_sha256'].items():
        assert sha(dest / name) == h, name
    for name, h in report['input_sha256'].items():
        assert sha(ROOT / name) == h, name
    eps = {x['unit_id']: x for x in map(json.loads, (dest / 'episodes.jsonl').read_text().splitlines())}
    original_groups = json.loads((dest / 'groups.json').read_text())
    previous = {}
    for prior in [] if month == '202605' else ['202605'] if month == '202606' else ['202605', '202606']:
        previous.update(json.loads((BASE / prior / 'groups.json').read_text()))
    prior_groups = {g['group'] for g in previous.values() if g['group'] is not None}
    raw = ROOT / f'cache/aqualab-{month}-events.zip'
    sessions = defaultdict(list)
    min_time = None
    max_time = None
    counts = Counter()
    seen_fields = defaultdict(set)
    raw_count = 0
    removed = 0
    for r in rows(raw):
        raw_count += 1
        if policy == 'exact':
            fields = tuple(r.values())
            sid = r['session_id']
            if fields in seen_fields[sid]:
                removed += 1
                continue
            seen_fields[sid].add(fields)
        gs = json.loads(r['game_state'])
        stamp = r['timestamp']
        min_time = min(min_time, stamp) if min_time else stamp
        max_time = max(max_time, stamp) if max_time else stamp
        try:
            index = int(r['index'])
        except ValueError:
            index = None
        sessions[r['session_id']].append((index, r['event_name'], gs.get('job_name'), gs.get('science_level'), r['user_id']))
        counts[r['event_name']] += 1
    assert raw_count == report['raw_events']
    assert removed == report['order'].get('exact_rows_removed', 0)
    del seen_fields
    assert sum(counts.values()) == report['events'] and len(sessions) == report['sessions']
    assert dict(counts) == report['event_counts']
    checked = 0
    maxerr = 0.0
    labels = Counter()
    closures = Counter()
    excluded = Counter()
    identity = Counter()
    levels_checked = 0
    case_ids = {x['unit_id'] for x in json.loads((dest / 'reference-sample.json').read_text())}
    cases = []
    checked_ids = set()
    quarantined = {x['session_key'] for x in report['quarantined_sessions']}
    quarantine_counts = Counter()
    for sid, data in sessions.items():
        sk = hashlib.sha256(sid.encode()).hexdigest()
        users = {r[4] for r in data if r[4] not in ('', 'None', 'null', '0')}
        group = 'save:' + hashlib.sha256(next(iter(users)).encode()).hexdigest() if len(users) == 1 else 'session:' + sk if not users else None
        assert original_groups[sk] == {'group': group, 'nonempty_identifiers': len(users), 'events': len(data)}
        identity['stable_save_code' if len(users) == 1 else 'session_fallback' if not users else 'mixed_save_codes'] += 1
        is_excluded = sk in previous or group in prior_groups or group is None
        excluded['sessions_shared_id'] += int(sk in previous)
        excluded['sessions_shared_group'] += int(group is not None and group in prior_groups)
        excluded['sessions_mixed_identity'] += int(group is None)
        if any((r[0] is None for r in data)) or len({r[0] for r in data}) != len(data):
            assert sk in quarantined
            quarantine_counts['sessions'] += 1
            quarantine_counts['events'] += len(data)
            quarantine_counts['begin_argument_records_with_unknown_order'] += sum((r[1] == 'begin_argument' for r in data))
            continue
        assert sk not in quarantined
        data.sort(key=lambda r: r[0])
        c = Counter()
        levels = set()
        last_level = -1
        ordinal = 0
        for pos, r in enumerate(data):
            idx, event, job, level, _ = r
            if event == 'begin_argument':
                ordinal += 1
                key = sk + ':' + str(ordinal)
                ep = eps[key]
                checked_ids.add(key)
                stop = len(data)
                reason = 'session_end'
                for j in range(pos + 1, len(data)):
                    if data[j][2] != job:
                        stop = j
                        reason = 'job_context_changed'
                        break
                    if data[j][1] in ('begin_argument', 'leave_argument', 'switch_job', 'complete_argument'):
                        stop = j
                        reason = {'begin_argument': 'next_begin'}.get(data[j][1], data[j][1])
                        break
                endpoint = stop + 1 if reason == 'complete_argument' else stop
                outcomes = [j for j in range(pos + 1, endpoint) if data[j][1] in ('fact_rejected', 'complete_argument')]
                first = outcomes[0] if outcomes else None
                label = int(data[first][1] == 'complete_argument') if first is not None else None
                expect = {'trigger_position': pos, 'trigger_index': idx, 'job': job, 'close_position': stop, 'close_reason': reason, 'outcome_position': first, 'outcome_index': data[first][0] if first is not None else None, 'outcome_event': data[first][1] if first is not None else None, 'outcome_job': data[first][2] if first is not None else None, 'label': label, 'submitted': sum((data[j][1] == 'fact_submitted' for j in range(pos + 1, endpoint))), 'rejected': sum((data[j][1] == 'fact_rejected' for j in range(pos + 1, endpoint))), 'completed': reason == 'complete_argument', 'group_key': group, 'split_excluded': is_excluded, 'feature_latest_available': pos - 1}
                known = job not in (None, '', 'no-active-job') and pos > 0 and (data[pos - 1][2] == job)
                expect.update(eligible_at_boundary=True if known else None, eligibility_positions=[pos - 1] if known else [])
                for name, val in expect.items():
                    assert ep[name] == val, (key, name, ep[name], val)
                features = [math.log1p(c[k]) for k in CATEGORIES]
                features += [math.log1p(sum((v for k, v in c.items() if k not in CATEGORIES))), math.log1p(pos), math.log1p(len(levels)), last_level]
                err = max((abs(a - b) for a, b in zip(features, ep['prefix_features'])))
                assert len(features) == len(ep['prefix_features']) and err < 1e-12
                maxerr = max(maxerr, err)
                checked += 1
                labels[str(label)] += 1
                closures[reason] += 1
                if key in case_ids:
                    positions = {max(0, pos - 1), pos, min(stop, len(data) - 1)}
                    if first is not None:
                        positions.add(first)
                    cases.append({'unit_id': key, 'reference_scope': 'independent raw interval/count consistency; not independent semantic ground truth', 'declared_target_verified': True, 'prefix_counts_verified': True, 'label': label, 'close_reason': reason, 'source_binding': 'unknown', 'independent_target_reference': 'unknown', 'witnesses': [{'position': j, 'index': data[j][0], 'event': data[j][1], 'job': data[j][2]} for j in sorted(positions)]})
            c[event] += 1
            if isinstance(level, (int, float)) and (not isinstance(level, bool)):
                assert math.isfinite(level)
                levels.add(level)
                last_level = level
                levels_checked += 1
    assert checked_ids == set(eps) and len(cases) == len(case_ids)
    assert checked + quarantine_counts['begin_argument_records_with_unknown_order'] == counts['begin_argument']
    dest.joinpath('reference-replay.json').write_text(json.dumps(cases, indent=2) + '\n')
    result = {'month': month, 'policy': policy, 'raw_events': raw_count, 'removed_exact_rows': removed, 'status': 'passed', 'reference_status': 'automated independent implementation, not blinded human semantic audit', 'sessions': len(sessions), 'events': sum(counts.values()), 'episodes_checked': checked, 'prefix_snapshots_checked': checked, 'maximum_feature_error': maxerr, 'labels': dict(labels), 'closures': dict(closures), 'identity_scope': dict(identity), 'overlap_accounting': dict(excluded), 'timestamp_range_lexical': [min_time, max_time], 'quarantined_coverage': dict(quarantine_counts), 'all_raw_begin_records': counts['begin_argument'], 'sample_reference_replays': len(cases), 'fully_resolved_semantic_references': 0, 'input_sha256': {'raw': sha(raw), 'adapter_receipt': sha(dest / 'audit.json'), 'verifier': sha(__file__)}, 'reference_replay_sha256': sha(dest / 'reference-replay.json')}
    if policy == 'exact':
        baseline = BASE / month if month in ('202605', '202606') else OUT / 'strict' / month
        old = {x['unit_id']: x for x in map(json.loads, (baseline / 'episodes.jsonl').read_text().splitlines())}
        assert set(old) <= set(eps)
        for key, value in old.items():
            assert eps[key] == value, ('shared episode changed', key)
        result['shared_episodes_unchanged'] = len(old)
        result['restored_episodes'] = len(set(eps) - set(old))
        result['restored_evaluation_episodes'] = sum((not v['split_excluded'] for k, v in eps.items() if k not in old))
    dest.joinpath('verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('month', choices=['202605', '202606', '202608'])
    p.add_argument('--policy', choices=['strict', 'exact'], default='exact')
    a = p.parse_args()
    verify(a.month, a.policy)
