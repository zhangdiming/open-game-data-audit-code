import argparse
import csv
import hashlib
import itertools
import json
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from audit_official_answers import rows, sha
from transfer_audit_core import PrefixAccumulator, audit, verdict_stratum
from run_transfer_jowilder import verify_core, now
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/transfer-validation/aqualab'
CATEGORIES = ('begin_argument', 'fact_submitted', 'fact_rejected', 'complete_argument', 'leave_argument', 'switch_job')
SOURCE = '7f4852879d4dec31291b2d7b131c41b14b2e97de'
SOURCES = ['cache/wake-AnalyticsService-7f48528.cs', 'cache/wake-ArgumentationService-7f48528.cs', 'cache/wake-readme-7f48528.md']

def dump(path, x):
    path.write_text(json.dumps(x, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

def grouped_sessions(archive, scratch, order):
    with tempfile.TemporaryDirectory(prefix='aqualab-group-', dir=scratch) as tmp:
        db = sqlite3.connect(str(Path(tmp) / 'events.sqlite'))
        try:
            db.execute('CREATE TABLE events (sid TEXT, payload TEXT)')
            batch = []
            closed = set()
            last = None
            for r in rows(archive):
                sid = r['session_id']
                if sid != last:
                    order['export_session_blocks'] += 1
                    if sid in closed:
                        order['reopened_export_blocks'] += 1
                    if last is not None:
                        closed.add(last)
                    last = sid
                batch.append((sid, json.dumps(r, separators=(',', ':'))))
                if len(batch) == 10000:
                    db.executemany('INSERT INTO events VALUES (?,?)', batch)
                    batch.clear()
            if batch:
                db.executemany('INSERT INTO events VALUES (?,?)', batch)
            db.commit()
            db.execute('CREATE INDEX sid_index ON events(sid)')
            for sid, it in itertools.groupby(db.execute('SELECT sid,payload FROM events ORDER BY sid,rowid'), key=lambda x: x[0]):
                yield (sid, [json.loads(x[1]) for x in it])
        finally:
            db.close()

def freeze():
    verify_core()
    assert (OUT / '202605/audit.json').exists()
    assert not (OUT / '202606/audit.json').exists() and (not (OUT / 'adapter-freeze.json').exists())
    paths = ['source/aqualab_transfer_adapter.py', 'source/verify_aqualab_transfer.py', 'source/transfer_audit_core.py', 'source/audit_official_answers.py', 'source/protocol-transfer-validation.json', 'build/transfer-validation/core-freeze.json', *SOURCES, 'cache/aqualab-202605-events.zip', 'cache/aqualab-202606-events.zip']
    receipt = {'created_utc': now(), 'phase': 'after May development, before June outcome scan', 'input_and_code_sha256': {p: sha(ROOT / p) for p in paths}, 'core_changes': 0, 'target': 'first explicit recorded rejection versus completion within a begin_argument segment', 'linkage': 'session, job name, episode ordinal; actual argument identity is unlogged and remains unverified', 'closure': 'next begin, leave, job switch/change, completion, or session end; rejection sets first target but does not close the segment', 'source_binding': 'inspected historical source, not proven deployed revision', 'comparisons': 'generic/boundary/full core checks on strict prefix; no counterfactual unsafe window scored as a natural error', 'development_amendment': 'May export interleaves sessions. Group all rows by session before sorting by unique sequence index; unchanged core.', 'grouping': 'split by nonempty stable save-code identity within session; mixed-code sessions unknown; session fallback when absent'}
    dump(OUT / 'adapter-freeze.json', receipt)
    return receipt

def verify_freeze():
    verify_core()
    r = json.loads((OUT / 'adapter-freeze.json').read_text())
    for p, h in r['input_and_code_sha256'].items():
        assert sha(ROOT / p) == h, p

def build(month):
    verify_core()
    if month == '202606':
        verify_freeze()
    dest = OUT / month
    dest.mkdir(exist_ok=True)
    assert not (dest / 'audit.json').exists()
    previous = json.loads((OUT / '202605/groups.json').read_text()) if month == '202606' else {}
    previous_groups = {v['group'] for v in previous.values() if v['group'] is not None}
    raw = ROOT / f'cache/aqualab-{month}-events.zip'
    episodes = []
    groups = {}
    counts = Counter()
    versions = Counter()
    app_versions = Counter()
    order = Counter()
    orphans = Counter()
    seen = set()
    quarantine = []
    for sid, data in grouped_sessions(raw, dest, order):
        assert sid not in seen
        seen.add(sid)
        sk = hashlib.sha256(sid.encode()).hexdigest()
        users = {r['user_id'] for r in data if r['user_id'] not in ('', 'None', 'null', '0')}
        group = 'save:' + hashlib.sha256(next(iter(users)).encode()).hexdigest() if len(users) == 1 else 'session:' + sk if not users else None
        groups[sk] = {'group': group, 'nonempty_identifiers': len(users), 'events': len(data)}
        for r in data:
            counts[r['event_name']] += 1
            versions[r['log_version']] += 1
            app_versions[r['app_version']] += 1
        try:
            idx = [int(r['index']) for r in data]
        except ValueError:
            quarantine.append({'session_key': sk, 'reason': 'missing/noninteger sequence index', 'events': len(data)})
            continue
        if len(set(idx)) != len(idx):
            quarantine.append({'session_key': sk, 'reason': 'duplicate sequence index', 'events': len(data)})
            continue
        order['raw_index_decreases'] += sum((b < a for a, b in zip(idx, idx[1:])))
        order['reordered_sessions'] += int(any((b < a for a, b in zip(idx, idx[1:]))))
        data.sort(key=lambda r: int(r['index']))
        acc = PrefixAccumulator(CATEGORIES)
        active = None
        ordinal = 0
        last_job = None
        last_job_pos = None
        last_closed = None

        def close(reason, pos):
            nonlocal active, last_closed
            if active is not None:
                active['close_reason'] = reason
                active['close_position'] = pos
                active['split_excluded'] = sk in previous or group in previous_groups or group is None
                active['group_key'] = group
                episodes.append(active)
                last_closed = active
                active = None
        for pos, r in enumerate(data):
            event = r['event_name']
            gs = json.loads(r['game_state'])
            job = gs.get('job_name')
            valid_job = job not in (None, '', 'no-active-job')
            if active is not None and job != active['job']:
                close('job_context_changed', pos)
            if event == 'begin_argument':
                close('next_begin', pos)
                ordinal += 1
                known_before = bool(valid_job and last_job == job)
                active = {'unit_id': sk + ':' + str(ordinal), 'session_key': sk, 'episode': ordinal, 'job': job, 'trigger_position': pos, 'trigger_index': int(r['index']), 'prefix_features': list(acc.snapshot()), 'feature_latest_available': acc.latest_available, 'label': None, 'outcome_position': None, 'outcome_event': None, 'outcome_index': None, 'outcome_job': None, 'eligible_at_boundary': True if known_before else None, 'eligibility_positions': [last_job_pos] if known_before else [], 'submitted': 0, 'rejected': 0, 'completed': False}
            elif event == 'fact_submitted':
                if active is not None:
                    active['submitted'] += 1
                else:
                    orphans['fact_submitted'] += 1
            elif event in ('fact_rejected', 'complete_argument'):
                if active is not None:
                    if event == 'fact_rejected':
                        active['rejected'] += 1
                    else:
                        active['completed'] = True
                    if active['outcome_position'] is None:
                        active.update(label=int(event == 'complete_argument'), outcome_position=pos, outcome_index=int(r['index']), outcome_event=event, outcome_job=job)
                    if event == 'complete_argument':
                        close('complete_argument', pos)
                else:
                    orphans[event] += 1
            elif event == 'leave_argument':
                if active is not None:
                    close('leave_argument', pos)
                elif last_closed is not None and last_closed['completed']:
                    orphans['leave_after_completed_segment'] += 1
                else:
                    orphans['leave_without_open_segment'] += 1
            elif event == 'switch_job':
                close('switch_job', pos)
            acc.observe(event, gs.get('science_level'), pos)
            last_job = job
            last_job_pos = pos
        close('session_end', len(data))
    dump(dest / 'groups.json', groups)
    with (dest / 'episodes.jsonl').open('w', encoding='utf-8') as f:
        for ep in episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + '\n')
    summary = defaultdict(Counter)
    strata = defaultdict(list)
    selected = []
    coverage = Counter()
    issues = []
    with (dest / 'contract-records.jsonl').open('w', encoding='utf-8') as f:
        for ep in episodes:
            coverage['all_triggered_episodes'] += 1
            coverage['resolved' if ep['label'] is not None else 'unresolved'] += 1
            coverage['excluded_from_heldout' if ep['split_excluded'] else 'in_evaluation_cohort'] += 1
            if ep['split_excluded']:
                continue
            selected.append(ep)
            unit = {'unit_id': ep['unit_id'], 'target_id': ep['job'], 'window': 'prefix', 'label': ep['label'], 'cutoff': ep['trigger_position'], 'feature_latest_available': ep['feature_latest_available'], 'feature_trace_complete': True, 'outcome_position': ep['outcome_position'], 'intended_pre_outcome': True, 'candidate_label': None, 'reference_label': ep['label'], 'target_evidence': ['No independent extracted-answer reference for this operational target'], 'outcome_scan_complete': True, 'source_target_id': ep['job'], 'mapping_evidence': ['game_state.job_name at begin_argument; recorded-episode identity only'], 'eligible_at_boundary': ep['eligible_at_boundary'], 'reference_eligibility': ep['eligible_at_boundary'], 'eligibility_positions': ep['eligibility_positions'], 'eligibility_evidence': ['job_name already observed in prior record'], 'deployed_revision': None, 'reference_revision': SOURCE, 'version_evidence': []}
            checks = {m: audit(unit, m) for m in ('generic', 'boundary', 'full')}
            for mode, cs in checks.items():
                for name, c in cs.items():
                    summary[mode + '/' + name][c['state']] += 1
            strata[verdict_stratum(checks['full'])].append(ep['unit_id'])
            f.write(json.dumps({'unit': unit, 'checks': checks}, ensure_ascii=False) + '\n')
    sample = []
    for k, limit in [('violation', 80), ('supported', 80), ('unknown', 40)]:
        keys = sorted(strata[k], key=lambda v: hashlib.sha256(('20261026:' + month + ':' + v).encode()).hexdigest())
        for key in keys[:limit]:
            sample.append({'unit_id': key, 'stratum': k, 'population': len(keys), 'sample_size': min(limit, len(keys))})
    dump(dest / 'reference-sample.json', sample)
    report = {'month': month, 'created_utc': now(), 'events': sum(counts.values()), 'sessions': len(seen), 'event_counts': dict(counts), 'log_versions': dict(versions), 'app_versions': dict(app_versions), 'order': dict(order), 'quarantined_sessions': quarantine, 'orphan_events': dict(orphans), 'coverage': dict(coverage), 'evaluation_resolved': sum((e['label'] is not None for e in selected)), 'evaluation_positive': sum((e['label'] == 1 for e in selected)), 'evaluation_negative': sum((e['label'] == 0 for e in selected)), 'evaluation_unresolved': sum((e['label'] is None for e in selected)), 'rule_counts': {k: dict(v) for k, v in summary.items()}, 'sample_rows': len(sample), 'core_sha256': sha(ROOT / 'source/transfer_audit_core.py'), 'core_game_branches_added': 0, 'interpretation': 'Operational recorded segments; source binding and independent target agreement remain unknown. No natural violations are required. Orphan leave events are not labeled failures.', 'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [raw, Path(__file__), *(ROOT / s for s in SOURCES)]}, 'output_sha256': {p.name: sha(p) for p in [dest / 'groups.json', dest / 'episodes.jsonl', dest / 'contract-records.jsonl', dest / 'reference-sample.json']}}
    dump(dest / 'audit.json', report)
    print(json.dumps({k: report[k] for k in ['month', 'events', 'sessions', 'log_versions', 'app_versions', 'order', 'coverage', 'evaluation_resolved', 'evaluation_positive', 'evaluation_negative', 'evaluation_unresolved', 'orphan_events', 'rule_counts']}, indent=2), flush=True)
    return report
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['build', 'freeze'])
    p.add_argument('--month', choices=['202605', '202606'])
    a = p.parse_args()
    if a.action == 'freeze':
        print(json.dumps(freeze(), indent=2))
    else:
        build(a.month)
