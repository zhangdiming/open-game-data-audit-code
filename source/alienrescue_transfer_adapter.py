import argparse
import csv
import datetime
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from transfer_audit_core import PrefixAccumulator, audit
B = Path(__file__).resolve().parents[1]
DATA = B / 'cache/alienrescue'
OUT = B / 'build/alienrescue'
FORMAT = '%A, %B %d, %Y %I:%M %p'
TOOLS = {'Alien DB': 'Alien Database', 'solar-system-db': 'Solar System Database', 'MissionDB': 'Missions Database', 'missions-db': 'Missions Database', 'Concepts DB': 'Concepts Database', 'conceptDB': 'Concepts Database', 'spectra': 'Spectra', 'periodic-table': 'Periodic Table', 'Notebook': 'Notebook', 'Probe Design': 'Probe Design Center', 'probeDesign': 'Probe Design Center', 'missionControl': 'Mission Control Center', 'CommunicationCenter': 'Message Tool / Problem Solution Form'}
CATEGORIES = ('Alien Database', 'Solar System Database', 'Missions Database', 'Concepts Database', 'Spectra', 'Periodic Table', 'Notebook', 'Probe Design Center', 'Mission Control Center', 'Message Tool / Problem Solution Form')
MESSAGE_TOOL = 'CommunicationCenter'
VERBS = ('Click', 'Open', 'Close', 'Select', 'Add', 'Create', 'Edit', 'Change')
ALIENS = ('Jakala-Tay', 'Akona', 'Eolani', 'Sylcari', 'Kaylid', 'Wroft')
KEYWORDS = ('correct', 'score', 'feedback', 'success', 'submit', 'complete', 'grade')
TARGET = 'jakala_tay_solution'
DURATION_COLUMN = 'Communication Center'

def digest(x):
    return hashlib.sha256(str(x).encode()).hexdigest()

def split_of(uid):
    return 'development' if digest(uid)[0] in '012' else 'confirmation'

def table(name, delimiter):
    with (DATA / name).open(newline='', encoding='utf-8-sig') as f:
        r = csv.reader(f, delimiter=delimiter)
        head = [h.strip('|').replace('__dataLog__', '') for h in next(r)]
        for i, row in enumerate(r):
            yield (i, dict(zip(head, row)))

def minute(ts):
    try:
        return datetime.datetime.strptime(ts.strip(), FORMAT)
    except ValueError:
        return None

def writing(tool, note):
    if tool != MESSAGE_TOOL:
        return False
    return note in ('Write Recommendation', 'Submit') or note in ALIENS or (note.isupper() and '/' not in note)

def documented_action(action):
    return action.split(' ')[0].rstrip(':') in VERBS

def read_outcomes(split):
    rows, ids = ([], Counter())
    for _, d in table('Duration_Charateristics.csv', ','):
        ids[d['userId']] += 1
        if split_of(d['userId']) == split:
            rows.append({'uid': d['userId'], 'score': d['solution_score'], 'message_tool_duration': d[DURATION_COLUMN]})
    return (rows, ids)

def run(split):
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    summary, aux, metrics = (Counter(), Counter(), Counter())
    per = defaultdict(list)
    log_ids = set()
    for i, d in table('Log_Raw.csv', '\t'):
        log_ids.add(d['userId'])
        if split_of(d['userId']) == split:
            per[d['userId']].append((i, d['action'], d['note'], d['timestamp'], d['tool']))
    out_rows, table_ids = read_outcomes(split)
    scores = defaultdict(set)
    for r in out_rows:
        scores[r['uid']].add(r['score'])
    summary.update(log_players_all=len(log_ids), table_rows_all=sum(table_ids.values()), table_ids_all=len(table_ids), table_ids_repeated_all=sum((1 for v in table_ids.values() if v > 1)), table_ids_without_log_all=len(set(table_ids) - log_ids), log_ids_without_table_all=len(log_ids - set(table_ids)), table_rows_split=len(out_rows), table_rows_split_matching_log=sum((r['uid'] in log_ids for r in out_rows)))
    states = defaultdict(Counter)
    with (OUT / f'{split}-units.jsonl').open('w') as uf:
        for uid, raw in sorted(per.items(), key=lambda x: digest(x[0])):
            pk = digest(uid)
            seen, rows = (set(), [])
            for r in raw:
                key = r[1:]
                if key in seen:
                    summary['exact_rows_removed'] += 1
                else:
                    seen.add(key)
                    rows.append(r)
            summary['players'] += 1
            summary['raw_events'] += len(raw)
            summary['events'] += len(rows)
            summary['players_with_removed_rows'] += int(len(rows) != len(raw))
            parsed = [(minute(r[3]), r) for r in rows]
            aux['unparsed_timestamps'] += sum((1 for t, _ in parsed if t is None))
            stamps = [t for t, _ in parsed if t is not None]
            metrics['h6_players_timestamp_decrease'] += int(any((b < a for a, b in zip(stamps, stamps[1:]))))
            for _, r in parsed:
                action, note, tool = (r[1], r[2], r[4])
                metrics['h7_events_undocumented'] += int(not documented_action(action) or tool not in TOOLS or minute(r[3]) is None)
                metrics['h7_undocumented_action'] += int(not documented_action(action))
                metrics['h7_undocumented_tool'] += int(tool not in TOOLS)
                hit = [k for k in KEYWORDS if any((k in v.lower() for v in (action, tool, note)))]
                metrics['h2h3_events_keyword'] += int(bool(hit))
                for k in hit:
                    aux['h2h3_keyword_' + k] += 1
            ordered = sorted([(t, r) for t, r in parsed if t is not None], key=lambda x: (x[0], x[1][0]))
            aux['adjacent_pairs'] += max(len(ordered) - 1, 0)
            aux['adjacent_pairs_same_minute_other_tool'] += sum((1 for a, b in zip(ordered, ordered[1:]) if a[0] == b[0] and a[1][4] != b[1][4]))
            acc = PrefixAccumulator(CATEGORIES)
            snaps = []
            for pos, (_, r) in enumerate(ordered):
                snaps.append(list(acc.snapshot()))
                acc.observe(TOOLS.get(r[4]), None, pos)
            snaps.append(list(acc.snapshot()))
            wpos = [p for p, (_, r) in enumerate(ordered) if writing(r[4], r[2])]
            cutoff = wpos[0] if wpos else None
            outcome = wpos[-1] if wpos else None
            latest, feats = (None, None)
            if cutoff is not None:
                cm = ordered[cutoff][0]
                k = next((p for p, (t, _) in enumerate(ordered) if t >= cm))
                latest, feats = (k - 1, snaps[k])
                aux['prefix_events_excluded_same_minute'] += cutoff - k
                aux['units_cutoff_minute_shared_with_other_tool'] += int(any((t == cm and r[4] != MESSAGE_TOOL for t, r in ordered)))
                first_t, last_t = (ordered[wpos[0]][0], ordered[wpos[-1]][0])
                metrics['h4_units_with_writing'] += 1
                metrics['h4_units_separated'] += int(any((first_t < t < last_t and TOOLS.get(r[4]) not in (None, CATEGORIES[-1]) for t, r in ordered)))
            submits = [p for p in wpos if ordered[p][1][2] == 'Submit']
            aux['units_with_submit'] += int(bool(submits))
            aux['units_with_two_or_more_submits'] += int(len(submits) >= 2)
            source_target = None
            if submits:
                named = [ordered[p][1][2] for p in wpos if p < submits[-1] and ordered[p][1][2] in ALIENS]
                if named:
                    source_target = TARGET if named[-1] == 'Jakala-Tay' else named[-1].lower() + '_solution'
            labels = scores.get(uid, set())
            label = int(next(iter(labels))) if len(labels) == 1 else None
            aux['units_conflicting_scores'] += int(len(labels) > 1)
            unit = {'unit_id': pk, 'target_id': TARGET, 'window': 'prefix', 'label': label, 'cutoff': cutoff, 'feature_latest_available': latest, 'feature_trace_complete': cutoff is not None, 'outcome_position': outcome, 'intended_pre_outcome': True, 'candidate_label': label, 'reference_label': None, 'target_evidence': [], 'outcome_scan_complete': True, 'source_target_id': source_target, 'mapping_evidence': ['note field of Message Tool clicks names the alien before Submit'] if source_target else [], 'eligible_at_boundary': uid in table_ids, 'reference_eligibility': None, 'eligibility_positions': None, 'eligibility_evidence': [], 'deployed_revision': None, 'reference_revision': None, 'version_evidence': []}
            checks = audit(unit)
            st = {k: v['state'] for k, v in checks.items()}
            for k, s in st.items():
                states[k][s] += 1
            uf.write(json.dumps({'player_key': pk, 'unit': unit, 'features': feats, 'states': st, 'events': len(ordered), 'writing_events': len(wpos), 'submits': len(submits), 'session_minutes': (ordered[-1][0] - ordered[0][0]).total_seconds() / 60 if ordered else None}, separators=(',', ':')) + '\n')
    h1 = sum((1 for r in out_rows if float(r['message_tool_duration'] or 0) > 0))
    score_dist = Counter((r['score'] for r in out_rows))
    result = {'split': split, 'summary': dict(summary), 'core_states': {k: dict(v) for k, v in states.items()}, 'hazard_metrics': dict(metrics, h1_rows_message_tool_duration_positive=h1, h1_rows=len(out_rows)), 'auxiliary': dict(aux), 'solution_score_rows': dict(sorted(score_dist.items())), 'machine_elapsed_seconds': round(time.monotonic() - started, 1), 'scope': 'Author-executed prospective transfer; no game source; documentation-conditioned predicates'}
    (OUT / f'{split}-audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=['development', 'confirmation'])
    run(p.parse_args().split)
