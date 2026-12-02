import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path
import pandas as pd
from compare_audit_increment import evaluate
B = Path(__file__).resolve().parents[1]

def check(month):
    dest = B / 'build/third-game' / month
    records = [json.loads(x) for x in (dest / 'units.jsonl').open()]
    episodes = {r['unit_id']: r for r in map(json.loads, (dest / 'episodes.jsonl').open())}
    bysession = defaultdict(list)
    identities = defaultdict(set)
    raw_count = 0
    enum_to_category = {0: 0, 1: 1, 2: 2, 6: 3, 7: 4, 8: 5, 23: 6}
    with zipfile.ZipFile(B / f'cache/lakeland-{month}-events.zip') as archive:
        name = next((n for n in archive.namelist() if n.endswith('_events.tsv')))
        raw = csv.reader(io.TextIOWrapper(archive.open(name), encoding='utf-8-sig'), delimiter='\t')
        header = next(raw)
        col = {x: i for i, x in enumerate(header)}
        for row in raw:
            sk = hashlib.sha256(row[col['session_id']].encode()).hexdigest()
            index = int(row[col['index']]) if row[col['index']].lstrip('-').isdigit() else -1
            name = row[col['event_name']]
            event = int(name[7:]) if name.startswith('CUSTOM.') else -999
            d = json.loads(row[col['event_data']]) if event in (6, 7) else {}
            data = {k: d.get(k) for k in ('buy', 'success', 'cost', 'curr_money')}
            signature = hashlib.sha256(json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode()).digest()
            bysession[sk].append((index, event, data, signature, row[col['log_version']]))
            ud = json.loads(row[col['user_data']] or '{}')
            for kind, value in [('browser_cookie', ud.get('persistent_session_id')), ('export_user', row[col['user_id']])]:
                if value not in (None, '', 'null', 'None', '0', 0):
                    identities[sk].add(kind + ':' + hashlib.sha256(str(value).encode()).hexdigest())
            raw_count += 1
    units = defaultdict(list)
    for r in records:
        units[r['session_key']].append(r)
    audit = json.loads((dest / 'audit.json').read_text())
    previous = audit['previous']
    groups = json.loads((B / f'build/third-game/{previous}/groups.json').read_text()) if previous else {}
    prev_ids = {x for v in groups.values() for x in v}
    checked, max_error, removed, quarantined = (0, 0.0, 0, 0)
    semantic_differences = rejected_then_valid = 0
    for sk, events in bysession.items():
        unique = {v[3]: v for v in events}
        removed += len(events) - len(unique)
        events = sorted(unique.values(), key=lambda v: v[0])
        if any((x[0] < 0 for x in events)) or len({x[0] for x in events}) != len(events):
            assert sk not in units
            quarantined += 1
            continue
        mixed = any((sum((v.startswith(k + ':') for v in identities[sk])) > 1 for k in ('browser_cookie', 'export_user')))
        excluded = mixed or sk in groups or bool(identities[sk] & prev_ids)
        selected = [p for p, e in enumerate(events) if e[1] == 6]
        assert len(units[sk]) == 2 * len(selected)
        counter = [0] * 8
        needed = {r['unit']['cutoff'] for r in units[sk]}
        snapshots = {}
        for p in range(len(events) + 1):
            if p in needed:
                snapshots[p] = [math.log1p(n) for n in counter] + [math.log1p(p), 0.0, -1.0]
            if p < len(events):
                counter[enum_to_category.get(events[p][1], 7)] += 1
        for r in units[sk]:
            assert r['split_excluded'] == excluded
            u = r['unit']
            cutoff = u['cutoff']
            assert len(r['features']) == len(snapshots[cutoff])
            max_error = max(max_error, max((abs(a - b) for a, b in zip(r['features'], snapshots[cutoff]))))
            if r['family'] == 'affordability':
                d, version = (events[cutoff][2], events[cutoff][4])
                a, c = (d['curr_money'], d['cost'])
                numeric = all((type(v) in (int, float) and math.isfinite(v) for v in (a, c)))
                expected = int(a >= c) if numeric and version == '20' else None
                assert u['reference_label'] == expected
            else:
                start = cutoff - 1
                stop = next((p for p in range(cutoff, len(events)) if events[p][1] in (1, 6, 8, 23, 40)), len(events))
                buys = [p for p in range(cutoff, stop) if events[p][1] == 7]
                first = buys[0] if buys else None
                d = events[first][2] if first is not None else {}
                value = d.get('success')
                expected = int(value) if type(value) in (bool, int) and value in (0, 1) and (d.get('buy') == events[start][2]['buy']) else None
                assert (u['outcome_position'], u['label']) == (first, expected)
                ep = episodes[u['unit_id']]
                assert ep['close_position'] == stop
                assert ep['first_buy_index'] == (events[first][0] if first is not None else None)
                later = expected == 0 and any((events[p][2].get('success') in (1, True) and events[p][2].get('buy') == events[start][2]['buy'] for p in buys[1:]))
                assert ep['rejected_then_valid'] == later
                if not excluded:
                    rejected_then_valid += int(later)
                    selected_flag = events[start][2].get('success')
                    semantic_differences += int(expected is not None and type(selected_flag) in (bool, int) and (selected_flag in (0, 1)) and (expected != selected_flag))
            checked += 1
    assert raw_count == audit['summary']['raw_events']
    assert removed == audit['summary'].get('exact_rows_removed', 0)
    assert quarantined == audit['summary'].get('quarantined_sessions', 0)
    assert max_error == 0 and checked == len(records) == audit['all_units']
    assert semantic_differences == audit['task_metrics']['placement']['selection_flag_differs_from_placement']
    assert rejected_then_valid == audit['task_metrics']['placement']['rejected_then_valid']
    df = pd.DataFrame([r['unit'] for r in records])
    for k in ('label', 'candidate_label', 'reference_label', 'cutoff', 'outcome_position', 'feature_latest_available'):
        df[k] = pd.to_numeric(df[k], errors='raise').astype(float)
    native = evaluate(df)
    expected_states = pd.DataFrame([r['states'] for r in records])[list(native.columns)]
    disagreement = int(native.ne(expected_states).to_numpy().sum())
    assert disagreement == 0
    result = {'month': month, 'raw_events_replayed': raw_count, 'units_replayed': checked, 'feature_max_absolute_error': max_error, 'native_pandera_compared_states': int(native.size), 'native_pandera_disagreements': disagreement, 'semantic_differences_recomputed': semantic_differences, 'rejected_then_valid_recomputed': rejected_then_valid, 'scope': 'Separate raw interval/count replay and generic native predicate execution; not blind human annotation'}
    (dest / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('month')
    check(p.parse_args().month)
