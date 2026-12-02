import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
B = Path(__file__).resolve().parents[1]
OUT = B / 'build/discovery-comparison'
JO = B / 'build/transfer-validation/jowilder'
LAKELAND_FEATURES = ['gamestate', 'startgame', 'checkpoint', 'selectbuy', 'buy', 'cancelbuy', 'endgame', 'other', 'total_events', 'distinct_levels', 'last_level']

def metrics(flagged, pos, neg):
    tp, fp = (len(flagged & pos), len(flagged & neg))
    return {'flagged': len(flagged & (pos | neg)), 'true_positive': tp, 'false_positive': fp, 'recall': round(tp / len(pos), 6) if pos else None, 'precision': round(tp / (tp + fp), 6) if tp + fp else None}

def jowilder_states(month):
    states = {}
    with (JO / month / 'contract-records.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if r['unit']['window'] == 'checkpoint':
                full = r['checks']['full']
                states[r['unit']['unit_id']] = (full['pre_outcome_timing']['state'], full['target_agreement']['state'])
    return states

def sets(states, i):
    return ({k for k, v in states.items() if v[i] == 'violated'}, {k for k, v in states.items() if v[i] == 'supported'})

def jowilder(results):
    out = {}
    tables = {m: pd.read_csv(JO / m / 'checkpoint-features.csv') for m in ('202401', '202402')}
    for t in tables.values():
        t['unit_id'] = t['session_key'] + ':' + t['question'].astype(str)
    w3a = results['jowilder']['W3a']
    for month, key in (('202402', 'flags_reference'), ('202401', 'flags_development')):
        st = jowilder_states(month)
        r1, r1n = sets(st, 0)
        r2, r2n = sets(st, 1)
        t = tables[month]
        by_question = t.assign(r1=t.unit_id.isin(r1), known=t.unit_id.isin(r1 | r1n)).groupby('question')[['r1', 'known']].sum()
        res = {'r1_units_by_question': {str(q): [int(a), int(b)] for q, (a, b) in by_question.iterrows() if a}}
        for thr, rows in w3a[key].items():
            targets = sorted({r['target'] for r in rows}, key=int)
            flagged = set(t.loc[t.question.astype(str).isin(targets), 'unit_id'])
            res[thr] = {'targets': targets, 'features': sorted({r['feature'] for r in rows}), 'R1': metrics(flagged, r1, r1n), 'R2': metrics(flagged, r2, r2n)}
        out[f'W3a_{month}'] = res
    dev, test = (tables['202401'], tables['202402'])
    st = jowilder_states('202402')
    r1, r1n = sets(st, 0)
    r2, r2n = sets(st, 1)
    over = set()
    detail = {}
    for c in ('log_count_custom_11', 'log_count_custom_16', 'log_count_custom_20', 'log_count_custom_22', 'log_count_custom_5'):
        ids = set(test.loc[test[c] > dev[c].max(), 'unit_id'])
        over |= ids
        detail[c] = len(ids)
    out['W1_range_failures'] = {'units_by_column': detail, 'units': len(over), 'R1': metrics(over, r1, r1n), 'R2': metrics(over, r2, r2n)}
    features = ['question'] + [c for c in test.columns if c.startswith('log_') or c == 'last_numeric_level']
    groups = test.groupby(features, dropna=False)['y'].transform('nunique')
    conflicting = set(test.loc[groups > 1, 'unit_id'])
    out['W3b_conflicting_labels'] = {'units': len(conflicting), 'share': round(len(conflicting) / len(test), 6), 'R1': metrics(conflicting, r1, r1n), 'R2': metrics(conflicting, r2, r2n), 'by_question': dict(Counter(test.loc[groups > 1, 'question'].astype(str)))}
    single = [c for c in features if test[c].nunique(dropna=False) == 1]
    out['W3b_single_value'] = {c: float(test[c].iloc[0]) for c in single}
    return out

def lakeland():
    out = {}
    rows = {}
    for month in ('202508', '202601'):
        recs = []
        with (B / f'build/third-game/{month}/units.jsonl').open() as f:
            for line in f:
                r = json.loads(line)
                if r['split_excluded'] or r['unit']['label'] is None:
                    continue
                recs.append([r['unit']['unit_id'], r['family'], int(r['unit']['label'])] + list(r['features']))
        rows[month] = pd.DataFrame(recs, columns=['unit_id', 'family', 'y'] + LAKELAND_FEATURES)
    dev, test = (rows['202508'], rows['202601'])
    pos, neg, later_diff = (set(), set(), [])
    with (B / 'build/third-game/202601/episodes.jsonl').open() as f:
        for line in f:
            e = json.loads(line)
            if e['split_excluded']:
                continue
            if e['selection_flag_differs_from_placement']:
                pos.add(e['unit_id'])
            elif e['label'] is not None and e['selection_flag'] is not None:
                neg.add(e['unit_id'])
                if any((b['flag'] is not None and b['flag'] != e['selection_flag'] for b in e['buys'])):
                    later_diff.append([b['flag'] for b in e['buys']])
    no_start = test.loc[test.startgame < dev.startgame.min()]
    out['W1_startgame_below_development_minimum'] = {'units': len(no_start), 'by_family': dict(Counter(no_start.family)), 'startgame_values': sorted(set(no_start.startgame.round(6))), 'total_events_quartiles': [round(float(x), 3) for x in np.expm1(no_start.total_events).quantile([0.25, 0.5, 0.75])], 'R4': metrics(set(no_start.unit_id), pos, neg)}
    many_cancel = test.loc[test.cancelbuy > dev.cancelbuy.max()]
    out['W1_cancelbuy_above_development_maximum'] = {'units': len(many_cancel), 'by_family': dict(Counter(many_cancel.family)), 'R4': metrics(set(many_cancel.unit_id), pos, neg)}
    feats = ['family'] + LAKELAND_FEATURES
    groups = test.groupby(feats)['y'].transform('nunique')
    conflicting = set(test.loc[groups > 1, 'unit_id'])
    out['W3b_conflicting_labels'] = {'units': len(conflicting), 'share': round(len(conflicting) / len(test), 6), 'by_family': dict(Counter(test.loc[groups > 1, 'family'])), 'R4': metrics(conflicting, pos, neg)}
    out['W3b_single_value'] = [c for c in LAKELAND_FEATURES if test[c].nunique() == 1]
    out['W5_false_positive_patterns'] = dict(Counter((json.dumps(x) for x in later_diff)).most_common(8))
    out['W5_false_positives'] = len(later_diff)
    return out

def jowilder_trigger_control(results):
    from sklearn.metrics import roc_auc_score
    rows = results['jowilder']['W3a']['flags_development']['0.7']
    out = {}
    for name in ('checkpoint', 'trigger'):
        t = pd.read_csv(JO / '202401' / f'{name}-features.csv')
        for r in rows:
            part = t.loc[(t.question.astype(str) == r['target']) & t.y.notna() & t[r['feature']].notna()]
            x = part[r['feature']].to_numpy(dtype=float)
            a = roc_auc_score(part.y, x) if part.y.nunique() == 2 and x.std() > 0 else None
            out.setdefault(f"q{r['target']}:{r['feature']}", {})[name] = None if a is None else round(max(a, 1 - a), 6)
    return out

def lakeland_no_start_sessions(keys):
    import csv
    import hashlib
    import io
    import sys
    import zipfile
    csv.field_size_limit(sys.maxsize)
    first, last, has_start, names = ({}, {}, Counter(), {})
    with zipfile.ZipFile(B / 'cache/lakeland-202601-events.zip') as z:
        member = max(z.infolist(), key=lambda v: v.file_size)
        for r in csv.DictReader(io.TextIOWrapper(z.open(member), encoding='utf-8-sig'), delimiter='\t'):
            sk = hashlib.sha256(str(r['session_id']).encode()).hexdigest()
            if sk not in keys:
                continue
            ts = r['timestamp']
            first[sk] = min(first.get(sk, ts), ts)
            last[sk] = max(last.get(sk, ts), ts)
            if sk not in names:
                names[sk] = r['event_name']
            has_start[sk] += int(r['event_name'] == 'CUSTOM.1')
    starts = sorted(first.values())
    return {'sessions': len(keys), 'found': len(first), 'first_event_name': dict(Counter(names.values())), 'sessions_with_any_startgame_event': sum((1 for k in first if has_start[k])), 'first_timestamp_range': [starts[0], starts[-1]] if starts else None, 'first_event_on_2026_01_01': sum((1 for v in first.values() if v.startswith('2026-01-01'))), 'last_event_on_2026_01_31': sum((1 for v in last.values() if v.startswith('2026-01-31')))}

def main():
    results = json.loads((OUT / 'results.json').read_text())['workflows']
    loc = {'jowilder': jowilder(results), 'lakeland': lakeland()}
    loc['jowilder']['W3a_trigger_window_control_202401'] = jowilder_trigger_control(results)
    keys = set()
    with (B / 'build/third-game/202601/units.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if not r['split_excluded'] and r['unit']['label'] is not None and (r['features'][1] == 0):
                keys.add(r['session_key'])
    loc['lakeland']['W1_startgame_sessions_raw'] = lakeland_no_start_sessions(keys)
    (OUT / 'alert-localization.json').write_text(json.dumps(loc, indent=2) + '\n')
    print(json.dumps(loc, indent=1)[:6000])
if __name__ == '__main__':
    main()
