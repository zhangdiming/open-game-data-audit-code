import argparse
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
B = Path(__file__).resolve().parents[1]
csv.field_size_limit(sys.maxsize)
EVENTS = list(json.loads((B / 'cache/shadowspect-docs/0cf0d57/schemas/SHADOWSPECT.json.template').read_text())['events'])
STARTS = ('start_level', 'puzzle_started')

def scalar(v):
    if not isinstance(v, dict):
        return v
    for k in ('string_value', 'int_value', 'double_value', 'float_value'):
        if v.get(k) is not None:
            return v[k]
    return None

def load(months):
    arch = json.loads((B / 'build/shadowspect/archives.json').read_text())
    by_session = defaultdict(list)
    for month in months:
        with zipfile.ZipFile(B / arch[month]['file']) as z:
            name = next((n for n in z.namelist() if n.endswith('.tsv')))
            reader = csv.reader(io.TextIOWrapper(z.open(name), encoding='utf-8-sig'), delimiter='\t')
            header = next(reader)
            col = {h: i for i, h in enumerate(header)}
            for values in reader:
                by_session[values[col['session_id']]].append((tuple(values), col))
    return by_session

def counts_vector(events):
    c = Counter(events)
    known = [c.get(e, 0) for e in EVENTS]
    return [math.log1p(v) for v in known + [len(events) - sum(known)]] + [math.log1p(len(events)), math.log1p(0), -1]

def replay(months):
    units = {}
    for sid, raw in load(months).items():
        kept, seen = ([], set())
        for values, col in raw:
            if values not in seen:
                seen.add(values)
                kept.append((values, col))
        ev, task, corr = ([], [], [])
        for values, col in kept:
            data = json.loads(values[col['event_data']] or '{}')
            data = {k: scalar(v) for k, v in data.items()} if isinstance(data, dict) else {}
            ev.append(values[col['event_name']])
            task.append(data.get('task_id'))
            corr.append(data.get('correct'))
        key = hashlib.sha256(sid.encode()).hexdigest()
        starts = [i for i, e in enumerate(ev) if e in STARTS]
        opens = []
        for i in starts:
            if opens:
                p = opens[-1]
                last_start = max((j for j in starts if j < i))
                between = [e for e in ev[last_start + 1:i] if e in EVENTS]
                docs_since_open = [e for e in ev[p + 1:i] if e in EVENTS and e not in STARTS]
                closed = any((e in ('exit_to_menu', 'disconnect', 'puzzle_complete') for e in ev[p + 1:i]))
                if task[i] == task[p] and (not docs_since_open) and (not between) and (not closed):
                    continue
            opens.append(i)
        for n, o in enumerate(opens, 1):
            nxt = opens[n] if n < len(opens) else len(ev)
            end, reason = (None, 'observed_session_end')
            for j in range(o + 1, len(ev)):
                if ev[j] in STARTS and j >= nxt:
                    end, reason = (j, 'start')
                    break
                if ev[j] in ('exit_to_menu', 'disconnect', 'puzzle_complete'):
                    end, reason = (j, ev[j])
                    break
            if reason == 'start' and end != nxt:
                raise AssertionError('start closure mismatch')
            label = {'puzzle_complete': 1, 'exit_to_menu': 0, 'disconnect': 0, 'start': 0}.get(reason)
            units[f'{key}:{n}:completion'] = {'label': label, 'cutoff': o + 1, 'outcome': end, 'features': counts_vector(ev[:o + 1])}
            span_end = end if end is not None else len(ev)
            checks = [j for j in range(o + 1, span_end) if ev[j] == 'check_solution']
            if checks:
                c0 = corr[checks[0]]
                parts = [p.strip().lower() for p in str(c0).split(',')] if c0 is not None else []
                cand = int(all((p == 'true' for p in parts))) if parts and all((p in ('true', 'false') for p in parts)) else None
                if len(checks) > 1:
                    ref = 0
                elif reason == 'puzzle_complete':
                    ref = 1
                elif reason == 'observed_session_end':
                    ref = None
                else:
                    ref = 0
                units[f'{key}:{n}:first_submission'] = {'label': cand, 'cutoff': checks[0], 'outcome': checks[0], 'features': counts_vector(ev[:checks[0]]), 'documentation_reference': ref}
    return units

def main(stage, months):
    replayed = replay(months)
    diffs = Counter()
    examples = []
    n = 0
    with (B / f'build/shadowspect/{stage}/units.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            u = r['unit']
            n += 1
            q = replayed.pop(u['unit_id'], None)
            if q is None:
                diffs['missing_in_replay'] += 1
                continue
            for field, a, b in [('label', u['label'], q['label']), ('cutoff', u['cutoff'], q['cutoff']), ('outcome', u['outcome_position'], q['outcome'])]:
                if a != b:
                    diffs[field] += 1
            fa = r['features'][:len(EVENTS) + 2]
            fb = q['features'][:len(EVENTS) + 2]
            if any((abs(x - y) > 1e-12 for x, y in zip(fa, fb))):
                diffs['features'] += 1
            if r['family'] == 'first_submission' and r['documentation_reference'] != q['documentation_reference']:
                diffs['documentation_reference'] += 1
            if sum(diffs.values()) and len(examples) < 5 and diffs:
                examples.append(u['unit_id'])
    diffs['extra_in_replay'] = len(replayed)
    result = {'stage': stage, 'units_compared': n, 'differences': dict(diffs), 'examples': examples[:5], 'scope': 'Separate implementation over raw TSV rows; agreement checks implementation, not semantic truth'}
    (B / f'build/shadowspect/{stage}/verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['development', 'confirmation'])
    a = p.parse_args()
    sel = json.loads((B / 'source/protocol-shadowspect-transfer.json').read_text())['release_selection']
    main(a.stage, sel['development_months'] if a.stage == 'development' else sel['confirmation_months'])
