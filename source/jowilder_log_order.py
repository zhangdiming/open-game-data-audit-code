import itertools
import json
from pathlib import Path
from audit_official_answers import rows as raw_rows, literal
REPORTS = {}
FILE_ORDER_ANSWERS = {}

def replay_choices(records, mapping):
    current = [None] * 19
    pending = [None] * 19
    answers = [[] for _ in range(19)]
    for r in records:
        event = r['event_name']
        if event not in ('CUSTOM.11', 'CUSTOM.20'):
            continue
        e = json.loads(r['event_data'])
        cmd = e.get('cur_cmd_type')
        fqid = e.get('cur_cmd_fqid')
        mapped = None
        if cmd == 2:
            mapped = mapping[f"{fqid}{json.loads(r['game_state']).get('level')}"]
        for q in range(19):
            if event == 'CUSTOM.20':
                valid = current[q] == q and q in (10, 16)
            else:
                if cmd == 2:
                    current[q] = mapped
                valid = current[q] == q
            if not valid:
                continue
            if event == 'CUSTOM.20' and pending[q] and fqid:
                pending[q] = e.get('interacted_fqid')
                continue
            if cmd == 2:
                current[q] = mapped
                pending[q] = e.get('interacted_fqid')
            elif cmd == 1 and pending[q]:
                answers[q].append(pending[q])
                pending[q] = None
    return answers

def rows(path):
    if not path.name.endswith('-events.zip'):
        yield from raw_rows(path)
        return
    seen = set()
    report = {'sessions': 0, 'events': 0, 'reordered_sessions': 0, 'raw_index_decreases': 0, 'duplicate_indices': 0, 'timestamp_min': None, 'timestamp_max': None, 'order': 'session-local unique integer index; file block order between sessions irrelevant', 'source': 'cache/ogd-Event-df72162.py:EventSequenceIndex and ColumnNames/ColumnValues'}
    mapping = literal('_answer_fqid_to_q_num', Path(__file__).resolve().parents[1] / 'cache/ogd-Enumerators-df72162.py')
    FILE_ORDER_ANSWERS[path.name] = {}
    for sid, it in itertools.groupby(raw_rows(path), key=lambda r: r['session_id']):
        if sid in seen:
            raise ValueError('Export reopens a session block; require documented ordering repair')
        seen.add(sid)
        records = list(it)
        indices = [int(r['index']) for r in records]
        if len(set(indices)) != len(indices):
            raise ValueError('Duplicate event-sequence indices; order unresolved')
        decrease = sum((b < a for a, b in zip(indices, indices[1:])))
        report['raw_index_decreases'] += decrease
        report['reordered_sessions'] += int(decrease > 0)
        report['sessions'] += 1
        report['events'] += len(records)
        FILE_ORDER_ANSWERS[path.name][sid] = replay_choices(records, mapping)
        records.sort(key=lambda r: int(r['index']))
        for r in records:
            t = r['timestamp']
            if report['timestamp_min'] is None or t < report['timestamp_min']:
                report['timestamp_min'] = t
            if report['timestamp_max'] is None or t > report['timestamp_max']:
                report['timestamp_max'] = t
            yield r
    REPORTS[path.name] = report
