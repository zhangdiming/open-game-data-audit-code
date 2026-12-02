import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
B = Path(__file__).resolve().parents[1]
DATA = B / 'cache/alienrescue'
OUT = B / 'build/alienrescue'
WORDS = ('correct', 'score', 'feedback', 'success', 'submit', 'complete', 'grade')
MAPPED = {'Alien DB', 'solar-system-db', 'MissionDB', 'missions-db', 'Concepts DB', 'conceptDB', 'spectra', 'periodic-table', 'Notebook', 'Probe Design', 'probeDesign', 'missionControl', 'CommunicationCenter'}
VERBS = ('Click', 'Open', 'Close', 'Select', 'Add', 'Create', 'Edit', 'Change')
ALIENS = ('Jakala-Tay', 'Akona', 'Eolani', 'Sylcari', 'Kaylid', 'Wroft')

def rows(name, delimiter):
    with (DATA / name).open(newline='', encoding='utf-8-sig') as f:
        r = csv.reader(f, delimiter=delimiter)
        head = [h.strip('|').replace('__dataLog__', '') for h in next(r)]
        for row in r:
            yield dict(zip(head, row))

def confirmation(uid):
    return hashlib.sha256(uid.encode()).hexdigest()[0] not in '012'

def main():
    log = [d for d in rows('Log_Raw.csv', '\t') if confirmation(d['userId'])]
    notes = Counter((d['note'] for d in log))
    keyed = Counter(((d['userId'], d['action'], d['note'], d['timestamp']) for d in log if d['tool'] in ('Console', 'Gate')))
    overlap = {}
    for name, tool in (('Consoles.csv', 'Console'), ('Gates.csv', 'Gate')):
        other = Counter(((d['userId'], d['action'], d['note'], d['timestamp']) for d in rows(name, '\t') if confirmation(d['userId'])))
        inlog = Counter({k: v for k, v in keyed.items()})
        overlap[name] = {'rows': sum(other.values()), 'matched_in_log_raw': sum((min(v, inlog[k]) for k, v in other.items())), 'log_raw_rows_of_tool': sum((1 for d in log if d['tool'] == tool))}
    units = [json.loads(l) for l in (OUT / 'confirmation-units.jsonl').read_text().splitlines()]
    minutes = sorted((u['session_minutes'] for u in units if u['session_minutes'] is not None))
    blank = sum((1 for d in rows('Duration_Charateristics.csv', ',') if confirmation(d['userId']) and d['userId'] == ''))
    hits = defaultdict(Counter)
    for d in log:
        for w in WORDS:
            for field in ('action', 'tool', 'note'):
                if w in d[field].lower():
                    hits[w][f"{d['tool']}|{field}"] += 1
    log_console = Counter(((d['userId'], d['action'], d['timestamp']) for d in log if d['tool'] == 'Console'))
    file_console = Counter(((d['userId'], d['action'], d['timestamp']) for d in rows('Consoles.csv', '\t') if confirmation(d['userId'])))
    console_ignoring_note = {'rows': sum(file_console.values()), 'matched_in_log_raw': sum((min(v, log_console[k]) for k, v in file_console.items()))}
    deduplicated = defaultdict(dict)
    for d in log:
        deduplicated[d['userId']].setdefault((d['action'], d['note'], d['timestamp'], d['tool']), None)
    events = [k for player in deduplicated.values() for k in player]
    tools = Counter((k[3] for k in events if k[3] not in MAPPED))
    verbs = Counter((k[0].split(' ')[0].rstrip(':') for k in events if k[0].split(' ')[0].rstrip(':') not in VERBS))
    separate_files = sum((1 for k in events if k[3] in ('Console', 'Gate')))
    variant = [(uid, k) for uid, player in deduplicated.items() for k in player if k[3] == 'Communication Center']
    variant_writing = [(uid, k) for uid, k in variant if k[1] in ('Write Recommendation', 'Submit') or k[1] in ALIENS or (k[1].isupper() and '/' not in k[1])]
    undocumented = sum((1 for k in events if k[3] not in MAPPED or k[0].split(' ')[0].rstrip(':') not in VERBS))
    result = {'preregistered_auxiliary': {'distinct_note_values': len(notes), 'console_gate_files_vs_log_raw': overlap, 'session_minutes': {'min': minutes[0], 'median': minutes[len(minutes) // 2], 'max': minutes[-1], 'units': len(minutes)}, 'outcome_rows_with_blank_id': blank}, 'post_hoc': {'keyword_matches_by_tool_and_field': {w: dict(c) for w, c in hits.items()}, 'consoles_matched_ignoring_note': console_ignoring_note, 'h7_tool_values_outside_frozen_mapping': dict(tools.most_common()), 'h7_action_first_words_outside_documented_verbs': dict(verbs.most_common()), 'h7_events_excluding_console_and_gate': {'undocumented': undocumented - separate_files, 'events': len(events) - separate_files}, 'message_tool_spelling_variant': {'events': len(variant), 'writing_events': len(variant_writing), 'units_with_writing_events': len({u for u, _ in variant_writing})}, 'note': 'Decided after scoring; descriptive only'}}
    (OUT / 'confirmation-auxiliary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
if __name__ == '__main__':
    main()
