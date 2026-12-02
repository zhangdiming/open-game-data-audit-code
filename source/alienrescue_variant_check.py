import csv, hashlib, json
from collections import defaultdict
from pathlib import Path
B = Path(__file__).resolve().parents[1]
data, units_path = (str(B / 'cache/alienrescue'), str(B / 'build/alienrescue/confirmation-units.jsonl'))
ALIENS = ('Jakala-Tay', 'Akona', 'Eolani', 'Sylcari', 'Kaylid', 'Wroft')

def rows(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        r = csv.reader(f, delimiter='\t')
        head = [h.strip('|').replace('__dataLog__', '') for h in next(r)]
        for row in r:
            yield dict(zip(head, row))
conf = lambda uid: hashlib.sha256(uid.encode()).hexdigest()[0] not in '012'
dedup = defaultdict(dict)
for d in rows(data + '/Log_Raw.csv'):
    if conf(d['userId']):
        dedup[d['userId']].setdefault((d['action'], d['note'], d['timestamp'], d['tool']), None)
variant = defaultdict(list)
for uid, player in dedup.items():
    for k in player:
        if k[3] == 'Communication Center' and (k[1] in ('Write Recommendation', 'Submit') or k[1] in ALIENS or (k[1].isupper() and '/' not in k[1])):
            variant[uid].append(k)
units = {u['player_key']: u for u in map(json.loads, open(units_path))}
out = {'players_with_variant_writing': len(variant), 'variant_writing_events': sum(map(len, variant.values()))}
for uid, ks in variant.items():
    u = units.get(hashlib.sha256(uid.encode()).hexdigest())
    out['player_found_in_units'] = u is not None
    out['variant_submits'] = sum((1 for k in ks if k[1] == 'Submit'))
    out['player_writing_events_under_frozen_mapping'] = u['writing_events'] if u else None
    out['player_states'] = {k: u['states'][k] for k in ('feature_availability', 'pre_outcome_timing', 'missingness', 'task_mapping')} if u else None
out['missingness_violated_units'] = sum((1 for u in units.values() if u['states']['missingness'] == 'violated'))
out['missingness_violated_with_zero_writing'] = sum((1 for u in units.values() if u['states']['missingness'] == 'violated' and u['writing_events'] == 0))
out['phase'] = 'post hoc, decided after scoring; the frozen adapter outputs and scores are unchanged'
(B / 'build/alienrescue/posthoc-variant-player.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
