import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parents[1]
OUT = B / 'build/publication'
OUT.mkdir(parents=True, exist_ok=True)
inputs = {}

def read(name):
    p = B / name
    inputs[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())

j = read('build/transfer-validation/jowilder/202402/contract-audit.json')
p = read('build/transfer-validation/jowilder/prediction/results.json')
c = read('build/dedup-validation/comparison-202606.json')
semantics = {}
for month in ('202605', '202606', '202608'):
    b = read(f'build/dedup-validation/production-branch/{month}.json')
    s = b['semantic_evaluation_counts']
    semantics[month] = {'first_rejection': b['cohorts']['combined']['rejection'],
                        'later_completion': s['rejection_then_completion'],
                        'unique_candidate': s['unique_source_candidate'],
                        'ambiguous': s.get('ambiguous_source_candidates', 0),
                        'no_candidate': s.get('no_source_candidate', 0), 'episodes': s['episodes']}
l = read('build/third-game/202601/audit.json')
matrix = [[0, 0], [0, 0]]
ep = B / 'build/third-game/202601/episodes.jsonl'
with ep.open('rb') as f: inputs[str(ep.relative_to(B))] = hashlib.file_digest(f, 'sha256').hexdigest()
for line in ep.open():
    r = json.loads(line)
    if not r['split_excluded'] and r['selection_flag'] in (0, 1) and r['label'] in (0, 1):
        matrix[r['selection_flag']][r['label']] += 1
assert sum(map(sum, matrix)) == 79914
assert matrix[0][1] + matrix[1][0] == 3624
d = {'jowilder': {'n': j['triggered_units'],
                 'checks': {name: j['counts']['checkpoint/full/' + name] for name in ('feature_availability', 'pre_outcome_timing', 'target_agreement', 'deployment_version')},
                 'brier': p['primary_brier']['all'],
                 'primary_contrast': next(x for x in p['contrasts'] if x['role'] == 'primary' and x['group'] == 'all')},
     'aqualab': {'june_cohorts': c['cohorts'], 'june_difference': c['restored_minus_old']['rejection_fraction_all'], 'feedback': semantics},
     'lakeland': {'metrics': l['task_metrics']['placement'], 'paired_matrix': matrix},
     'source_sha256': inputs}
(OUT / 'figure-data.json').write_text(json.dumps(d, indent=2) + '\n')
print(json.dumps({'source_files': len(inputs), 'paired_matrix': matrix}))
