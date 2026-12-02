import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from audit_official_answers import rows, sha
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/dedup-validation'

def verify(month):
    dest = OUT / 'exact' / month
    report = json.loads((dest / 'semantic-evidence.json').read_text())
    source = json.loads((OUT / 'semantic-source-map.json').read_text())
    for p, h in source['input_sha256'].items():
        assert sha(ROOT / p) == h, p
    for p, h in report['outputs_sha256'].items():
        assert sha(dest / p) == h, p
    assert report['input_sha256']['raw'] == sha(ROOT / f'cache/aqualab-{month}-events.zip')
    assert report['input_sha256']['source_map'] == sha(OUT / 'semantic-source-map.json')
    assert report['input_sha256']['source'] == sha(ROOT / 'source/aqualab_semantic_evidence.py')
    text_cache = {}

    def lines(path):
        if path not in text_cache:
            text_cache[path] = (ROOT / path).read_text(encoding='utf-8-sig').splitlines()
        return text_cache[path]
    for job, link in source['job_asset_links'].items():
        asset = '\n'.join(lines(link['job_asset']))
        meta = '\n'.join(lines(link['script'] + '.meta'))
        assert re.search('^\\s*m_Name:\\s*(\\S+)', asset, re.M)[1] == job
        assert re.search('m_Scripting:\\s*\\{[^}]*guid:\\s*(\\w+)', asset)[1] == link['script_guid']
        assert re.search('^guid:\\s*(\\w+)', meta, re.M)[1] == link['script_guid']
    wanted = defaultdict(set)
    seen = defaultdict(set)
    records = 0
    source_calls = 0
    candidates = 0
    for line in (dest / 'semantic-records.jsonl').open():
        r = json.loads(line)
        records += 1
        ids = set()
        sk = r['unit_id'].split(':')[0]
        for w in r['marker_witnesses']:
            node = source['nodes'][w['node_id']]
            assert r['job'] in node['job_ids']
            wanted[sk, w['index']].add((w['marker'], w['job'], w['node_id']))
            for call in w['load_calls']:
                literal = lines(w['source'])[call['line'] - 1].split('//', 1)[0]
                assert re.search('ArgueLoad\\(\\s*"?' + re.escape(call['value']) + '"?\\s*\\)', literal), literal
                ids.add(call['value'])
                source_calls += 1
        assert sorted(ids) == r['candidate_argument_ids']
        if r['identity_evidence'] == 'unique_source_candidate':
            assert len(ids) == 1
            candidates += 1
        elif r['identity_evidence'] == 'ambiguous_source_candidates':
            assert len(ids) > 1
        else:
            assert not ids
        assert r['deployed_source_binding'] == 'unknown'
    sid_keys = {}
    for r in rows(ROOT / f'cache/aqualab-{month}-events.zip'):
        if r['event_name'] not in ('script_began', 'script_line_displayed'):
            continue
        sid = r['session_id']
        if sid not in sid_keys:
            sid_keys[sid] = hashlib.sha256(sid.encode()).hexdigest()
        key = (sid_keys[sid], int(r['index']))
        if key in wanted:
            seen[key].add((r['event_name'], json.loads(r['game_state']).get('job_name'), json.loads(r['event_data']).get('node_id')))
    assert dict(seen) == dict(wanted)
    result = {'month': month, 'status': 'passed', 'records': records, 'unique_source_candidates': candidates, 'raw_marker_positions_verified': len(wanted), 'source_call_witnesses_verified': source_calls, 'job_asset_links_verified': len(source['job_asset_links']), 'scope': 'Source GUID chains, literal load calls, raw node markers and conditional identity categories. Does not establish deployment or correctness truth.', 'input_sha256': {'semantic_report': sha(dest / 'semantic-evidence.json'), 'verifier': sha(__file__)}}
    (dest / 'semantic-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('month', choices=['202605', '202606', '202608'])
    verify(p.parse_args().month)
