import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from audit_official_answers import rows, sha
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/dedup-validation'
SRC = ROOT / 'cache/wake-semantic-source'
LITERAL = re.compile('^[A-Za-z0-9_.-]+$')

def compile_source():
    manifest = json.loads((SRC / 'manifest.json').read_text())
    nodes = {}
    jobs = {}
    inputs = {}
    guid_to_script = {}
    script_jobs = defaultdict(set)
    asset_links = {}
    for item in manifest['files']:
        p = ROOT / item['path']
        if p.name.endswith('.leaf.meta'):
            guid = re.search('^guid:\\s*(\\w+)', p.read_text(), re.M)[1]
            guid_to_script[guid] = item['path'][:-5]
    for item in manifest['files']:
        p = ROOT / item['path']
        if not p.name.endswith('.asset'):
            continue
        text = p.read_text()
        m = re.search('m_Scripting:\\s*\\{[^}]*guid:\\s*(\\w+)', text)
        if not m:
            continue
        name = re.search('^\\s*m_Name:\\s*(\\S+)', text, re.M)[1]
        script = guid_to_script.get(m[1])
        if script:
            script_jobs[script].add(name)
            asset_links[name] = {'job_asset': item['path'], 'script': script, 'script_guid': m[1]}
    for item in manifest['files']:
        p = ROOT / item['path']
        assert sha(p) == item['sha256']
        inputs[item['path']] = item['sha256']
        if not p.name.endswith('.leaf'):
            continue
        lines = p.read_text(encoding='utf-8-sig').splitlines()
        base = None
        node = None
        for line_no, line in enumerate(lines, 1):
            line = line.split('//', 1)[0]
            m = re.match('\\s*#\\s*basePath\\s+(\\S+)', line, re.IGNORECASE)
            if m:
                base = m[1]
            m = re.match('\\s*::\\s*([^\\s]+)', line)
            if m and base:
                node = base + '.' + m[1].lstrip('.')
                assert node not in nodes, node
                nodes[node] = {'source': item['path'], 'line': line_no, 'base': base, 'job_ids': sorted(script_jobs[item['path']]), 'loads': [], 'facts': [], 'complete_lines': [], 'reject_lines': []}
            if node is None:
                continue
            for operation, argument in re.findall('\\b(ArgueLoad|ArgueFactSlot|ArgueComplete|ArgueRejectIncorrect|ArgueRejectFact)\\(([^)]*)\\)', line):
                arg = argument.split(',')[0].strip().strip('"')
                witness = {'line': line_no, 'value': arg, 'literal': bool(LITERAL.fullmatch(arg))}
                if operation == 'ArgueLoad':
                    nodes[node]['loads'].append(witness)
                elif operation == 'ArgueFactSlot':
                    nodes[node]['facts'].append(witness)
                elif operation == 'ArgueComplete':
                    nodes[node]['complete_lines'].append(line_no)
                else:
                    nodes[node]['reject_lines'].append({'line': line_no, 'operation': operation})
    for name, n in nodes.items():
        for job in n['job_ids']:
            j = jobs.setdefault(job, {'argument_ids': set(), 'literal_fact_union': set(), 'nonliteral_fact_slots': 0, 'source_files': set(), 'load_nodes': [], 'complete_nodes': [], 'reject_nodes': []})
            j['source_files'].add(n['source'])
            j['argument_ids'].update((x['value'] for x in n['loads'] if x['literal']))
            j['literal_fact_union'].update((x['value'] for x in n['facts'] if x['literal']))
            j['nonliteral_fact_slots'] += sum((not x['literal'] for x in n['facts']))
            if n['loads']:
                j['load_nodes'].append(name)
            if n['complete_lines']:
                j['complete_nodes'].append(name)
            if n['reject_lines']:
                j['reject_nodes'].append(name)
    for j in jobs.values():
        for k in ['argument_ids', 'literal_fact_union', 'source_files']:
            j[k] = sorted(j[k])
    result = {'commit': manifest['commit'], 'nodes': nodes, 'jobs': jobs, 'job_asset_links': asset_links, 'input_sha256': inputs, 'scope': 'Literal script calls and node identifiers. Job fact unions do not distinguish multiple claims or prove deployed correctness.', 'statistics': {'nodes': len(nodes), 'jobs': len(jobs), 'jobs_with_arguments': sum((bool(j['argument_ids']) for j in jobs.values())), 'jobs_with_multiple_arguments': sum((len(j['argument_ids']) > 1 for j in jobs.values()))}}
    (OUT / 'semantic-source-map.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['statistics']), flush=True)

def evaluate(month):
    dest = OUT / 'exact' / month
    report = json.loads((dest / 'audit.json').read_text())
    assert sha(dest / 'episodes.jsonl') == report['output_sha256']['episodes.jsonl']
    if month == '202608':
        from aqualab_dedup_validation import verify_confirmation_freeze
        verify_confirmation_freeze()
    source = json.loads((OUT / 'semantic-source-map.json').read_text())
    nodes = source['nodes']
    jobs = source['jobs']
    eps = [json.loads(x) for x in (dest / 'episodes.jsonl').read_text().splitlines()]
    by_session = defaultdict(list)
    for e in eps:
        by_session[e['session_key']].append(e)
    data = defaultdict(dict)
    sids = {}
    raw = ROOT / f'cache/aqualab-{month}-events.zip'
    for r in rows(raw):
        sid = r['session_id']
        if sid not in sids:
            sids[sid] = hashlib.sha256(sid.encode()).hexdigest()
        sk = sids[sid]
        if sk not in by_session:
            continue
        idx = int(r['index'])
        signature = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
        if idx in data[sk]:
            assert data[sk][idx][0] == signature
            continue
        event = r['event_name']
        ed = json.loads(r['event_data']) if event in ('script_began', 'script_line_displayed', 'fact_submitted', 'fact_rejected') else {}
        data[sk][idx] = (signature, event, json.loads(r['game_state']).get('job_name'), ed.get('node_id'), ed.get('fact_id'))
    stats = defaultdict(Counter)
    records = []
    for sk, episodes in by_session.items():
        trace = sorted(data[sk].items())
        markers = {}
        contexts = {}
        begin_positions = {e['trigger_position'] for e in episodes}
        for pos, (idx, (_, event, job, node, fact)) in enumerate(trace):
            if pos in begin_positions:
                contexts[pos] = dict(markers)
            if event in ('script_began', 'script_line_displayed'):
                markers[event] = {'position': pos, 'index': idx, 'job': job, 'node_id': node}
        for ep in episodes:
            start = ep['trigger_position']
            assert trace[start][0] == ep['trigger_index'] and trace[start][1][1] == 'begin_argument'
            job = ep['job']
            j = jobs.get(job)
            witnesses = []
            ids = set()
            for kind, m in contexts[start].items():
                n = nodes.get(m['node_id'])
                if m['job'] != job or not n or job not in n['job_ids']:
                    continue
                loads = [x for x in n['loads'] if x['literal']]
                ids.update((x['value'] for x in loads))
                if loads:
                    witnesses.append({'marker': kind, **m, 'source': n['source'], 'load_calls': loads})
            identity = 'unique_source_candidate' if len(ids) == 1 else 'ambiguous_source_candidates' if len(ids) > 1 else 'no_source_candidate'
            end = ep['close_position'] + int(ep['close_reason'] == 'complete_argument')
            segment = trace[start + 1:end]
            submitted = [(idx, x[4]) for idx, x in segment if x[1] == 'fact_submitted']
            rejected = [(idx, x[4]) for idx, x in segment if x[1] == 'fact_rejected']
            fact_union = set(j['literal_fact_union']) if j else set()
            screens = []
            for idx, fact in rejected:
                classification = 'unknown' if fact is None or not fact_union else 'inside_job_literal_union' if fact in fact_union else 'outside_job_literal_union'
                prior = any((i < idx and f == fact for i, f in submitted))
                screens.append({'index': idx, 'fact_id': fact, 'classification': classification, 'prior_same_fact_submission_in_segment': prior})
            r = {'unit_id': ep['unit_id'], 'split_excluded': ep['split_excluded'], 'job': job, 'operational_label': ep['label'], 'identity_evidence': identity, 'candidate_argument_ids': sorted(ids), 'marker_witnesses': witnesses, 'job_source_present': bool(j), 'job_declares_multiple_arguments': bool(j and len(j['argument_ids']) > 1), 'job_literal_fact_union': sorted(fact_union), 'nonliteral_fact_slots': j['nonliteral_fact_slots'] if j else None, 'rejection_fact_screens': screens, 'rejection_then_completion': ep['label'] == 0 and ep['completed'], 'completion_without_recorded_submission': ep['completed'] and (not submitted), 'target_reference_scope': 'Recorded first feedback type; source-conditioned identity candidates and fact-union screening, not an independent correctness label', 'deployed_source_binding': 'unknown'}
            records.append(r)
            for scope in ['all'] + (['evaluation'] if not ep['split_excluded'] else []):
                c = stats[scope]
                c['episodes'] += 1
                c[identity] += 1
                c['job_source_present'] += int(bool(j))
                c['job_declares_multiple_arguments'] += int(r['job_declares_multiple_arguments'])
                c['completed_segments'] += int(ep['completed'])
                c['rejection_then_completion'] += int(r['rejection_then_completion'])
                c['completion_without_recorded_submission'] += int(r['completion_without_recorded_submission'])
                for x in screens:
                    c['rejected_' + x['classification']] += 1
                    c['rejected_with_prior_same_fact_submission'] += int(x['prior_same_fact_submission_in_segment'])
    with (dest / 'semantic-records.jsonl').open('w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')
    examples = {}
    for name, predicate in [('unique_identity', lambda r: r['identity_evidence'] == 'unique_source_candidate'), ('multiple_arguments', lambda r: r['job_declares_multiple_arguments']), ('rejection_then_completion', lambda r: r['rejection_then_completion']), ('completion_without_submission', lambda r: r['completion_without_recorded_submission']), ('rejected_fact_inside_union', lambda r: any((x['classification'] == 'inside_job_literal_union' for x in r['rejection_fact_screens'])))]:
        group = [r for r in records if not r['split_excluded'] and predicate(r)]
        examples[name] = sorted(group, key=lambda r: hashlib.sha256(('20261030:' + r['unit_id']).encode()).hexdigest())[:3]
    (dest / 'semantic-examples.json').write_text(json.dumps(examples, indent=2) + '\n')
    result = {'month': month, 'status': 'source-conditioned descriptive analysis', 'counts': {k: dict(v) for k, v in stats.items()}, 'limits': ['Unique source candidate is conditional on the historical source and observed script markers, not a directly logged argument ID.', 'Job fact union merges claims/arguments; membership is not a correctness oracle.', 'Completion has no correctness assertion inside the service method; job script conditions and saved state matter.', 'Deployment commit and independent learning/first-attempt reference remain unknown.'], 'input_sha256': {'raw': sha(raw), 'episodes': sha(dest / 'episodes.jsonl'), 'source_map': sha(OUT / 'semantic-source-map.json'), 'source': sha(__file__)}, 'outputs_sha256': {p.name: sha(p) for p in [dest / 'semantic-records.jsonl', dest / 'semantic-examples.json']}}
    (dest / 'semantic-evidence.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['counts'], indent=2), flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['compile', '202605', '202606', '202608'])
    a = p.parse_args()
    if a.action == 'compile':
        compile_source()
    else:
        evaluate(a.action)
