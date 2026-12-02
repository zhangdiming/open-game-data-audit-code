import ast
import csv
import hashlib
import io
import json
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def literal(name, path):
    for n in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and (n.target.id == name):
            return ast.literal_eval(n.value)
    raise ValueError(name)

def rows(archive):
    with zipfile.ZipFile(archive) as z:
        name = next((n for n in z.namelist() if n.endswith('.tsv')))
        with io.TextIOWrapper(z.open(name), encoding='utf-8-sig', newline='') as f:
            yield from csv.DictReader(f, delimiter='\t')

def main():
    started = time.monotonic()
    cache = ROOT / 'cache'
    out = ROOT / 'build/prior-audit'
    enum = cache / 'ogd-Enumerators-0be246f.py'
    mapping = literal('_answer_fqid_to_q_num', enum)
    feature_path = cache / 'jowilder-202410-session-features.zip'
    official = {r['SessionID']: [ast.literal_eval(r[f'Q{q}_QuestionAnswers']) for q in range(19)] for r in rows(feature_path)}
    state = {}
    events = Counter()
    versions = Counter()
    unknown = Counter()
    index_decreases = 0
    checkpoints = {}
    first_level = {}
    answer_positions = {}
    raws = cache / 'jowilder-202410-events.zip'
    with zipfile.ZipFile(raws) as z:
        assert z.testzip() is None
    for pos, r in enumerate(rows(raws)):
        sid = r['session_id']
        event = r['event_name']
        events[event] += 1
        versions[r['log_version']] += 1
        s = state.setdefault(sid, {'q': [None] * 19, 'chosen': [None] * 19, 'answers': [[] for _ in range(19)], 'n': 0, 'last_index': -1})
        s['n'] += 1
        idx = int(r['index'])
        index_decreases += idx < s['last_index']
        s['last_index'] = idx
        gs = json.loads(r['game_state'])
        level = gs.get('level')
        if level in (4, 12, 22):
            first_level.setdefault((sid, level), s['n'] - 1)
        if event not in ('CUSTOM.11', 'CUSTOM.20', 'CUSTOM.0'):
            continue
        ed = json.loads(r['event_data'])
        if event == 'CUSTOM.0':
            assert ed['type'] == 'checkpoint'
            checkpoints.setdefault((sid, ed.get('fqid')), s['n'] - 1)
            continue
        if int(r['log_version']) < 6:
            continue
        cmd = ed.get('cur_cmd_type')
        mapped = None
        if cmd == 2:
            lookup = f"{ed.get('cur_cmd_fqid')}{level}"
            if lookup not in mapping:
                unknown[lookup] += 1
                continue
            mapped = mapping[lookup]
            if event == 'CUSTOM.11':
                answer_positions.setdefault((sid, mapped), s['n'] - 1)
        for q in range(19):
            if event == 'CUSTOM.20':
                valid = s['q'][q] == q and q in (10, 16)
            else:
                if cmd == 2:
                    s['q'][q] = mapped
                valid = s['q'][q] == q
            if not valid:
                continue
            if event == 'CUSTOM.20' and s['chosen'][q] and ed.get('cur_cmd_fqid'):
                s['chosen'][q] = ed.get('interacted_fqid')
                continue
            if cmd == 2:
                s['q'][q] = mapped
                s['chosen'][q] = ed.get('interacted_fqid')
            elif cmd == 1 and s['chosen'][q]:
                s['answers'][q].append(s['chosen'][q])
                s['chosen'][q] = None
    shared = set(state) & set(official)
    comparisons = {}
    mismatch_examples = []
    for q in range(19):
        same = sum((state[s]['answers'][q] == official[s][q] for s in shared))
        comparisons[str(q)] = {'matched_sessions': same, 'mismatched_sessions': len(shared) - same, 'raw_nonempty': sum((bool(state[s]['answers'][q]) for s in shared)), 'official_nonempty': sum((bool(official[s][q]) for s in shared))}
        for sid in sorted(shared):
            if state[sid]['answers'][q] != official[sid][q] and len(mismatch_examples) < 8:
                mismatch_examples.append({'session_sha256': hashlib.sha256(sid.encode()).hexdigest(), 'question': q, 'replayed_answer_count': len(state[sid]['answers'][q]), 'official_answer_count': len(official[sid][q])})
    joint = Counter()
    availability = Counter()
    branches = Counter()
    route_coverage = 0
    for sid, a in official.items():
        joint[f'q2={int(bool(a[2]))},q3={int(bool(a[3]))}'] += 1
        availability[sum((bool(a[q]) for q in range(1, 19)))] += 1
        if a[1]:
            branches[a[1][-1], bool(a[2]), bool(a[3])] += 1
        route_coverage += all((a[q] for q in [0, 1, *range(4, 19)])) and bool(a[2]) != bool(a[3])
    timing = {}
    for q in range(19):
        level = 4 if q < 4 else 12 if q < 14 else 22
        ck = 'chap1_finale_c' if q < 4 else 'chap2_finale_c' if q < 14 else 'chap4_finale_c'
        covered = before_level = before_ck = at_or_after_ck = missing_ck = 0
        for sid in shared:
            if (sid, q) not in answer_positions:
                continue
            covered += 1
            p = answer_positions[sid, q]
            if (sid, level) in first_level and p < first_level[sid, level]:
                before_level += 1
            if (sid, ck) in checkpoints:
                if p < checkpoints[sid, ck]:
                    before_ck += 1
                else:
                    at_or_after_ck += 1
            else:
                missing_ck += 1
        timing[str(q)] = {'sessions_with_type2_click': covered, 'click_before_level_entry': before_level, 'click_before_checkpoint': before_ck, 'click_at_or_after_checkpoint': at_or_after_ck, 'no_matching_checkpoint': missing_ck}
    inputs = [raws, feature_path, enum, cache / 'ogd-QuestionAnswers-0be246f.py', cache / 'ogd-PerCountFeature-0be246f.py', cache / 'jowilder-b4d2be9-chap1-wildcard.meta']
    report = {'date': '2026-10-22', 'extractor_commit': '0be246f8859b3d29c861bd70381bbe1997c776ab', 'code_sha256': sha(__file__), 'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in inputs}, 'raw_event_count': sum(events.values()), 'event_type_counts': dict(events), 'log_versions': dict(versions), 'raw_sessions': len(state), 'feature_sessions': len(official), 'shared_sessions': len(shared), 'raw_only_sessions': len(set(state) - set(official)), 'feature_only_sessions': len(set(official) - set(state)), 'index_decrease_transitions': index_decreases, 'unmapped_type2_clicks': dict(unknown), 'raw_to_feature_comparison': comparisons, 'mismatch_examples': mismatch_examples, 'q2_q3_joint_availability': dict(joint), 'nonempty_q1_to_q18_count_distribution': dict(sorted(availability.items())), 'sessions_with_q0_q1_q4to18_and_exactly_one_of_q2_q3': route_coverage, 'q1_final_answer_and_branch_coverage': [{'q1_last_answer': k[0], 'q2_present': k[1], 'q3_present': k[2], 'sessions': v} for k, v in branches.items()], 'first_recorded_type2_click_vs_boundaries': timing, 'limits': ['Question numbers here are OGD extractor IDs; equivalence to released binary-label IDs is unverified.', 'Type2 click location is a recorded event proxy, not proof of true first answer or first nonempty submitted choice.', 'Historical game source has a mutually exclusive q2/q3 branch; deployed per-session source revision is unverified.', 'Replay is a separately implemented state logic, not execution of the entire OGD extraction framework.', 'No answer strings are converted to binary correctness labels.'], 'seconds': time.monotonic() - started}
    (out / 'official-answer-audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ['raw_event_count', 'raw_sessions', 'shared_sessions', 'index_decrease_transitions', 'unmapped_type2_clicks', 'raw_to_feature_comparison', 'q2_q3_joint_availability', 'q1_final_answer_and_branch_coverage', 'first_recorded_type2_click_vs_boundaries', 'seconds']}, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
