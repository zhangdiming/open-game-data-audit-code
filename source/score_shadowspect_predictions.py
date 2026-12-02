import json
from collections import Counter
from pathlib import Path
B = Path(__file__).resolve().parents[1]
D = B / 'build/shadowspect'
NEARLY_ALL = 0.95

def present(count, denominator):
    return count >= 10 and denominator > 0 and (count / denominator >= 0.001)

def share(states, key):
    total = sum(states.values())
    return states.get(key, 0) / total if total else None

def main():
    audit = json.loads((D / 'confirmation/audit.json').read_text())
    protocol = json.loads((B / 'source/protocol-shadowspect-transfer.json').read_text())
    states = audit['core_states']
    seg = audit['task_metrics']['segments']
    levels = {}
    for prop, rule in [('schema', ('all', 'supported')), ('feature_availability', ('all', 'supported')), ('pre_outcome_timing', ('nearly', 'supported')), ('target_agreement', ('all', 'unknown')), ('missingness', ('all', 'supported')), ('online_eligibility', ('all', 'supported')), ('deployment_version', ('all', 'unknown'))]:
        out = {}
        for fam in ('completion', 'first_submission'):
            s = states[fam][prop]
            v = share(s, rule[1])
            out[fam] = {'states': s, 'share_' + rule[1]: round(v, 6), 'hit': v == 1.0 if rule[0] == 'all' else v >= NEARLY_ALL}
        levels[prop] = {'prediction': protocol['predictions']['levels'][prop], 'by_family': out, 'hit': all((x['hit'] for x in out.values()))}
    tm = {}
    for fam in ('completion', 'first_submission'):
        tm[fam] = {'states': states[fam]['task_mapping'], 'hit': states[fam]['task_mapping'].get('violated', 0) == 0}
    levels['task_mapping'] = {'prediction': protocol['predictions']['levels']['task_mapping'], 'by_family': tm, 'hit': all((x['hit'] for x in tm.values()))}
    units = Counter()
    with (D / 'confirmation/units.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            if r['split_excluded'] or r['family'] != 'first_submission':
                continue
            units['first_submission'] += 1
            units['timing_violated'] += int(r['states']['pre_outcome_timing'] == 'violated')
            ds = r['documentation_states']['target_agreement']
            units['doc_' + ds] += 1
            if ds == 'violated':
                units['doc_violated_candidate_' + str(r['unit']['candidate_label'])] += 1
    resolved = units['doc_supported'] + units['doc_violated']
    sessions = audit['order']['sessions']
    order_any = Counter()
    dup = Counter()
    with (D / 'confirmation/segments.jsonl').open() as f:
        for line in f:
            s = json.loads(line)
            if s['split_excluded']:
                continue
            key = 'quarantined' if s['session_had_duplicates'] else 'retained'
            dup[key + '_segments'] += 1
            dup[key + '_completed'] += int(s['close_reason'] == 'puzzle_complete')
    order_sessions = audit['order']
    hazards = {'H1_boundary_position': {'prediction': 'absent', 'observed': units['timing_violated'], 'denominator': units['first_submission'], 'hit': not present(units['timing_violated'], units['first_submission']), 'note': 'The frozen segment rule closes a segment at puzzle_complete, so a completion before the first check cannot enter this family; the hit is structural', 'auxiliary_complete_without_check': seg.get('complete_without_check', 0)}, 'H2_answer_field_vs_feedback': {'prediction': 'present', 'observed': units['doc_violated'], 'denominator': resolved, 'hit': present(units['doc_violated'], resolved), 'by_candidate': {k: v for k, v in units.items() if k.startswith('doc_violated_candidate')}}, 'H3_success_like_field': {'prediction': 'present', 'observed': seg.get('checks_mixed', 0), 'denominator': seg.get('checks', 0), 'hit': present(seg.get('checks_mixed', 0), seg.get('checks', 0))}, 'H4_several_outcomes_in_segment': {'prediction': 'present', 'observed': seg.get('first_check_incorrect_then_complete', 0), 'denominator': seg.get('with_check', 0), 'hit': present(seg.get('first_check_incorrect_then_complete', 0), seg.get('with_check', 0))}, 'H5_population_observation_policy': {'prediction': 'undecidable from documentation', 'hit': None, 'observed': {'exact_rows_removed': audit['summary'].get('exact_rows_removed', 0), 'sessions_with_removed_rows': audit['summary'].get('sessions_with_removed_rows', 0), **dict(dup)}}, 'H6_order_evidence': {'prediction': 'present', 'observed': order_sessions, 'denominator': sessions, 'hit': present(max(order_sessions['index_decrease'], order_sessions['timestamp_decrease'], order_sessions['action_index_decrease']), sessions), 'note': 'The export contains an index column, contrary to the documentation used for the rationale'}}
    extensions = {'completion_names_another_task': {'segments': seg.get('complete_task_mismatch', 0), 'denominator': seg.get('closed_by_puzzle_complete', 0), 'present': present(seg.get('complete_task_mismatch', 0), seg.get('closed_by_puzzle_complete', 0))}}
    scored = [v['hit'] for v in levels.values()] + [v['hit'] for v in hazards.values() if v['hit'] is not None]
    result = {'levels': levels, 'hazards': hazards, 'list_extensions': extensions, 'hits': sum((bool(x) for x in scored)), 'scored': len(scored), 'misses': [k for k, v in {**levels, **hazards}.items() if v['hit'] is False], 'thresholds': {'presence': protocol['presence_criterion'], 'nearly_all': NEARLY_ALL}}
    (D / 'confirmation/prediction-scores.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: result[k] for k in ('hits', 'scored', 'misses')}))
if __name__ == '__main__':
    main()
