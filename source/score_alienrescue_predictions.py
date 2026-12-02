import json
from pathlib import Path
B = Path(__file__).resolve().parents[1]
D = B / 'build/alienrescue'
NEARLY_ALL = 0.95

def present(count, denominator):
    return count >= 10 and denominator > 0 and (count / denominator >= 0.001)

def share(states, key):
    total = sum(states.values())
    return states.get(key, 0) / total if total else None

def main():
    a = json.loads((D / 'confirmation-audit.json').read_text())
    protocol = json.loads((B / 'source/protocol-alienrescue-transfer.json').read_text())
    pred = protocol['predictions']
    st, hm, s, aux = (a['core_states'], a['hazard_metrics'], a['summary'], a['auxiliary'])
    rules = {'schema': lambda x: share(x, 'supported') == 1.0, 'feature_availability': lambda x: x.get('violated', 0) == 0, 'pre_outcome_timing': lambda x: share(x, 'supported') >= NEARLY_ALL, 'target_agreement': lambda x: share(x, 'unknown') == 1.0, 'missingness': lambda x: share(x, 'unknown') >= NEARLY_ALL, 'task_mapping': lambda x: share(x, 'unknown') == 1.0, 'online_eligibility': lambda x: share(x, 'unknown') == 1.0, 'deployment_version': lambda x: share(x, 'unknown') == 1.0}
    levels = {k: {'prediction': pred['levels'][k]['prediction'], 'class': pred['levels'][k]['class'], 'states': st[k], 'hit': f(st[k])} for k, f in rules.items()}
    linked = s['table_rows_split_matching_log']
    other = {'J_outcome_link': {'prediction': pred['J_outcome_link']['prediction'], 'class': pred['J_outcome_link']['class'], 'observed': {'table_rows_split': s['table_rows_split'], 'matching_log_ids': linked}, 'hit': linked < 10}}
    diff = abs(s['log_players_all'] - s['table_rows_all'])
    observed = {'H1_boundary_position': (hm['h1_rows_message_tool_duration_positive'], hm['h1_rows']), 'H2_H3_answer_or_success_field': (hm['h2h3_events_keyword'], s['events']), 'H4_several_outcomes_in_unit': (hm['h4_units_separated'], hm['h4_units_with_writing']), 'H5_population_observation_policy': (diff, s['log_players_all']), 'H6_order_evidence': (hm['h6_players_timestamp_decrease'], s['players']), 'H7_release_departs_from_documentation': (hm['h7_events_undocumented'], s['events'])}
    hazards = {}
    for k, (n, d) in observed.items():
        p = pred['hazards'][k]
        found = present(n, d)
        hazards[k] = {'prediction': p['prediction'], 'class': p['class'], 'observed': n, 'denominator': d, 'present': found, 'hit': found == (p['prediction'] == 'present')}
    hazards['H2_H3_answer_or_success_field']['keywords'] = {k: v for k, v in aux.items() if k.startswith('h2h3_keyword_')}
    hazards['H5_population_observation_policy']['reported_separately'] = {'log_players': s['log_players_all'], 'table_rows': s['table_rows_all'], 'table_ids': s['table_ids_all'], 'table_ids_repeated': s['table_ids_repeated_all'], 'table_ids_without_log': s['table_ids_without_log_all'], 'log_ids_without_table': s['log_ids_without_table_all'], 'exact_rows_removed': s['exact_rows_removed'], 'raw_events': s['raw_events']}
    hazards['H7_release_departs_from_documentation']['parts'] = {k: hm[k] for k in ('h7_undocumented_action', 'h7_undocumented_tool')}
    extensions = {'final_submission_names_another_alien': {'units': st['task_mapping'].get('violated', 0), 'denominator': sum(st['task_mapping'].values()) - st['task_mapping'].get('unknown', 0), 'present': present(st['task_mapping'].get('violated', 0), sum(st['task_mapping'].values()) - st['task_mapping'].get('unknown', 0))}, 'score_without_logged_solution': {'units': st['missingness'].get('violated', 0), 'denominator': sum(st['missingness'].values()), 'present': present(st['missingness'].get('violated', 0), sum(st['missingness'].values()))}, 'duplicates_indistinguishable_from_repeats': {'rows': s['exact_rows_removed'], 'denominator': s['raw_events'], 'present': present(s['exact_rows_removed'], s['raw_events'])}, 'cross_tool_order_undecidable_within_minute': {'units': aux['units_cutoff_minute_shared_with_other_tool'], 'denominator': hm['h4_units_with_writing'], 'present': present(aux['units_cutoff_minute_shared_with_other_tool'], hm['h4_units_with_writing'])}}
    allp = {**levels, **other, **hazards}
    by_class = {}
    for v in allp.values():
        c = by_class.setdefault(v['class'], {'hits': 0, 'scored': 0})
        c['scored'] += 1
        c['hits'] += int(v['hit'])
    result = {'levels': levels, 'other': other, 'hazards': hazards, 'list_extensions': extensions, 'hits': sum((int(v['hit']) for v in allp.values())), 'scored': len(allp), 'by_class': by_class, 'misses': [k for k, v in allp.items() if not v['hit']], 'thresholds': {'presence': protocol['presence_criterion'], 'nearly_all': NEARLY_ALL}}
    (D / 'confirmation-prediction-scores.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: result[k] for k in ('hits', 'scored', 'by_class', 'misses')}))
if __name__ == '__main__':
    main()
