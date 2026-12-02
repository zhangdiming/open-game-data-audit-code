import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
base = Path(__file__).resolve().parents[1]
out = base / 'build/latex'
out.mkdir(parents=True, exist_ok=True)
inputs = {}

def source(name):
    path = base / name
    inputs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path

def read_json(name):
    return json.loads(source(name).read_text())
jodir = 'build/transfer-validation/jowilder/202402/'
predir = 'build/transfer-validation/jowilder/prediction/'
with source(jodir + 'targets.csv').open() as handle:
    targets = {(r['session_key'], int(r['question'])): r for r in csv.DictReader(handle)}
with source(predir + 'primary-predictions.csv').open() as handle:
    predictions = list(csv.DictReader(handle))
results = read_json(predir + 'results.json')
groups = {'level4': range(4), 'level12': range(4, 14), 'level22': range(14, 19)}
chapters = []
for group, questions in groups.items():
    rows = [r for r in predictions if int(r['question']) in questions]
    actual = [targets[r['session_key'], int(r['question'])] for r in rows]
    changed = [r for r in actual if int(r['checkpoint_position']) + 1 > int(r['trigger_position'])]
    assert all((int(r['checkpoint_position']) >= int(r['first_feedback_position']) for r in changed))
    contrast = next((r for r in results['contrasts'] if r['group'] == group and r['left'] == 'capped_checkpoint_lightgbm' and (r['right'] == 'checkpoint_lightgbm')))
    metrics = results['primary_brier'][group]
    delta = metrics['capped_checkpoint_lightgbm'] - metrics['checkpoint_lightgbm']
    assert abs(delta - contrast['primary_difference']) < 1e-12
    for model in ['checkpoint_lightgbm', 'capped_checkpoint_lightgbm']:
        score = sum((sum(((float(r[model]) - int(r['y'])) ** 2 for r in rows if int(r['question']) == q)) / sum((int(r['question']) == q for r in rows)) for q in questions)) / len(questions)
        assert abs(score - metrics[model]) < 1e-07
    chapters.append({'group': group, 'target_ids': len(questions), 'rows': len(rows), 'changed_windows': len(changed), 'checkpoint_brier': metrics['checkpoint_lightgbm'], 'capped_brier': metrics['capped_checkpoint_lightgbm'], 'difference': delta, 'ci_low': contrast['joint_percentile95'][0], 'ci_high': contrast['joint_percentile95'][1]})
assert [r['changed_windows'] for r in chapters] == [6408, 0, 0]
assert sum((r['rows'] for r in chapters)) == 20209
weighted_delta = sum((r['target_ids'] * r['difference'] for r in chapters)) / 19
assert abs(weighted_delta - (results['primary_brier']['all']['capped_checkpoint_lightgbm'] - results['primary_brier']['all']['checkpoint_lightgbm'])) < 1e-12
with (out / 'chapter-results.csv').open('w') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(chapters[0]))
    writer.writeheader()
    writer.writerows(chapters)
paired = [r for r in targets.values() if r['first_candidate'] in ('0', '1') and r['first_append_feedback'] in ('0', '1') and (r['y'] in ('0', '1'))]
conflicts = Counter((int(r['question']) for r in paired if r['first_candidate'] != r['first_append_feedback']))
assert len(paired) == 20516
assert all((r['first_append_feedback'] == r['y'] for r in paired))
assert conflicts == Counter({10: 179, 16: 66, 17: 1, 12: 1})
replay = read_json(jodir + 'reference-replay.json')
jo = next((r for r in replay if r['unit_id'].startswith('427f0948') and r['unit_id'].endswith(':10')))
jo_target = targets[jo['unit_id'].split(':')[0], 10]
assert [int(jo_target[k]) for k in ['checkpoint_position', 'trigger_position', 'first_feedback_position']] == [3, 174, 186]
assert jo['candidate_score'] == 1 and jo['append_feedback_score'] == 0
jo_text = source('cache/jowilder-b4d2be9-chap2-teddy-wildcard.meta').read_text()
assert 'entry_fqid:"tunic.entry_teddytaken"' in jo_text and 'fail:["tunic.capitol_1.hall.gramps.chap2_teddy_finale_0_fail"]' in jo_text
configs = [('schema',), ('schema', 'feature_availability'), ('schema', 'feature_availability', 'pre_outcome_timing'), None]
cumulative = [Counter() for _ in configs]
level_of = {q: group for group, questions in groups.items() for q in questions}
timing_by_level = Counter()
violation_sources = Counter()
with source(jodir + 'contract-records.jsonl').open() as handle:
    for line in handle:
        r = json.loads(line)
        if r['unit']['window'] != 'checkpoint':
            continue
        for count, keys in zip(cumulative, configs):
            states = [r['checks']['full'][k]['state'] for k in keys or r['checks']['full']]
            state = 'violated' if 'violated' in states else 'unknown' if 'unknown' in states else 'supported'
            count[state] += 1
        full = r['checks']['full']
        timing_by_level[level_of[int(r['unit']['target_id'])], full['pre_outcome_timing']['state']] += 1
        violated = tuple((k for k in full if full[k]['state'] == 'violated'))
        if violated:
            violation_sources[violated] += 1
assert cumulative[-1] == Counter({'violated': 6685, 'unknown': 13923})
assert timing_by_level == Counter({('level4', 'violated'): 6438, ('level4', 'supported'): 1, ('level4', 'unknown'): 178, ('level12', 'supported'): 11214, ('level12', 'unknown'): 35, ('level22', 'supported'): 2730, ('level22', 'unknown'): 12})
assert violation_sources == Counter({('pre_outcome_timing',): 6438, ('target_agreement',): 247})
scores = np.load(source(predir + 'bootstrap-scores.npz'))
models = ['question_prior', 'prefix_logistic_regression', 'prefix_lightgbm', 'checkpoint_logistic_regression', 'checkpoint_lightgbm', 'capped_checkpoint_logistic_regression', 'capped_checkpoint_lightgbm']
score_groups = list(scores['groups'])
joint, training = (scores['joint'], scores['training_only'])
lgbm_all = joint[:, :, 0, 6] - joint[:, :, 0, 4]
assert np.allclose(np.percentile(lgbm_all, [2.5, 97.5]), next((r for r in results['contrasts'] if r['role'] == 'primary'))['joint_percentile95'])
model_checks = {}
for group in ['all', 'level4', 'level12', 'level22']:
    g = score_groups.index(group)
    metrics = results['primary_brier'][group]
    for family in ['lightgbm', 'logistic_regression']:
        c, k = (models.index('checkpoint_' + family), models.index('capped_checkpoint_' + family))
        gain_c = metrics['question_prior'] - metrics['checkpoint_' + family]
        gain_k = metrics['question_prior'] - metrics['capped_checkpoint_' + family]
        ratio = (joint[:, :, g, 0] - joint[:, :, g, c]) / (joint[:, :, g, 0] - joint[:, :, g, k])
        diff = joint[:, :, g, k] - joint[:, :, g, c]
        model_checks[f'{group}/{family}'] = {'capped_minus_checkpoint': metrics['capped_checkpoint_' + family] - metrics['checkpoint_' + family], 'joint_percentile95': list(np.percentile(diff, [2.5, 97.5])), 'training_positive': int((training[:, g, k] - training[:, g, c] > 0).sum()), 'checkpoint_gain': gain_c, 'capped_gain': gain_k, 'gain_ratio': gain_c / gain_k, 'gain_ratio_percentile95': list(np.percentile(ratio, [2.5, 97.5]))}
expected = {'all/lightgbm': (0.007139, 1.49, (1.44, 1.73)), 'level4/lightgbm': (0.034743, 3.75, (3.27, 4.8)), 'level4/logistic_regression': (0.007716, 1.86, (1.66, 2.15)), 'all/logistic_regression': (0.000618, None, None), 'level22/logistic_regression': (-0.003805, None, None)}
for key, (difference, ratio, interval) in expected.items():
    check = model_checks[key]
    assert round(check['capped_minus_checkpoint'], 6) == difference
    if ratio is not None:
        assert round(check['gain_ratio'], 2) == ratio and tuple((round(x, 2) for x in check['gain_ratio_percentile95'])) == interval
assert [round(x, 6) for x in model_checks['level4/logistic_regression']['joint_percentile95']] == [0.006555, 0.009319] and model_checks['level4/logistic_regression']['training_positive'] == 100
assert [round(x, 6) for x in model_checks['all/logistic_regression']['joint_percentile95']] == [-0.000238, 0.001262]
assert [round(x, 6) for x in model_checks['level22/logistic_regression']['joint_percentile95']] == [-0.007019, -0.001577] and model_checks['level22/logistic_regression']['training_positive'] == 0
assert [round(model_checks['all/lightgbm'][k], 6) for k in ['checkpoint_gain', 'capped_gain']] == [0.021668, 0.01453]
assert [round(model_checks['level4/lightgbm'][k], 6) for k in ['checkpoint_gain', 'capped_gain']] == [0.047382, 0.012638]
assert round(model_checks['level12/logistic_regression']['capped_minus_checkpoint'], 6) == -9e-06 and [round(x, 6) for x in model_checks['level12/logistic_regression']['joint_percentile95']] == [-0.000846, 0.000614]
for key, (ratio, interval) in {'level12/lightgbm': (0.95, (0.91, 1.06)), 'level22/lightgbm': (1.19, (0.73, 2.28))}.items():
    assert round(model_checks[key]['gain_ratio'], 2) == ratio and tuple((round(x, 2) for x in model_checks[key]['gain_ratio_percentile95'])) == interval
lldir = 'build/third-game/202601/'
ll = read_json(lldir + 'examples.json')['selection_flag_differs_from_placement'][0]
assert [ll[k] for k in ['start', 'selection_money', 'selection_cost', 'selection_flag', 'first_buy_position', 'label']] == [26, 2150, 1000, 1, 59, 0]
assert ll['buys'][1] == {'position': 61, 'index': 61, 'buy': 1, 'flag': 1}
llunits = {}
with source(lldir + 'units.jsonl').open() as handle:
    for line in handle:
        r = json.loads(line)
        if r['unit']['unit_id'].rsplit(':', 1)[0] == ll['unit_id'].rsplit(':', 1)[0]:
            llunits[r['family']] = {'unit': r['unit'], 'states': r['states']}
assert llunits['affordability']['states']['target_agreement'] == 'supported'
assert llunits['placement']['states']['target_agreement'] == 'unknown'
assert llunits['placement']['unit']['cutoff'] == 27
for path, conditions in {'cache/lakeland-logging-f5cafbf.js': ['success: gg.money >= gg.shop.buy_cost(buy)', 'success: gg.b.placement_valid(gg.b.hover_t,gg.shop.selected_buy)'], 'cache/lakeland-board-f5cafbf.js': ['my_logger.buy_item();', 'if(!gg.shop.confirm_buy()) return;']}.items():
    text = source(path).read_text()
    assert all((condition in text for condition in conditions))
for key, (gain, ratio, interval) in {'all/lightgbm': (0.017052, 1.27, (1.21, 1.47)), 'level4/lightgbm': (0.012093, 3.92, (3.33, 4.89))}.items():
    group, family = key.split('/')
    g, c, k = (score_groups.index(group), models.index('checkpoint_' + family), models.index('prefix_' + family))
    metrics = results['primary_brier'][group]
    gain_p = metrics['question_prior'] - metrics['prefix_' + family]
    ratio_p = (joint[:, :, g, 0] - joint[:, :, g, c]) / (joint[:, :, g, 0] - joint[:, :, g, k])
    model_checks[key].update({'prefix_gain': gain_p, 'prefix_gain_ratio': (metrics['question_prior'] - metrics['checkpoint_' + family]) / gain_p, 'prefix_gain_ratio_percentile95': list(np.percentile(ratio_p, [2.5, 97.5]))})
    assert round(gain_p, 6) == gain and round(model_checks[key]['prefix_gain_ratio'], 2) == ratio and (tuple((round(x, 2) for x in model_checks[key]['prefix_gain_ratio_percentile95'])) == interval)
conflict_rows = [r for r in paired if r['first_candidate'] != r['first_append_feedback']]
conflict_rates = {q: round(100 * n / sum((int(r['question']) == q for r in paired)), 1) for q, n in conflicts.items()}
assert conflict_rates == {10: 16.3, 16: 12.2, 17: 0.2, 12: 0.1}
assert sum((r['published_first_candidate'] == r['first_candidate'] for r in conflict_rows)) == 247
assert sum((r['first_companion_click'] == r['first_append_feedback'] for r in conflict_rows)) == 146
assert Counter((r['coverage_state'] for r in targets.values() if r['first_candidate'] not in ('0', '1') and r['first_append_feedback'] not in ('0', '1') and (r['coverage_state'] == 'command_observed_no_answer')))['command_observed_no_answer'] == 92

def state_table(path, keep=lambda r: True):
    table, rest = ({}, Counter())
    with source(path).open() as handle:
        for line in handle:
            r = json.loads(line)
            if not keep(r):
                continue
            states = {k: v['state'] for k, v in r['checks']['full'].items()} if 'checks' in r else r['states']
            for k, v in states.items():
                table.setdefault(k, Counter())[v] += 1
            other = [v for k, v in states.items() if k != 'deployment_version']
            rest['violated' if 'violated' in other else 'unknown' if 'unknown' in other else 'supported'] += 1
    return ({k: [v['supported'], v['violated'], v['unknown'], v['not_applicable']] for k, v in table.items()}, rest)
state_tables = {'jowilder_checkpoint': state_table(jodir + 'contract-records.jsonl', lambda r: r['unit']['window'] == 'checkpoint'), 'aqualab_202608': state_table('build/dedup-validation/exact/202608/contract-records.jsonl'), 'lakeland_affordability': state_table(lldir + 'units.jsonl', lambda r: r['family'] == 'affordability'), 'lakeland_placement': state_table(lldir + 'units.jsonl', lambda r: r['family'] == 'placement')}
expected_states = {'jowilder_checkpoint': ({'schema': [20608, 0, 0, 0], 'feature_availability': [20430, 0, 178, 0], 'pre_outcome_timing': [13945, 6438, 225, 0], 'target_agreement': [20269, 247, 92, 0], 'missingness': [20608, 0, 0, 0], 'task_mapping': [20608, 0, 0, 0], 'online_eligibility': [20429, 0, 179, 0], 'deployment_version': [0, 0, 20608, 0]}, {'supported': 13694, 'violated': 6685, 'unknown': 229}), 'aqualab_202608': ({'schema': [2876, 0, 0, 0], 'feature_availability': [2876, 0, 0, 0], 'pre_outcome_timing': [2187, 0, 689, 0], 'target_agreement': [0, 0, 2876, 0], 'missingness': [2876, 0, 0, 0], 'task_mapping': [2876, 0, 0, 0], 'online_eligibility': [2876, 0, 0, 0], 'deployment_version': [0, 0, 2876, 0]}, {'unknown': 2876}), 'lakeland_affordability': ({k: [84173, 0, 0, 0] for k in ['schema', 'feature_availability', 'pre_outcome_timing', 'target_agreement', 'missingness', 'task_mapping', 'online_eligibility']} | {'deployment_version': [0, 0, 84173, 0]}, {'supported': 84173}), 'lakeland_placement': ({'schema': [84173, 0, 0, 0], 'feature_availability': [84173, 0, 0, 0], 'pre_outcome_timing': [79914, 0, 4259, 0], 'target_agreement': [0, 0, 84173, 0], 'missingness': [84173, 0, 0, 0], 'task_mapping': [79914, 0, 4259, 0], 'online_eligibility': [84173, 0, 0, 0], 'deployment_version': [0, 0, 84173, 0]}, {'unknown': 84173})}
for name, (table, rest) in expected_states.items():
    assert state_tables[name][0] == table and state_tables[name][1] == Counter(rest), name
aqualab_composition = {}
for month, (point, interval) in {'202605': (2.64, (-3.51, 7.83)), '202606': (4.09, (1.89, 6.23))}.items():
    comparison = read_json(f'build/dedup-validation/production-branch/{month}.json')
    rejection = comparison['restored_minus_old']['rejection_fraction_all']
    assert round(100 * rejection['point'], 2) == point and tuple((round(100 * x, 2) for x in rejection['percentile95'])) == interval
    aqualab_composition[month] = {'restored_sessions': comparison['cohorts']['restored']['sessions'], 'restored_segments': comparison['cohorts']['restored']['episodes'], 'rejection_difference': rejection}
assert [aqualab_composition[m]['restored_segments'] for m in ['202605', '202606']] == [228, 2427] and aqualab_composition['202605']['restored_sessions'] == 11
assert read_json('build/dedup-validation/comparison-202608.json')['cohorts']['restored']['episodes'] == 0
branch_protocol = source('source/protocol-aqualab-branch-exclusion.json')
branch = {m: read_json(f'build/dedup-validation/production-branch/{m}.json') for m in ['202605', '202606', '202608']}
assert all((b['protocol_sha256'] == hashlib.sha256(branch_protocol.read_bytes()).hexdigest() for b in branch.values()))
for m in ['202606', '202608']:
    frozen = read_json(f'build/dedup-validation/comparison-{m}.json')
    assert branch[m]['cohorts'] == frozen['cohorts'] and branch[m]['restored_minus_old'] == frozen['restored_minus_old'] and (branch[m]['nonproduction_sessions']['evaluated'] == 0)
may = branch['202605']
assert {k: may['nonproduction_sessions'][k] for k in ['evaluated', 'evaluated_units', 'evaluated_old_units', 'evaluated_restored_units']} == {'evaluated': 3, 'evaluated_units': 9, 'evaluated_old_units': 9, 'evaluated_restored_units': 0}
assert [may['cohorts']['combined'][k] for k in ['episodes', 'sessions']] == [13436, 2837] and [may['cohorts']['restored'][k] for k in ['episodes', 'sessions']] == [228, 11]
assert [may['semantic_evaluation_counts']['rejection_then_completion'], may['cohorts']['combined']['rejection']] == [844, 1478]
empty_only = may['empty_branch_only']['restored_minus_old']['rejection_fraction_all']
assert [round(100 * x, 2) for x in [empty_only['point'], *empty_only['percentile95']]] == [2.64, -3.43, 7.91]
split = read_json('build/dedup-validation/production-branch/split-dependence.json')
assert all((split[m]['units_admitted_under_alternative_rule'] == 0 and split[m]['dependent_sessions'] == split[m]['dependent_sessions_nonproduction'] for m in ['202606', '202608']))
figure_feedback = read_json('build/publication/figure-data.json')['aqualab']['feedback']
assert [figure_feedback[m]['episodes'] for m in ['202605', '202606', '202608']] == [13436, 8881, 2876] and figure_feedback['202605']['later_completion'] == 844
timing_causes = Counter()
with source('build/transfer-validation/jowilder/202402/contract-records.jsonl').open() as f:
    for line in f:
        if '"window": "checkpoint"' not in line:
            continue
        r = json.loads(line)
        u, full = (r['unit'], r['checks']['full'])
        if u['window'] == 'checkpoint' and (full['pre_outcome_timing']['state'] == 'unknown' or full['online_eligibility']['state'] == 'unknown'):
            timing_causes[full['pre_outcome_timing']['state'], 'no_checkpoint' if u['cutoff'] is None else 'no_outcome' if u['outcome_position'] is None else 'located', full['online_eligibility']['state']] += 1
assert timing_causes == Counter({('unknown', 'no_checkpoint', 'unknown'): 178, ('unknown', 'no_outcome', 'supported'): 47, ('supported', 'located', 'unknown'): 1}), timing_causes
revision4 = {'jowilder_unknown_timing_causes': {'|'.join(k): n for k, n in timing_causes.items()}, 'protocol_sha256': may['protocol_sha256'], 'may_cohort': {k: may['cohorts']['combined'][k] for k in ['episodes', 'sessions']}, 'may_excluded': may['nonproduction_sessions'], 'may_rejection_difference': may['restored_minus_old']['rejection_fraction_all'], 'empty_branch_only_difference': empty_only, 'split_history_check': {m: split[m] for m in ['202606', '202608']}, 'june_august_unchanged': True}
for key, (ratio, interval) in {'all/logistic_regression': (0.91, (0.81, 0.99)), 'level4/logistic_regression': (1.56, (1.42, 1.79)), 'level12/lightgbm': (0.76, (0.67, 0.87)), 'level22/lightgbm': (1.12, (-0.66, 4.12))}.items():
    group, family = key.split('/')
    g, c, k = (score_groups.index(group), models.index('checkpoint_' + family), models.index('prefix_' + family))
    metrics = results['primary_brier'][group]
    ratio_p = (joint[:, :, g, 0] - joint[:, :, g, c]) / (joint[:, :, g, 0] - joint[:, :, g, k])
    point = (metrics['question_prior'] - metrics['checkpoint_' + family]) / (metrics['question_prior'] - metrics['prefix_' + family])
    model_checks[key].update({'prefix_gain_ratio': point, 'prefix_gain_ratio_percentile95': list(np.percentile(ratio_p, [2.5, 97.5]))})
    assert round(point, 2) == ratio and tuple((round(x, 2) for x in np.percentile(ratio_p, [2.5, 97.5]))) == interval, key
assert [round(model_checks['all/logistic_regression'][k], 6) for k in ['capped_minus_checkpoint']] == [0.000618]
june = read_json('build/dedup-validation/comparison-202606.json')['cohorts']
june_rates = {k: [round(100 * june[c]['rates'][k + '_fraction_all'], 2) for c in ['old', 'combined']] for k in ['rejection', 'completion']}
assert june_rates == {'rejection': [11.16, 12.27], 'completion': [62.72, 62.57]} and june['combined']['episodes'] == 8881
assert round(100 * (june['combined']['rates']['rejection_fraction_all'] - june['old']['rates']['rejection_fraction_all']), 2) == 1.12
remainder = [r for r in conflict_rows if r['first_companion_click'] != r['first_append_feedback']]
assert len(remainder) == 101 and all((r['first_companion_click'] == r['first_candidate'] for r in remainder))
placement_mismatch = {m: read_json(f'build/third-game/{m}/audit.json')['task_metrics']['placement']['first_buy_type_mismatch'] for m in ['202508', '202601']}
assert placement_mismatch == {'202508': 0, '202601': 0}
assert 20608 - results['cohort']['202402']['eligible_rows_before_exclusion'] == 225 and round(100 * 225 / 20608, 1) == 1.1
kaggle = read_json('build/kaggle-window-audit/results.json')
protocol = source('source/protocol-kaggle-window-audit.json')
assert kaggle['protocol_sha256'] == hashlib.sha256(protocol.read_bytes()).hexdigest() and kaggle['distributed_equals_controlled_features']
assert kaggle['sessions'] == 23562 and kaggle['events'] == 26296946
k04 = kaggle['structure']['0-4']
assert k04['with_checkpoint'] == 23561 and k04['checkpoint_fqids'] == {'chap1_finale_c': 23561} and (k04['checkpoint_is_last_row'] == 22681)
assert [round(k04['checkpoint_gap_ms'][q] / 1000, 1) for q in ['median', 'q25', 'q75']] == [43.8, 32.5, 59.5]
assert all((round(kaggle['structure'][g]['checkpoint_gap_ms']['median'] / 1000, 1) == 2.0 for g in ['5-12', '13-22']))
assert [round(v, 2) for v in k04['gap_auroc_short_gap_correct'].values()] == [0.63, 0.64, 0.65]
assert [round(k04['gap_median_by_n_correct'][n] / 1000, 1) for n in ['0', '3']] == [69.7, 41.2]

def kcell(group, cell):
    r = kaggle['models'][group][cell]
    c = r['contrast_pre_minus_distributed']
    return ([round(x, 4) for x in [c['estimate'], *c['ci95']]], [round(x, 2) for x in [r['gain_ratio_distributed_over_pre']['estimate'], *r['gain_ratio_distributed_over_pre']['ci95']]])
assert kcell('0-4', 'jeon11/random_forest')[0] == [0.0002, -0.0001, 0.0005]
assert kcell('0-4', 'jeon11_duration/random_forest') == ([0.0009, 0.0005, 0.0012], [1.53, 1.29, 1.89])
assert kcell('0-4', 'jeon11_duration/lightgbm') == ([0.0008, 0.0006, 0.001], [1.18, 1.14, 1.24])
controls = [kaggle['models'][g][c]['contrast_pre_minus_distributed']['estimate'] for g in ['5-12', '13-22'] for c in kaggle['models'][g] if c != 'prior_brier']
assert max((abs(x) for x in controls)) < 0.0003
event_types = [l.split() for l in source('build/kaggle-window-audit/event-types.txt').read_text().splitlines() if not l.startswith('#')]
assert len(event_types) == 11 and sum((int(n) for n, _ in event_types)) == 26296946 and (not any(('quiz' in t for _, t in event_types)))
versions = read_json('build/version-fields/version-evidence.json')
rel = versions['releases']
assert {k: v['event_tuples'] for k, v in rel.items() if not k.startswith('aqualab')} == {'jowilder-202401': {'1|main|10': 3160149}, 'jowilder-202402': {'1|main|10': 2937192}, 'lakeland-202508': {'1|main|20': 4589924}, 'lakeland-202601': {'1|main|20': 3294893}}
nonproduction = {k: sum((n for t, n in v['session_tuple_sets'].items() if 'develop' in t or 'data-scripting' in t)) for k, v in rel.items() if k.startswith('aqualab')}
assert nonproduction == {'aqualab-202605': 9, 'aqualab-202606': 11, 'aqualab-202608': 13}
assert all((t.split('|')[2] == '6' for k, v in rel.items() if k.startswith('aqualab') for t in v['event_tuples']))
assert {t.split('|')[0] for k, v in rel.items() if k.startswith('aqualab') for t in v['event_tuples']} == {'120', '62'} and set(rel['aqualab-202606']['session_tuple_sets']) >= {'62|data-scripting|6'} and (rel['aqualab-202606']['session_tuple_sets']['62|data-scripting|6'] == 11)
cohort_nonprod = {k: {t: n for t, n in v['evaluation_cohort']['units_by_tuple_set'].items() if 'develop' in t or 'data-scripting' in t} for k, v in rel.items() if k.startswith('aqualab')}
assert cohort_nonprod == {'aqualab-202605': {'120|develop|6': 9}, 'aqualab-202606': {}, 'aqualab-202608': {}} and rel['aqualab-202605']['evaluation_cohort']['sessions_by_tuple_set']['120|develop|6'] == 3
assert [rel[f'aqualab-{m}']['evaluation_cohort']['units'] for m in ['202605', '202606', '202608']] == [13445, 8881, 2876]
hist = versions['source_history']
assert hist['jowilder']['log_version_10_commit'].startswith('28ce51d4') and ' 2020-08-03 ' in hist['jowilder']['log_version_10_commit']
assert hist['jowilder']['stable_from'].split()[1] == '2020-10-08' and hist['jowilder']['decisive_diff_3fdac853_to_b4d2be9c'] == []
assert hist['jowilder']['last_master_before_2024_02_01'].startswith('a4e97f0e') and hist['jowilder']['decisive_diff_b4d2be9c_to_a4e97f0e'] == ['src/utils/simplelog.js']
assert [c.split()[0] for c in hist['jowilder']['decisive_commits_b4d2be9c_to_a4e97f0e']] == ['58ff7f5c']
assert hist['lakeland']['log_version_20_commit'].split()[1] == '2020-10-06' and hist['lakeland']['slog_before'] == ['self.mySlog = new slog("LAKELAND",19);']
assert all((all(v.values()) for v in hist['lakeland']['witnesses_present'].values())) and hist['lakeland']['logging_diff_f5cafbf_to_head'] == []
assert hist['lakeland']['witness_count_changes']['success: gg.money >= gg.shop.buy_cost(buy)'] == ['821f607 2019-07-16']
revision3 = {'june_cohort_rates_percent': june_rates, 'conflict_remainder_companion_equals_candidate': len(remainder), 'placement_type_mismatch': placement_mismatch, 'kaggle_windows': {'structure_0_4': k04, 'primary': kcell('0-4', 'jeon11/random_forest'), 'duration_rf': kcell('0-4', 'jeon11_duration/random_forest'), 'duration_lgbm': kcell('0-4', 'jeon11_duration/lightgbm'), 'max_abs_control': max((abs(x) for x in controls))}, 'aqualab_nonproduction_sessions': nonproduction, 'aqualab_cohort_nonproduction_units': cohort_nonprod}
assert [round(x, 4) for x in [kaggle['models']['0-4']['prior_brier'], *(kaggle['models']['0-4'][c]['distributed']['brier'] for c in ['jeon11/random_forest', 'jeon11_duration/random_forest', 'jeon11_duration/lightgbm'])]] == [0.0936, 0.0918, 0.0911, 0.0884]
session_units = {}
with source(jodir + 'contract-records.jsonl').open() as f:
    for line in f:
        if '"window": "checkpoint"' in line:
            u = json.loads(line)['unit']
            session_units.setdefault(u['session_key'], []).append(u['cutoff'] is None)
no_checkpoint = [s for s, v in session_units.items() if all(v)]
assert len(session_units) == 2571 and len(no_checkpoint) == 100 and (sum((len(session_units[s]) for s in no_checkpoint)) == sum(map(sum, session_units.values())) == 178)
assert results['cohort']['202402']['sessions'] == 2571 - 100 - results['cohort']['202402']['sessions_removed'] == 2455
logging_text = source('cache/lakeland-logging-f5cafbf.js').read_text()
board_text = source('cache/lakeland-board-f5cafbf.js').read_text()
rule = board_text[board_text.index('self.placement_valid = function'):board_text.index('self.hover = function')]
assert all((k in rule for k in ['tile.owned', 'tile.shoreline', 'self.bounds_tx'])) and (not any((k in logging_text for k in ['owned', 'shoreline', 'bounds'])))
cross = read_json(predir + 'window-cross-scoring.json')
cross_protocol = source('source/protocol-level4-cross-scoring.json')
assert cross['input_sha256']['source/protocol-level4-cross-scoring.json'] == hashlib.sha256(cross_protocol.read_bytes()).hexdigest() and cross['test_resamples'] == 2000

def cross_part(family, group, name):
    c = cross['results'][family][group]['components'][name]
    return [round(x, 4) for x in [c['estimate'], *c['test_resample_percentile95']]]
assert cross_part('lightgbm', 'level4', 'test_window_ck_model') == [0.0752, 0.0692, 0.081]
assert cross_part('lightgbm', 'level4', 'test_window_cap_model') == [0.0005, -0.0018, 0.0027]
assert cross_part('lightgbm', 'level4', 'refitting_ck_windows') == [0.0342, 0.0312, 0.0371]
assert cross_part('logistic_regression', 'level4', 'refitting_ck_windows') == [0.0322, 0.0281, 0.0361]
assert cross_part('logistic_regression', 'level4', 'test_window_cap_model') == [-0.0245, -0.0282, -0.0206]
for family in ['lightgbm', 'logistic_regression']:
    for group in ['all', 'level4', 'level12', 'level22']:
        c = cross['results'][family][group]['components']
        assert abs(c['total']['estimate'] - (c['test_window_cap_model']['estimate'] + c['refitting_ck_windows']['estimate'])) < 1e-12
        assert abs(c['total']['estimate'] - (results['primary_brier'][group][f'capped_checkpoint_{family}'] - results['primary_brier'][group][f'checkpoint_{family}'])) < 1e-09
        if group in ['level12', 'level22']:
            assert c['test_window_ck_model']['estimate'] == c['test_window_cap_model']['estimate'] == 0
unchanged_refit = [abs(cross['results']['lightgbm'][g]['components']['refitting_ck_windows']['estimate']) for g in ['level12', 'level22']]
assert cross['results']['lightgbm']['level4']['components']['refitting_ck_windows']['estimate'] > 25 * max(unchanged_refit)
cross4 = {f: {k: cross_part(f, 'level4', k) for k in cross['results'][f]['level4']['components']} for f in cross['results']}
cells = ['ck_model/ck_windows', 'ck_model/cap_windows', 'cap_model/ck_windows', 'cap_model/cap_windows']
assert [round(cross['results']['logistic_regression']['level4']['brier'][c], 6) for c in cells] == [0.120198, 0.545709, 0.152371, 0.127914]
assert [round(cross['results']['lightgbm']['level4']['brier'][c], 6) for c in cells] == [0.089541, 0.164738, 0.123754, 0.124284]
assert round(results['primary_brier']['level4']['question_prior'], 6) == 0.136922
for family in ['lightgbm', 'logistic_regression']:
    b = cross['results'][family]['level4']['brier']
    assert abs(b['ck_model/ck_windows'] - results['primary_brier']['level4'][f'checkpoint_{family}']) < 1e-09
    assert abs(b['cap_model/cap_windows'] - results['primary_brier']['level4'][f'capped_checkpoint_{family}']) < 1e-09
    assert b['ck_model/cap_windows'] > results['primary_brier']['level4']['question_prior']
record = {'status': 'passed', 'scope': 'Derived manuscript tables and illustrative witnesses from unchanged saved results; no model refitting', 'chapters': chapters, 'weighted_overall_difference': weighted_delta, 'cohort': results['cohort'], 'candidate_reference_pairs': len(paired), 'conflicts_by_question': dict(sorted(conflicts.items())), 'exact_vs_append_feedback_label_disagreements': 0, 'cumulative_checkpoint_states': [dict(x) for x in cumulative], 'checkpoint_timing_by_level': {f'{g}/{s}': n for (g, s), n in sorted(timing_by_level.items())}, 'violation_stratum_sources': {'+'.join(k): n for k, n in violation_sources.items()}, 'window_contrasts_and_prior_gains': model_checks, 'conflict_rates_percent': conflict_rates, 'property_state_tables': {k: {'states_svun': v[0], 'excluding_deployment': dict(v[1])} for k, v in state_tables.items()}, 'aqualab_composition': aqualab_composition, 'revision3': revision3, 'revision4': revision4, 'jowilder_witness': {'replay': jo, 'target': jo_target}, 'lakeland_witness': {'episode': ll, 'units': llunits}, 'input_sha256': inputs}
record['level4_cross_scoring'] = cross4
(out / 'revision-evidence-check.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({'status': record['status'], 'chapter_rows': chapters, 'conflicts': dict(conflicts), 'cumulative': record['cumulative_checkpoint_states']}, indent=2))
