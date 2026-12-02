import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
B = Path(__file__).resolve().parents[1]
OUT = B / 'build/discovery-comparison'
PROTOCOL = B / 'source/protocol-discovery-comparison.json'
JO = B / 'build/transfer-validation/jowilder'
csv.field_size_limit(sys.maxsize)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')

def folded_auc(y, x):
    if len(np.unique(y)) < 2 or np.nanstd(x) == 0:
        return None
    a = roc_auc_score(y, x)
    return max(a, 1 - a)

def screen(df, features, target_col, group_col):
    out = []
    for g, part in df.groupby(group_col):
        y = part[target_col].to_numpy()
        for f in features:
            a = folded_auc(y, part[f].to_numpy(dtype=float))
            if a is not None:
                out.append({'target': str(g), 'feature': f, 'auc': round(a, 6), 'n': len(part)})
    return out

def flags(rows, thresholds):
    return {str(t): [r for r in rows if r['auc'] >= t] for t in thresholds}

def pandera_check(dev, test):
    import pandera.pandas as pa
    schema = pa.infer_schema(dev)
    try:
        schema.validate(test, lazy=True)
        return {'errors': 0, 'checks': []}
    except pa.errors.SchemaErrors as e:
        fc = e.failure_cases
        summary = fc.groupby(['column', 'check'], dropna=False).size().reset_index(name='failures')
        return {'errors': int(len(fc)), 'checks': summary.astype(str).to_dict('records')}

def deepchecks_run(train, test, label, cat):
    from deepchecks.tabular import Dataset
    from deepchecks.tabular.suites import data_integrity, train_test_validation
    tr = Dataset(train, label=label, cat_features=cat)
    te = Dataset(test, label=label, cat_features=cat)
    results = {}
    for name, result in [('train_test_validation', train_test_validation().run(train_dataset=tr, test_dataset=te)), ('data_integrity', data_integrity().run(te))]:
        failed = []
        for check in result.results:
            conds = getattr(check, 'conditions_results', None) or []
            for c in conds:
                if not c.is_pass():
                    failed.append({'check': check.get_header(), 'condition': c.name, 'details': str(c.details)[:600]})
        results[name] = {'checks_run': len(result.results), 'failed_conditions': failed}
    return results

def jowilder_tables():
    dev = pd.read_csv(JO / '202401/checkpoint-features.csv')
    test = pd.read_csv(JO / '202402/checkpoint-features.csv')
    ref = {}
    with (JO / '202402/contract-records.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            u = r['unit']
            if u['window'] != 'checkpoint':
                continue
            full = r['checks']['full']
            ref[u['unit_id']] = (full['pre_outcome_timing']['state'], full['target_agreement']['state'])
    return (dev, test, ref)

def custom_mapping(month):
    pairs = defaultdict(Counter)
    with zipfile.ZipFile(B / f'cache/jowilder-{month}-events.zip') as z:
        m = [i for i in z.infolist() if i.filename.endswith('.tsv')][0]
        for row in csv.DictReader(io.TextIOWrapper(z.open(m), encoding='utf-8-sig'), delimiter='\t'):
            if not row['event_name'].startswith('CUSTOM.'):
                continue
            try:
                d = json.loads(row['event_data'])
            except ValueError:
                continue
            pairs[row['event_name']][d.get('subtype'), d.get('type'), 'correct' in d or 'answer' in d] += 1
    return {k: {f'{a}|{b}|{c}': n for (a, b, c), n in v.items()} for k, v in pairs.items()}

def documented_match(mapping, documented):
    matched = {}
    for code, pairs in mapping.items():
        for key in pairs:
            subtype, typ, _ = key.split('|')
            names = {f'{subtype}_{typ}', typ}
            hit = [d for d in documented if d in names or any((n.startswith(d) for n in names))]
            if hit:
                matched.setdefault(code, sorted(set(hit)))
    return matched

def unit_metrics(flagged, positives, negatives):
    tp = len(flagged & positives)
    fp = len(flagged & negatives)
    return {'flagged': len(flagged & (positives | negatives)), 'true_positive': tp, 'false_positive': fp, 'recall': round(tp / len(positives), 6) if positives else None, 'precision': round(tp / (tp + fp), 6) if tp + fp else None}

def main():
    started = time.monotonic()
    protocol = json.loads(PROTOCOL.read_text())
    freeze = json.loads((OUT / 'protocol-freeze.json').read_text())
    assert sha(PROTOCOL) == freeze['protocol_sha256']
    thresholds = [protocol['workflows']['W3a']['thresholds']['primary']] + protocol['workflows']['W3a']['thresholds']['sensitivity']
    results = {'protocol_sha256': freeze['protocol_sha256'], 'workflows': {}}
    dev, test, ref = jowilder_tables()
    features = [c for c in test.columns if c.startswith('log_') or c == 'last_numeric_level']
    test['unit_id'] = test['session_key'] + ':' + test['question'].astype(str)
    timing = {k: v[0] for k, v in ref.items()}
    r1_pos = {k for k, v in timing.items() if v == 'violated'}
    r1_neg = {k for k, v in timing.items() if v == 'supported'}
    r2_pos = {k for k, v in ref.items() if v[1] == 'violated'}
    r2_neg = {k for k, v in ref.items() if v[1] == 'supported'}
    level4 = sorted(test.loc[test['unit_id'].isin(r1_pos), 'question'].astype(str).unique().tolist())
    jw = {'reference': {'R1_violated': len(r1_pos), 'R1_supported': len(r1_neg), 'R2_violated': len(r2_pos), 'model_table_rows': {'development': len(dev), 'reference': len(test)}, 'R1_targets': level4}}
    model_cols = ['question', 'y'] + features
    jw['W1'] = pandera_check(dev[model_cols], test[model_cols])
    scr_dev = screen(dev, features, 'y', 'question')
    scr_test = screen(test, features, 'y', 'question')
    jw['W3a'] = {'pairs_screened': len(scr_test), 'max_auc_reference': max((r['auc'] for r in scr_test)), 'flags_reference': flags(scr_test, thresholds), 'flags_development': flags(scr_dev, thresholds), 'max_auc_by_target_reference': {g: max((r['auc'] for r in scr_test if r['target'] == g)) for g in sorted({r['target'] for r in scr_test}, key=int)}}
    jw['W3b'] = deepchecks_run(dev[model_cols], test[model_cols], 'y', ['question'])
    documented = sorted({m['event'] for m in json.loads((OUT / 'w5-keyword-matches.json').read_text())['jowilder-202402-readme.md'] if m['event']})
    mapping = custom_mapping('202401')
    matched = documented_match(mapping, documented)
    cols = [f"log_count_custom_{code.split('.')[1]}" for code in matched]
    flagged = set(test.loc[(test[cols] > 0).any(axis=1), 'unit_id'])
    by_target = test.assign(f=test['unit_id'].isin(flagged)).groupby('question')['f'].mean().round(6).to_dict()
    jw['W5'] = {'documented_outcome_events': documented, 'raw_code_mapping_development': mapping, 'matched_codes': matched, 'timing_rule_R1': unit_metrics(flagged, r1_pos, r1_neg), 'timing_rule_flag_share_by_target': {str(k): v for k, v in by_target.items()}, 'agreement_rule_R2': 'not applicable: documented correct/answer fields exist only in log versions 1-4; see field_presence_reference'}
    jw['W5']['field_presence_reference'] = custom_mapping('202402')
    results['workflows']['jowilder'] = jw
    npz = np.load(B / 'build/controlled-audit/features.npz', allow_pickle=False)
    names = [str(x) for x in npz['feature_names']]
    kag = []
    groups = {'0-4': (0, range(0, 3)), '5-12': (1, range(3, 13)), '13-22': (2, range(13, 18))}
    for g, (gi, qs) in groups.items():
        for q in qs:
            for k, f in enumerate(names):
                a = folded_auc(npz['y'][:, q], npz['stage_features'][:, gi, k])
                if a is not None:
                    kag.append({'target': f'q{q + 1}', 'group': g, 'feature': f, 'auc': round(a, 6)})
    results['workflows']['kaggle'] = {'W3a': {'pairs_screened': len(kag), 'max_auc': max((r['auc'] for r in kag)), 'flags': flags(kag, thresholds), 'max_auc_group_0_4': max((r['auc'] for r in kag if r['group'] == '0-4'))}, 'W5': 'no documented outcome event type occurs in the distributed event_name values'}
    lk = {}
    tables = {}
    for month in ('202508', '202601'):
        rows = []
        with (B / f'build/third-game/{month}/units.jsonl').open() as f:
            for line in f:
                r = json.loads(line)
                if r['split_excluded'] or r['unit']['label'] is None:
                    continue
                rows.append([r['family'], int(r['unit']['label'])] + list(r['features']))
        tables[month] = pd.DataFrame(rows, columns=['family', 'y'] + [f'x{i}' for i in range(len(rows[0]) - 2)])
    lfeat = [c for c in tables['202601'].columns if c.startswith('x')]
    lk['W1'] = pandera_check(tables['202508'], tables['202601'])
    lscr = screen(tables['202601'], lfeat, 'y', 'family')
    lk['W3a'] = {'pairs_screened': len(lscr), 'flags': flags(lscr, thresholds), 'max_auc': max((r['auc'] for r in lscr))}
    lk['W3b'] = deepchecks_run(tables['202508'], tables['202601'], 'y', ['family'])
    pos, neg, flagged = (set(), set(), set())
    with (B / 'build/third-game/202601/episodes.jsonl').open() as f:
        for line in f:
            e = json.loads(line)
            if e['split_excluded']:
                continue
            uid = e['unit_id']
            if e['selection_flag_differs_from_placement']:
                pos.add(uid)
            elif e['label'] is not None and e['selection_flag'] is not None:
                neg.add(uid)
            if e['selection_flag'] is not None and any((b['flag'] is not None and b['flag'] != e['selection_flag'] for b in e['buys'])):
                flagged.add(uid)
    lk['W5'] = {'documented_outcome_fields': ['SELECTBUY.success', 'BUY.success'], 'documented_conditions': ['gg.money>=gg.shop.buy_cost(buy)', 'gg.b.placement_valid(gg.b.hover_tgg.shop.selected_buy)'], 'agreement_rule_R4': unit_metrics(flagged, pos, neg), 'flagged_total': len(flagged)}
    results['workflows']['lakeland'] = lk
    from deepchecks.tabular import Dataset
    from deepchecks.tabular.checks import DataDuplicates
    aq = {}
    frames = {}
    for month in ('202605', '202606'):
        with zipfile.ZipFile(B / f'cache/aqualab-{month}-events.zip') as z:
            m = [i for i in z.infolist() if i.filename.endswith('.tsv')][0]
            frames[month] = pd.read_csv(z.open(m), sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE, encoding='utf-8-sig')
    aq['rows'] = {k: len(v) for k, v in frames.items()}
    aq['exact_duplicate_rows_reference'] = int(frames['202606'].duplicated().sum())
    aq['W1'] = pandera_check(frames['202605'], frames['202606'])
    dd = DataDuplicates().add_condition_ratio_less_or_equal(0).run(Dataset(frames['202606'], cat_features=[]))
    aq['W3b'] = {'check': 'Data Duplicates', 'value': str(dd.value)[:300], 'failed_conditions': [{'condition': c.name, 'details': str(c.details)} for c in dd.conditions_results if not c.is_pass()]}
    results['workflows']['aqualab'] = aq
    inc = json.loads((B / 'build/audit-increment/comparison.json').read_text())
    w = inc['results'][0]['windows']['checkpoint']
    results['workflows']['W2_existing'] = {'jowilder_checkpoint_availability': w['configurations']['availability'], 'timing_violations_passing_availability': w['timing_violations_passing_feature_availability']}
    results['machine_elapsed_seconds'] = round(time.monotonic() - started, 1)
    dump('results.json', results)
    print(json.dumps({k: list(v) if isinstance(v, dict) else v for k, v in results['workflows'].items()}, indent=1))
if __name__ == '__main__':
    main()
