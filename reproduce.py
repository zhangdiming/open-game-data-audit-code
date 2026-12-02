import argparse
import ast
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import tokenize
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
B = Path(__file__).resolve().parent
sys.path.insert(0, str(B / 'source'))
os.environ.setdefault('MPLCONFIGDIR', str(B / 'build/matplotlib'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(path):
    return json.loads((B / path).read_text())

def dump(path, obj):
    p = B / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def now():
    return datetime.now(timezone.utc).isoformat()

def records(path):
    with gzip.open(B / path, 'rt') as f:
        for line in f:
            yield json.loads(line)

def integrity():
    files = read('MANIFEST.json')
    for path, h in files.items():
        if sha(B / path) != h:
            raise RuntimeError('Package hash mismatch: ' + path)
    n = 0
    for path in files:
        if path.endswith('.py'):
            text = (B / path).read_text()
            assert not any((t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(text).readline))), path
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    assert ast.get_docstring(node) is None, path
            n += 1
    for item in read('provenance/code-transformation.json'):
        tree = ast.parse((B / item['package_path']).read_text())
        digest = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
        assert digest == item['executable_ast_sha256']
        assert sha(B / item['package_path']) == item['package_sha256']
    return {'files': len(files), 'python_files': n, 'comment_tokens': 0, 'docstrings': 0}

def verify_states():
    import pandas as pd
    from compare_audit_increment import RULES, evaluate
    from transfer_audit_core import audit
    result = []
    for entry in read('provenance/normalized-records.json'):
        count = 0
        batch = []
        seen = set()
        native_enabled = not any((m in entry['path'] for m in ['aqualab-202605', 'aqualab-202606']))

        def check(items):
            units = [r['unit'] for r in items]
            expected = pd.DataFrame([r['states'] for r in items])[list(RULES)]
            core = pd.DataFrame([{k: v['state'] for k, v in audit(u).items()} for u in units])[list(RULES)]
            assert core.equals(expected)
            frame = pd.DataFrame(units)
            for key in ['label', 'candidate_label', 'reference_label', 'cutoff', 'outcome_position', 'feature_latest_available']:
                frame[key] = pd.to_numeric(frame[key], errors='raise').astype(float)
            if native_enabled:
                native = evaluate(frame)
                assert native.equals(expected)
        for r in records(entry['path']):
            key = (r['unit']['unit_id'], r['unit']['window'])
            assert key not in seen
            seen.add(key)
            batch.append(r)
            count += 1
            if len(batch) == 8192:
                check(batch)
                batch.clear()
        if batch:
            check(batch)
        assert count == entry['records']
        row = {'file': entry['path'], 'records': count, 'property_states': count * len(RULES), 'core_disagreements': 0, 'pandera_records': count if native_enabled else 0, 'pandera_disagreements': 0 if native_enabled else None, 'native_scope': 'non-null target-ID domain' if native_enabled else 'core replay only; development includes unresolved target IDs outside the frozen native structural domain'}
        result.append(row)
        print(json.dumps(row), flush=True)
    return result

def verify_predictions():
    import numpy as np
    import pandas as pd
    folder = B / 'results/build/transfer-validation/jowilder/prediction'
    expected = json.loads((folder / 'results.json').read_text())
    primary = pd.read_csv(folder / 'primary-predictions.csv', float_precision='round_trip')
    models = ['question_prior'] + [w + '_' + f for w in ['prefix', 'checkpoint', 'capped_checkpoint'] for f in ['logistic_regression', 'lightgbm']]
    groups = {'all': list(range(19)), 'level4': list(range(4)), 'level12': list(range(4, 14)), 'level22': list(range(14, 19))}
    y = primary.y.to_numpy()
    q = primary.question.to_numpy()
    predictions = primary[models].to_numpy()
    assert set(q) == set(range(19))

    def macro(p):
        per = np.stack([np.mean((p[q == k] - y[q == k, None]) ** 2, axis=0) for k in range(19)])
        return np.stack([per[indices].mean(axis=0) for indices in groups.values()])
    scores = macro(predictions)
    max_error = 0.0
    for g, group in enumerate(groups):
        for m, model in enumerate(models):
            max_error = max(max_error, abs(scores[g, m] - expected['primary_brier'][group][model]))
    saved = np.load(folder / 'bootstrap-scores.npz', allow_pickle=False)
    sampled = np.load(folder / 'bootstrap-predictions.npz', allow_pickle=False)
    resamples = np.load(folder / 'session-resamples.npz', allow_pickle=False)
    assert list(sampled['model_names']) == models
    assert list(saved['groups']) == list(groups)
    samples = sampled['predictions']
    codes, keys = pd.factorize(primary.session_key, sort=True)
    assert np.array_equal(keys, resamples['test_session_keys'])
    weights = resamples['test_counts']
    assert samples.shape == (100, len(y), 7)
    assert weights.shape == (100, 20, len(keys))
    generated = np.random.default_rng(20261028).multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=(100, 20))
    assert np.array_equal(generated, weights)
    train_keys = resamples['train_session_keys']
    train_generated = np.random.default_rng(20261027).multinomial(len(train_keys), np.full(len(train_keys), 1 / len(train_keys)), size=100)
    assert np.array_equal(train_generated, resamples['train_counts'])
    assert not set(keys) & set(train_keys)
    flat = codes * 19 + q
    counts = np.bincount(flat, minlength=len(keys) * 19).reshape(len(keys), 19)
    for r in range(100):
        train_score = macro(samples[r])
        max_error = max(max_error, float(np.max(abs(train_score - saved['training_only'][r]))))
        losses = np.stack([np.bincount(flat, weights=(samples[r, :, m] - y) ** 2, minlength=len(keys) * 19).reshape(len(keys), 19) for m in range(7)], axis=-1)
        numerator = np.einsum('ts,sqm->tqm', weights[r], losses, optimize=True)
        denominator = weights[r] @ counts
        assert (denominator > 0).all()
        per = numerator / denominator[:, :, None]
        joint = np.stack([per[:, indices].mean(axis=1) for indices in groups.values()], axis=1)
        max_error = max(max_error, float(np.max(abs(joint - saved['joint'][r]))))
    for c in expected['contrasts']:
        g = list(groups).index(c['group'])
        l, r = (models.index(c['left']), models.index(c['right']))
        t = saved['training_only'][:, g, l] - saved['training_only'][:, g, r]
        j = (saved['joint'][:, :, g, l] - saved['joint'][:, :, g, r]).ravel()
        max_error = max(max_error, abs(scores[g, l] - scores[g, r] - c['primary_difference']))
        max_error = max(max_error, float(np.max(abs(np.quantile(t, [0.025, 0.975]) - c['training_only_percentile95']))))
        max_error = max(max_error, float(np.max(abs(np.quantile(j, [0.025, 0.975]) - c['joint_percentile95']))))
        assert (t > 0).sum() == c['training_positive'] and (t < 0).sum() == c['training_negative']
    assert max_error < 1e-12
    return {'evaluation_rows': len(primary), 'models': 7, 'target_ids': 19, 'training_resamples': 100, 'joint_draws': 2000, 'maximum_score_or_interval_error': max_error, 'model_refits': 0}

def verify_figures_and_cohorts():
    import numpy as np
    data = read('data/figure-data.json')
    for path, h in data['source_sha256'].items():
        p = B / 'results' / path
        if p.exists():
            assert sha(p) == h
        else:
            with gzip.open(str(p) + '.gz', 'rb') as f:
                assert hashlib.file_digest(f, 'sha256').hexdigest() == h
    matrix = np.zeros((2, 2), dtype=int)
    for r in records('results/build/third-game/202601/episodes.jsonl.gz'):
        if not r['split_excluded'] and r['selection_flag'] in (0, 1) and (r['label'] in (0, 1)):
            matrix[r['selection_flag'], r['label']] += 1
    assert matrix.tolist() == data['lakeland']['paired_matrix']
    evidence = read('data/revision-evidence-check.json')
    assert evidence['status'] == 'passed'
    assert sha(B / 'data/figure-data.json') == evidence['input_sha256']['build/publication/figure-data.json']
    evidence_checked = 1
    for path, h in evidence['input_sha256'].items():
        if (B / 'results' / path).exists():
            assert sha(B / 'results' / path) == h
            evidence_checked += 1
    branch = 'results/build/dedup-validation/production-branch/'
    excluded = read(branch + 'nonproduction-sessions.json')['months']
    previous = {'202605': 'transfer-validation/aqualab/202605', '202606': 'transfer-validation/aqualab/202606', '202608': 'dedup-validation/strict/202608'}
    error = 0.0
    removed = {}
    for month in ['202605', '202606', '202608']:
        expected = read(branch + month + '.json')
        drop = set(excluded[month])
        assert len(drop) == expected['nonproduction_sessions']['all']
        rows = [r for r in records(f'results/build/dedup-validation/exact/{month}/semantic-records.jsonl.gz') if not r['split_excluded']]
        kept = [r for r in rows if r['unit_id'].split(':')[0] not in drop]
        removed[month] = len(rows) - len(kept)
        assert removed[month] == expected['nonproduction_sessions']['evaluated_units']
        s = data['aqualab']['feedback'][month]
        assert len(kept) == s['episodes'] == expected['cohorts']['combined']['episodes']
        assert sum((r['operational_label'] == 0 for r in kept)) == s['first_rejection'] == expected['cohorts']['combined']['rejection']
        assert sum((r['rejection_then_completion'] for r in kept)) == s['later_completion']
        old = {r['unit_id']: r for r in records(f'results/build/{previous[month]}/episodes.jsonl.gz')}
        new = {r['unit_id']: r for r in records(f'results/build/dedup-validation/exact/{month}/episodes.jsonl.gz')}
        if month == '202606':
            assert set(old) <= set(new)
            assert all((old[k] == new[k] for k in old))
            assert expected['cohorts'] == data['aqualab']['june_cohorts']
            assert expected['restored_minus_old']['rejection_fraction_all'] == data['aqualab']['june_difference']
        cohorts = {'old': [e for e in old.values() if not e['split_excluded'] and e['session_key'] not in drop], 'restored': [e for k, e in new.items() if k not in old and (not e['split_excluded']) and (e['session_key'] not in drop)]}
        matrices = {}
        for key, episodes in cohorts.items():
            by = {}
            for e in episodes:
                by.setdefault(e['session_key'], [0, 0, 0])[2 if e['label'] is None else e['label']] += 1
            m = np.array(list(by.values()), dtype=int).reshape(-1, 3)
            target = expected['cohorts'][key]
            assert len(m) == target['sessions'] and m.sum() == target['episodes']
            assert m[:, 0].sum() == target['rejection']
            matrices[key] = m
        if not (len(matrices['old']) and len(matrices['restored'])):
            assert expected['restored_minus_old'] is None
            continue
        rng = np.random.default_rng(20261029)
        draws = {}
        for key, m in matrices.items():
            weights = rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=2000)
            counts = weights @ m
            draws[key] = counts[:, 0] / counts.sum(axis=1)
        interval = np.quantile(draws['restored'] - draws['old'], [0.025, 0.975])
        error = max(error, float(np.max(abs(interval - expected['restored_minus_old']['rejection_fraction_all']['percentile95']))))
    assert error < 1e-12
    return {'figure_source_hashes': len(data['source_sha256']), 'paired_targets': int(matrix.sum()), 'paired_disagreements': int(matrix[0, 1] + matrix[1, 0]), 'evidence_input_hashes': evidence_checked, 'branch_rule_removed_units': removed, 'cohort_interval_maximum_error': error}

def verify():
    started = time.monotonic()
    result = {'started_utc': now(), 'integrity': integrity(), 'normalized_checks': verify_states(), 'prediction_checks': verify_predictions(), 'figure_checks': verify_figures_and_cohorts()}
    result['status'] = 'passed'
    result['elapsed_seconds'] = time.monotonic() - started
    result['python'] = platform.python_version()
    result['packages'] = {n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'pandera', 'matplotlib']}
    dump('logs/verification.json', result)
    print(json.dumps(result), flush=True)

def run(script, *args):
    command = [sys.executable, '-B', str(B / 'source' / script), *args]
    started = time.monotonic()
    proc = subprocess.run(command, cwd=B, text=True, capture_output=True)
    out = []
    for line in proc.stdout.splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if not out:
        try:
            out = [json.loads(proc.stdout)]
        except json.JSONDecodeError:
            pass
    receipt = {'command': [Path(command[0]).name, '-B', 'source/' + script, *args], 'returncode': proc.returncode, 'elapsed_seconds': time.monotonic() - started, 'finished_utc': now(), 'json_output': out, 'stdout_sha256': hashlib.sha256(proc.stdout.encode()).hexdigest(), 'stderr_sha256': hashlib.sha256(proc.stderr.encode()).hexdigest(), 'stderr_bytes': len(proc.stderr.encode())}
    tag = script.removesuffix('.py') + '-' + hashlib.sha256(json.dumps(args).encode()).hexdigest()[:12]
    dump('logs/' + tag + '.json', receipt)
    print(json.dumps({'command': receipt['command'], 'returncode': proc.returncode, 'elapsed_seconds': receipt['elapsed_seconds']}), flush=True)
    if proc.returncode:
        sys.stderr.write(proc.stderr)
        raise RuntimeError('Subprocess failed: ' + script)

def fetch(game, cache_from):
    integrity()
    with zipfile.ZipFile(B / 'data/runtime-support.zip') as z:
        for entry in z.infolist():
            destination = (B / entry.filename).resolve()
            if not destination.is_relative_to(B.resolve()):
                raise RuntimeError('Unsafe support path')
            if destination.exists():
                assert destination.read_bytes() == z.read(entry)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(z.read(entry))
    fetched = []
    for item in read('provenance/downloads.json'):
        if game != 'all' and item['game'] != game:
            continue
        path = B / item['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            if cache_from:
                source = Path(cache_from) / Path(item['path']).relative_to('cache')
                if not source.is_file() or sha(source) != item['sha256']:
                    raise RuntimeError('Missing or changed cached input: ' + str(source))
                path.symlink_to(source.resolve())
            else:
                part = path.with_suffix(path.suffix + '.part')
                request = urllib.request.Request(item['url'], headers={'User-Agent': 'OpenGameDataAudit-Reproduction/1.0'})
                with urllib.request.urlopen(request, timeout=90) as response, part.open('wb') as dest:
                    shutil.copyfileobj(response, dest)
                if sha(part) != item['sha256']:
                    raise RuntimeError('Downloaded bytes differ from recorded source: ' + item['path'])
                part.rename(path)
        assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256']
        fetched.append({'path': item['path'], 'sha256': item['sha256']})
    dump('logs/inputs-' + game + '.json', {'verified_utc': now(), 'files': fetched})
    print(json.dumps({'verified_inputs': len(fetched), 'game': game}), flush=True)

def receipt(name):
    original = read('provenance/original/' + name)
    key = next((k for k in ['source_sha256', 'input_and_code_sha256', 'sha256'] if k in original))
    hashes = {p: sha(B / p) for p in original[key]}
    dump(name, {'created_utc': now(), 'phase': 'Reproduction configuration generated after comment removal; not the original experiment freeze', 'original_receipt': 'provenance/original/' + name, key: hashes})

def raw(game, cache_from):
    targets = {'jowilder': 'build/transfer-validation/jowilder', 'aqualab': 'build/dedup-validation', 'lakeland': 'build/third-game'}
    if (B / targets[game]).exists():
        raise RuntimeError('Use a fresh extraction for raw replay: ' + targets[game])
    fetch(game, cache_from)
    if not (B / 'build/transfer-validation/core-freeze.json').exists():
        receipt('build/transfer-validation/core-freeze.json')
    run('test_transfer_audit_core.py')
    if game == 'lakeland':
        run('lakeland_transfer_adapter.py', '202508')
        run('verify_lakeland_transfer.py', '202508')
        run('lakeland_transfer_adapter.py', '202601', '--previous', '202508')
        run('verify_lakeland_transfer.py', '202601')
        for month in ['202508', '202601']:
            got = read(f'build/third-game/{month}/audit.json')
            expected = read(f'results/build/third-game/{month}/audit.json')
            for key in ['summary', 'task_metrics', 'core_states', 'identity_isolation', 'all_units']:
                assert got[key] == expected[key], key
    elif game == 'jowilder':
        run('run_transfer_jowilder.py', 'sources')
        run('run_transfer_jowilder.py', 'build', '--month', '202401')
        receipt('build/transfer-validation/jowilder-adapter-freeze.json')
        run('run_transfer_jowilder.py', 'build', '--month', '202402')
        for month in ['202401', '202402']:
            run('run_transfer_jowilder.py', 'audit', '--month', month)
        from audit_official_answers import literal
        from build_target_contract import compile_rules
        mapping = literal('_answer_fqid_to_q_num', B / 'cache/ogd-Enumerators-df72162.py')
        rules, files = compile_rules(mapping)
        dump('build/target-contract/target-audit.json', {'question_rules': rules})
        run('verify_transfer_jowilder.py', 'features', '--months', '202401', '202402')
        run('verify_transfer_reference.py')
    else:
        receipt('build/transfer-validation/aqualab/adapter-freeze.json')
        for month in ['202605', '202606']:
            run('aqualab_transfer_adapter.py', 'build', '--month', month)
        (B / 'build/dedup-validation').mkdir(parents=True, exist_ok=True)
        run('aqualab_semantic_evidence.py', 'compile')
        receipt('build/dedup-validation/confirmation-freeze.json')
        for month in ['202605', '202606', '202608']:
            if month == '202608':
                run('aqualab_dedup_validation.py', month, '--policy', 'strict')
                run('verify_aqualab_dedup.py', month, '--policy', 'strict')
            run('aqualab_dedup_validation.py', month, '--policy', 'exact')
            run('verify_aqualab_dedup.py', month, '--policy', 'exact')
            run('aqualab_semantic_evidence.py', month)
            run('verify_aqualab_semantics.py', month)
            run('summarize_aqualab_dedup.py', month)
            run('verify_aqualab_comparison.py', month)
            expected = read(f'results/build/dedup-validation/comparison-{month}.json')
            got = read(f'build/dedup-validation/comparison-{month}.json')
            assert got['cohorts'] == expected['cohorts']
            assert got['restored_minus_old'] == expected['restored_minus_old']
        for step in ['202605', '202606', '202608', 'split-check', 'sessions']:
            run('aqualab_branch_exclusion.py', step)
        for name in ['202605', '202606', '202608', 'split-dependence', 'nonproduction-sessions']:
            got = read(f'build/dedup-validation/production-branch/{name}.json')
            expected = read(f'results/build/dedup-validation/production-branch/{name}.json')
            for d in [got, expected]:
                d.pop('source', None)
                for key in ['source', 'stored_comparison']:
                    d.get('input_sha256', {}).pop(key, None)
            assert got == expected, name
    dump('logs/raw-' + game + '.json', {'status': 'passed', 'game': game, 'finished_utc': now()})

def rescore():
    integrity()
    staged = {'build/shadowspect/confirmation/audit.json': 'results/build/shadowspect/confirmation/audit.json', 'build/shadowspect/confirmation/units.jsonl': 'results/build/shadowspect/confirmation/units.jsonl.gz', 'build/shadowspect/confirmation/segments.jsonl': 'results/build/shadowspect/confirmation/segments.jsonl.gz', 'build/alienrescue/confirmation-audit.json': 'results/build/alienrescue/confirmation-audit.json'}
    for doc in sorted((B / 'results/build/discovery-comparison/docs').iterdir()):
        staged['build/discovery-comparison/docs/' + doc.name] = 'results/build/discovery-comparison/docs/' + doc.name
    for dest in staged:
        if (B / dest).exists():
            raise RuntimeError('Use a fresh extraction for rescoring: ' + dest)
    for dest, src in staged.items():
        (B / dest).parent.mkdir(parents=True, exist_ok=True)
        if src.endswith('.gz'):
            with gzip.open(B / src, 'rb') as s, (B / dest).open('wb') as d:
                shutil.copyfileobj(s, d)
        else:
            shutil.copyfile(B / src, B / dest)
    for item in read('provenance/result-streams.json'):
        dest = item['original_path']
        if dest in staged:
            assert sha(B / dest) == item['original_sha256'], dest
    run('score_shadowspect_predictions.py')
    run('recheck_shadowspect_mapping.py')
    run('score_alienrescue_predictions.py')
    run('compare_shadowspect_pandera.py')
    run('discovery_w5_docs.py')
    checks = {}
    for path in ['build/shadowspect/confirmation/prediction-scores.json', 'build/shadowspect/confirmation/mapping-recheck.json', 'build/alienrescue/confirmation-prediction-scores.json', 'build/discovery-comparison/w5-keyword-matches.json']:
        assert sha(B / path) == sha(B / 'results' / path), path
        checks[path] = 'byte-identical to the saved result'
    got, expected = (read('build/shadowspect/confirmation/pandera-agreement.json'), read('results/build/shadowspect/confirmation/pandera-agreement.json'))
    units = 'build/shadowspect/confirmation/units.jsonl'
    assert got['sha256'][units] == expected['sha256'][units]
    for d in (got, expected):
        for key in ['sha256', 'python', 'packages']:
            d.pop(key)
    assert got == expected
    checks['build/shadowspect/confirmation/pandera-agreement.json'] = 'equal except code hashes and environment versions'
    shadow, alien = (read('build/shadowspect/confirmation/prediction-scores.json'), read('build/alienrescue/confirmation-prediction-scores.json'))
    result = {'status': 'passed', 'finished_utc': now(), 'checks': checks, 'shadowspect': {'hits': shadow['hits'], 'scored': shadow['scored']}, 'alienrescue': {'hits': alien['hits'], 'scored': alien['scored']}, 'shadowspect_pandera': {'compared_rule_cells': got['compared_rule_cells'], 'core_disagreements': got['core_disagreements']}, 'scope': 'Rescoring of the saved Shadowspect and Alien Rescue confirmation outputs with the frozen scoring programs, the post hoc unit-level Shadowspect task-mapping check, the Shadowspect Pandera agreement and the documentation keyword rules; no raw log is read'}
    dump('logs/rescore.json', result)
    print(json.dumps(result), flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['verify', 'figures', 'rescore', 'fetch', 'raw', 'predict'])
    p.add_argument('--game', choices=['jowilder', 'aqualab', 'lakeland', 'all'], default='all')
    p.add_argument('--cache-from')
    a = p.parse_args()
    if a.action == 'verify':
        verify()
    elif a.action == 'figures':
        integrity()
        run('render_paper_figures.py', '--data', 'data/figure-data.json', '--evidence', 'data/revision-evidence-check.json', '--output', 'build/regenerated-assets')
    elif a.action == 'rescore':
        rescore()
    elif a.action == 'fetch':
        fetch(a.game, a.cache_from)
    elif a.action == 'raw':
        if a.game == 'all':
            for game in ['jowilder', 'aqualab', 'lakeland']:
                raw(game, a.cache_from)
        else:
            raw(a.game, a.cache_from)
    else:
        integrity()
        run('train_transfer_jowilder.py')
        run('verify_transfer_jowilder.py', 'prediction')
if __name__ == '__main__':
    main()
