import collections
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'build/version-fields'
RELEASES = {'jowilder': ['202401', '202402'], 'aqualab': ['202605', '202606', '202608'], 'lakeland': ['202508', '202601']}
FIELDS = ['app_version', 'app_branch', 'log_version']
JO_PATHS = ['src/scenes/ui.js', 'src/scenes/data.js', *[f'assets/data/levels/tunic/scenes/capitol_{i}/rooms/hall/{kind}/{name}.meta' for i, c in [(0, 1), (1, 2), (2, 4)] for kind, name in [('cutscenes', f'chap{c}_finale_c'), ('wildcards', f'chap{c}_finale')]], 'src/utils/log_events.js', 'src/utils/simplelog.js', 'assets/data/levels/tunic/scenes/capitol_1/rooms/hall/wildcards/chap2_teddy_finale.meta']
LAKELAND_WITNESSES = ['new slog("LAKELAND",20)', 'success: gg.money >= gg.shop.buy_cost(buy)', 'placement_valid']
csv.field_size_limit(2 ** 31 - 1)

def scan(path):
    with zipfile.ZipFile(path) as z:
        member = [m for m in z.namelist() if m.endswith('_events.tsv')]
        assert len(member) == 1
        events = collections.Counter()
        sessions = collections.defaultdict(set)
        with z.open(member[0]) as raw:
            for r in csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig', newline=''), delimiter='\t'):
                t = '|'.join((r[k] for k in FIELDS))
                events[t] += 1
                sessions[r['session_id']].add(t)
    return (member[0], events, sessions)

def composition(sessions):
    return dict(collections.Counter((' + '.join(sorted(v)) for v in sessions.values())).most_common())

def git(repo, *args):
    env = {**os.environ, 'GIT_NO_LAZY_FETCH': '1'}
    return subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=True, env=env).stdout.strip()

def history(repos):
    jo = repos / 'jowilder'
    lk = repos / 'lakeland'
    date = lambda r, c: git(r, 'log', '-1', '--format=%H %cs %s', c)
    return {'jowilder': {'log_version_10_commit': date(jo, '28ce51d4'), 'decisive_paths': JO_PATHS, 'decisive_changes_28ce51d4_to_3fdac853': git(jo, 'log', '--format=%h %cs %s', '28ce51d4..3fdac853', '--', *JO_PATHS).splitlines(), 'stable_from': date(jo, '3fdac853'), 'cited_revision': date(jo, 'b4d2be9c'), 'decisive_diff_3fdac853_to_b4d2be9c': git(jo, 'diff', '--name-only', '3fdac853', 'b4d2be9c', '--', *JO_PATHS).splitlines(), 'last_master_before_2024_02_01': git(jo, 'log', '--first-parent', '--before=2024-02-01', '-1', '--format=%H %cs', 'origin/master'), 'decisive_diff_b4d2be9c_to_a4e97f0e': git(jo, 'diff', '--name-only', 'b4d2be9c', 'a4e97f0e', '--', *JO_PATHS).splitlines(), 'decisive_commits_b4d2be9c_to_a4e97f0e': git(jo, 'log', '--format=%h %cs %s', 'b4d2be9c..a4e97f0e', '--', *JO_PATHS).splitlines(), 'remote_branches': git(jo, 'branch', '-r').split()}, 'lakeland': {'log_version_20_commit': date(lk, 'a049936'), 'slog_before': [l.strip() for l in git(lk, 'show', 'a049936~1:src/logging.js').splitlines() if 'new slog' in l], 'witnesses_present': {c: {w: w in git(lk, 'show', f'{c}:src/logging.js') for w in LAKELAND_WITNESSES} for c in ['a049936', 'f5cafbf']}, 'witness_count_changes': {w: git(lk, 'log', '--format=%h %cs', f'-S{w}', 'origin/master', '--', 'src/logging.js').splitlines() for w in LAKELAND_WITNESSES[1:]}, 'cited_revision': date(lk, 'f5cafbf'), 'head': date(lk, 'origin/master'), 'logging_diff_f5cafbf_to_head': git(lk, 'diff', '--name-only', 'f5cafbf', 'origin/master', '--', 'src/logging.js').splitlines()}}

def main():
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'date': time.strftime('%Y-%m-%d'), 'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'releases': {}}
    for game, months in RELEASES.items():
        for month in months:
            path = ROOT / f'cache/{game}-{month}-events.zip'
            member, events, sessions = scan(path)
            r = {'member': member, 'events': sum(events.values()), 'sessions': len(sessions), 'event_tuples': dict(events.most_common()), 'session_tuple_sets': composition(sessions)}
            if game == 'aqualab':
                keys = {hashlib.sha256(s.encode()).hexdigest(): v for s, v in sessions.items()}
                units = [json.loads(l)['unit']['unit_id'] for l in (ROOT / f'build/dedup-validation/exact/{month}/contract-records.jsonl').open(encoding='utf-8')]
                by_unit = collections.Counter((' + '.join(sorted(keys[u.rsplit(':', 1)[0]])) for u in units))
                cohort = {u.rsplit(':', 1)[0] for u in units}
                r['evaluation_cohort'] = {'units': len(units), 'sessions': len(cohort), 'units_by_tuple_set': dict(by_unit.most_common()), 'sessions_by_tuple_set': dict(collections.Counter((' + '.join(sorted(keys[k])) for k in cohort)).most_common())}
            report['releases'][f'{game}-{month}'] = r
            print(json.dumps({'release': f'{game}-{month}', 'events': r['events'], 'seconds': round(time.monotonic() - start, 1)}), flush=True)
    if len(sys.argv) > 1:
        report['source_history'] = history(Path(sys.argv[1]))
    report['seconds'] = time.monotonic() - start
    (OUT / 'version-evidence.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
if __name__ == '__main__':
    main()
