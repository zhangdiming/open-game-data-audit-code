import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
B = Path(__file__).resolve().parents[1]
DATA = B / 'cache/alienrescue'
OUT = B / 'build/alienrescue'
OTHER_TOOLS = {'Alien DB', 'solar-system-db', 'MissionDB', 'missions-db', 'Concepts DB', 'conceptDB', 'spectra', 'periodic-table', 'Notebook', 'Probe Design', 'probeDesign', 'missionControl'}
ALL_TOOLS = OTHER_TOOLS | {'CommunicationCenter'}
ALIENS = {'Jakala-Tay', 'Akona', 'Eolani', 'Sylcari', 'Kaylid', 'Wroft'}
VERBS = {'Click', 'Open', 'Close', 'Select', 'Add', 'Create', 'Edit', 'Change'}
WORDS = ['correct', 'score', 'feedback', 'success', 'submit', 'complete', 'grade']

def frame(name, sep):
    df = pd.read_csv(DATA / name, sep=sep, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    df.columns = [c.strip('|').replace('__dataLog__', '') for c in df.columns]
    return df

def main(split):
    log = frame('Log_Raw.csv', '\t')
    tab = frame('Duration_Charateristics.csv', ',')
    first = lambda s: s.map(lambda u: hashlib.sha256(u.encode()).hexdigest()[0])
    want = (lambda s: first(s).isin(list('012'))) if split == 'development' else lambda s: ~first(s).isin(list('012'))
    n_log_players = log['userId'].nunique()
    log = log[want(log['userId'])].copy()
    raw_events = len(log)
    log['row'] = range(len(log))
    log = log.drop_duplicates(subset=['action', 'note', 'timestamp', 'tool', 'userId'], keep='first')
    log['t'] = pd.to_datetime(log['timestamp'].str.strip(), format='%A, %B %d, %Y %I:%M %p', errors='coerce')
    log['writing'] = (log['tool'] == 'CommunicationCenter') & (log['note'].isin(['Write Recommendation', 'Submit']) | log['note'].isin(ALIENS) | log['note'].str.isupper() & ~log['note'].str.contains('/'))
    verb_ok = log['action'].str.split(' ').str[0].str.rstrip(':').isin(VERBS)
    h7 = int((~verb_ok | ~log['tool'].isin(ALL_TOOLS) | log['t'].isna()).sum())
    low = (log['action'] + '\x1f' + log['tool'] + '\x1f' + log['note']).str.lower()
    h2h3 = int(low.apply(lambda v: any((w in p for p in v.split('\x1f') for w in WORDS))).sum())
    t6 = log.groupby('userId')['t'].apply(lambda s: bool((s.diff().dt.total_seconds() < 0).any()))
    tab = tab[want(tab['userId'])]
    scores = tab.groupby('userId')['solution_score'].agg(lambda s: set(s))
    states = {k: {} for k in ['feature_availability', 'pre_outcome_timing', 'missingness', 'task_mapping']}
    sep_units = writing_units = 0
    for uid, g in log.sort_values(['t', 'row']).groupby('userId', sort=False):
        g = g.reset_index(drop=True)
        w = g.index[g['writing']].tolist()
        labels = scores.get(uid, set())
        label = labels and len(labels) == 1
        if w:
            writing_units += 1
            lo, hi = (g.loc[w[0], 't'], g.loc[w[-1], 't'])
            sep_units += int(((g['t'] > lo) & (g['t'] < hi) & g['tool'].isin(OTHER_TOOLS)).any())
            fa, timing = ('supported', 'supported')
            miss = 'supported' if label else 'unknown'
        else:
            fa, timing = ('unknown', 'unknown')
            miss = 'violated' if label else 'supported'
        subs = [i for i in w if g.loc[i, 'note'] == 'Submit']
        named = [g.loc[i, 'note'] for i in w if subs and i < subs[-1] and (g.loc[i, 'note'] in ALIENS)]
        tm = 'unknown' if not named else 'supported' if named[-1] == 'Jakala-Tay' else 'violated'
        for k, v in [('feature_availability', fa), ('pre_outcome_timing', timing), ('missingness', miss), ('task_mapping', tm)]:
            states[k][v] = states[k].get(v, 0) + 1
    h1 = int((pd.to_numeric(tab['Communication Center'], errors='coerce').fillna(0) > 0).sum())
    return {'players': int(log['userId'].nunique()), 'raw_events': raw_events, 'events': len(log), 'log_players_all': n_log_players, 'core_states': states, 'h1_rows_message_tool_duration_positive': h1, 'h1_rows': len(tab), 'h2h3_events_keyword': h2h3, 'h4_units_with_writing': writing_units, 'h4_units_separated': sep_units, 'h6_players_timestamp_decrease': int(t6.sum()), 'h7_events_undocumented': h7}

def compare(split, replay):
    a = json.loads((OUT / f'{split}-audit.json').read_text())
    adapter = {'players': a['summary']['players'], 'raw_events': a['summary']['raw_events'], 'events': a['summary']['events'], 'log_players_all': a['summary']['log_players_all'], 'core_states': {k: a['core_states'][k] for k in replay['core_states']}, **{k: a['hazard_metrics'][k] for k in replay if k.startswith(('h1', 'h2', 'h4', 'h6', 'h7'))}}
    diff = {k: {'adapter': adapter[k], 'replay': replay[k]} for k in replay if adapter[k] != replay[k]}
    out = {'split': split, 'compared': sorted(replay), 'differences': diff, 'replay': replay}
    (OUT / f'{split}-verification.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'split': split, 'differences': diff}))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=['development', 'confirmation'])
    s = p.parse_args().split
    compare(s, main(s))
