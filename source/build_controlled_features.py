import csv
import hashlib
import itertools
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ['room_coor_y', 'room_coor_x', 'screen_coor_x', 'screen_coor_y', 'level']
GROUPS = ['0-4', '5-12', '13-22']

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

class Accumulator:

    def __init__(self):
        self.sums = [0.0] * 5
        self.counts = [0] * 5
        self.elapsed = 0.0
        self.music = -np.inf
        self.n = 0
        self.fqid = 0
        self.sets = {k: set() for k in ['name', 'room_fqid', 'event_name']}

    def add(self, r):
        self.n += 1
        for i, k in enumerate(NUMERIC):
            if r[k]:
                v = float(r[k])
                assert math.isfinite(v)
                self.sums[i] += v
                self.counts[i] += 1
        if r['elapsed_time']:
            self.elapsed += float(r['elapsed_time'])
        if r['music']:
            self.music = max(self.music, float(r['music']))
        for k, s in self.sets.items():
            if r[k]:
                s.add(r[k])
        self.fqid += bool(r['fqid'])

    def vector(self):
        means = [s / n if n else np.nan for s, n in zip(self.sums, self.counts)]
        return [means[0], means[1], means[2], self.elapsed, means[3], means[4], self.music if self.music != -np.inf else np.nan, len(self.sets['name']), len(self.sets['room_fqid']), len(self.sets['event_name']), self.fqid]

def pandas_reference(records):
    df = pd.DataFrame(records).replace('', np.nan)
    for k in NUMERIC + ['elapsed_time', 'music']:
        df[k] = pd.to_numeric(df[k])
    ans = []
    for group in GROUPS:
        g = df[df.level_group == group]
        ans.append([g.room_coor_y.mean(), g.room_coor_x.mean(), g.screen_coor_x.mean(), g.elapsed_time.sum(), g.screen_coor_y.mean(), g.level.mean(), g.music.max(), g.name.nunique(), g.room_fqid.nunique(), g.event_name.nunique(), g.fqid.count()])
    return np.array(ans, dtype=float)

def main():
    start = time.monotonic()
    out = ROOT / 'build/controlled-audit'
    out.mkdir(exist_ok=True)
    assert not (out / 'features.npz').exists(), 'Do not overwrite frozen experiment inputs'
    protocol = ROOT / 'source/protocol-controlled-audit.json'
    spec = json.loads(protocol.read_text(encoding='utf-8'))
    data = ROOT / 'cache/train.csv'
    labels = ROOT / 'cache/train_labels.csv'
    assert sha(data) == spec['data']['train_sha256']
    assert sha(labels) == spec['data']['labels_sha256']
    table = pd.read_csv(labels, dtype={'session_id': str})
    parts = table.session_id.str.rsplit('_q', n=1, expand=True)
    table['sid'] = parts[0]
    table['q'] = parts[1].astype(int)
    ids = sorted(table.sid.unique(), key=int)
    rank = {s: i for i, s in enumerate(ids)}
    y = np.full((len(ids), 18), -1, dtype=np.int8)
    for r in table.itertuples():
        assert y[rank[r.sid], r.q - 1] == -1
        y[rank[r.sid], r.q - 1] = r.correct
    assert np.isin(y, [0, 1]).all() and len(ids) == spec['data']['sessions']
    x = np.full((len(ids), 3, 11), np.nan)
    counts = np.zeros((len(ids), 3), dtype=np.int32)
    seen = set()
    verified = 0
    with data.open(newline='', encoding='utf-8') as f:
        for sid, it in itertools.groupby(csv.DictReader(f), lambda r: r['session_id']):
            assert sid in rank and sid not in seen
            acc = [Accumulator() for _ in GROUPS]
            records = [] if verified < 10 else None
            for r in it:
                acc[GROUPS.index(r['level_group'])].add(r)
                if records is not None:
                    records.append(r)
            values = np.array([a.vector() for a in acc])
            assert all((a.n > 0 for a in acc))
            if records is not None:
                np.testing.assert_allclose(values, pandas_reference(records), rtol=1e-10, atol=1e-08, equal_nan=True)
                verified += 1
            x[rank[sid]] = values
            counts[rank[sid]] = [a.n for a in acc]
            seen.add(sid)
            if len(seen) % 3000 == 0:
                print(json.dumps({'sessions': len(seen), 'seconds': round(time.monotonic() - start, 1)}), flush=True)
    assert seen == set(ids) and counts.sum() == 26296946
    np.savez_compressed(out / 'features.npz', session_ids=np.array(ids), y=y, stage_features=x, feature_names=np.array(spec['features'][1:]), event_counts=counts)
    report = {'date': '2026-10-22', 'protocol_sha256': sha(protocol), 'code_sha256': sha(__file__), 'features_sha256': sha(out / 'features.npz'), 'sessions': len(ids), 'labels': y.size, 'events': int(counts.sum()), 'pandas_reference_sessions': verified, 'nan_cells_by_feature': dict(zip(spec['features'][1:], np.isnan(x).sum(axis=(0, 1)).tolist())), 'seconds': time.monotonic() - start, 'pandas': pd.__version__, 'numpy': np.__version__}
    (out / 'feature-manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)
if __name__ == '__main__':
    main()
