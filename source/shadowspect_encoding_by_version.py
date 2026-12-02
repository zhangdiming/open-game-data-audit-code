import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from shadowspect_transfer_adapter import archives, parse_correct, value
B = Path(__file__).resolve().parents[1]

def kind(v):
    if v is None:
        return 'missing'
    if str(v).strip().startswith('['):
        return 'bracketed list'
    return 'comma-separated' if parse_correct(v) is not None else 'other'

def main():
    months = sorted(json.loads((B / 'build/shadowspect/archives.json').read_text()))
    counts = Counter()
    for month, path in archives(months):
        with zipfile.ZipFile(path) as z:
            member = [i for i in z.infolist() if i.filename.endswith('.tsv')][0]
            for row in csv.DictReader(io.TextIOWrapper(z.open(member), encoding='utf-8-sig'), delimiter='\t'):
                if row['event_name'] != 'check_solution':
                    continue
                try:
                    d = json.loads(row['event_data'] or '{}')
                except ValueError:
                    d = {}
                v = value(d.get('correct')) if isinstance(d, dict) else None
                counts[month, row['app_version'], row['log_version'], kind(v)] += 1
    rows = [{'month': m, 'app_version': a, 'log_version': l, 'encoding': k, 'check_events': n} for (m, a, l, k), n in sorted(counts.items())]
    by_version = Counter()
    for r in rows:
        by_version[f"{r['app_version']}|{r['log_version']}|{r['encoding']}"] += r['check_events']
    out = {'scope': 'raw check_solution events before deduplication and segmentation; descriptive, after confirmation scoring', 'by_version': dict(sorted(by_version.items())), 'rows': rows}
    (B / 'build/shadowspect/encoding-by-version.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out['by_version']))
if __name__ == '__main__':
    main()
