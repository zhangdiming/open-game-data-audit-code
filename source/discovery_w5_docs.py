import json
import re
from pathlib import Path
B = Path(__file__).resolve().parents[1]
OUT = B / 'build/discovery-comparison'

def sections(text):
    event, rows = (None, [])
    for line in text.splitlines():
        m = re.match('^#{2,4}\\s+\\*\\*(.+?)\\*\\*', line)
        if m:
            event = m.group(1).strip()
            rows.append((event, None, event))
            continue
        if line.startswith('#'):
            if not line.startswith('####'):
                event = None
            continue
        cells = [c.strip() for c in line.strip().strip('|').split('|')] if line.lstrip().startswith('|') else None
        if cells and len(cells) >= 3 and (cells[0] not in ('**Name**', '---')):
            rows.append((event, cells[0], cells[0] + ' ' + cells[2]))
        elif line.strip() and event is not None:
            rows.append((event, None, line.strip()))
        elif line.strip():
            rows.append((None, None, line.strip()))
    return rows

def main():
    protocol = json.loads((B / 'source/protocol-discovery-comparison.json').read_text())
    keywords = protocol['workflows']['W5']['keywords']
    pattern = re.compile('\\b(' + '|'.join(keywords) + ')', re.I)
    result = {}
    for doc in sorted((OUT / 'docs').glob('*-readme.md')):
        matches = []
        for event, field, text in sections(doc.read_text(encoding='utf-8')):
            found = sorted({m.group(1).lower() for m in pattern.finditer(text)})
            if found:
                matches.append({'event': event, 'field': field, 'keywords': found, 'text': text[:300]})
        result[doc.name] = matches
    meta = json.loads((OUT / 'docs/kaggle-dataset-metadata.json').read_text())
    text = ' '.join((str(meta.get(k) or '') for k in ('title', 'subtitle', 'description')))
    result['kaggle-dataset-metadata.json'] = [{'event': None, 'field': None, 'keywords': sorted({m.group(1).lower() for m in pattern.finditer(s)}), 'text': s.strip()[:300]} for s in re.split('(?<=[.\\n])\\s+', text) if pattern.search(s)]
    (OUT / 'w5-keyword-matches.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    for k, v in result.items():
        print(k, len(v))
if __name__ == '__main__':
    main()
