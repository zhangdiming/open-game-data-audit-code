import hashlib
import json
import subprocess
from pathlib import Path
B = Path(__file__).resolve().parents[1]
RECORD = B / 'cache/alienrescue-docs/mendeley-mkcc46knth-v1.json'
OUT = B / 'cache/alienrescue'
FILES = B / 'build/alienrescue/files.json'

def main():
    freeze = json.loads((B / 'build/alienrescue/prediction-freeze.json').read_text())
    for name, digest in freeze['files'].items():
        assert hashlib.sha256((B / name).read_bytes()).hexdigest() == digest, name
    OUT.mkdir(exist_ok=True)
    record = {}
    for f in json.loads(RECORD.read_text())['files']:
        url = f['content_details']['download_url']
        path = OUT / f['filename']
        if not path.exists() or path.stat().st_size != f['size']:
            subprocess.run(['curl', '-sS', '-L', '--retry', '3', '-m', '600', '-o', str(path), url], check=True)
        data = path.read_bytes()
        assert len(data) == f['size'], (f['filename'], len(data), f['size'])
        record[f['filename']] = {'url': url, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    FILES.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))
if __name__ == '__main__':
    main()
