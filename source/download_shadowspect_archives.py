import hashlib
import json
import time
import urllib.request
from pathlib import Path
B = Path(__file__).resolve().parents[1]
API = 'https://ogd-services.fielddaylab.wisc.edu/wsgi-bin/opengamedata/apis/files/app.wsgi/getGameFileInfoByMonth'

def fetch(url, timeout=120):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            error = e
            time.sleep(5 * (attempt + 1))
    raise error

def main():
    protocol = json.loads((B / 'source/protocol-shadowspect-transfer.json').read_text())
    freeze = json.loads((B / 'build/shadowspect/prediction-freeze.json').read_text())
    assert freeze['files']['source/protocol-shadowspect-transfer.json'] == hashlib.sha256((B / 'source/protocol-shadowspect-transfer.json').read_bytes()).hexdigest()
    months = protocol['release_selection']['development_months'] + protocol['release_selection']['confirmation_months']
    dest = B / 'cache/shadowspect-logs'
    dest.mkdir(parents=True, exist_ok=True)
    record = {}
    for month in months:
        info = json.loads(fetch(f'{API}?game_id=SHADOWSPECT&year={month[:4]}&month={month[4:]}'))
        val = json.loads(info['val'])
        url = val['raw_file']
        assert f'_{month}01_to_' in url, (month, url)
        path = dest / url.rsplit('/', 1)[1]
        if not path.exists():
            data = fetch(url, timeout=600)
            path.write_bytes(data)
        data = path.read_bytes()
        record[month] = {'url': url, 'file': str(path.relative_to(B)), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'exporter': url.rsplit('_', 2)[1]}
        print(month, record[month]['bytes'], flush=True)
    (B / 'build/shadowspect/archives.json').write_text(json.dumps(record, indent=2) + '\n')
if __name__ == '__main__':
    main()
