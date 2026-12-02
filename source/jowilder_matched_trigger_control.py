import datetime
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
B = Path(__file__).resolve().parents[1]
JO = B / 'build/transfer-validation/jowilder/202401'
OUT = B / 'build/discovery-comparison'
SAVED = OUT if (OUT / 'results.json').exists() else B / 'results/build/discovery-comparison'
THRESHOLD = 0.8

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def folded_auroc(y, x):
    if y.nunique() != 2 or np.std(x) == 0:
        return None
    a = roc_auc_score(y, x)
    return round(max(a, 1 - a), 6)

def main():
    inputs = [JO / 'prefix-features.csv', JO / 'checkpoint-features.csv', JO / 'targets.csv', SAVED / 'results.json', SAVED / 'alert-localization.json']
    prefix = pd.read_csv(inputs[0])
    checkpoint = pd.read_csv(inputs[1])
    assert prefix[['session_key', 'question', 'y']].equals(checkpoint[['session_key', 'question', 'y']])
    targets = pd.read_csv(inputs[2], low_memory=False).set_index(['session_key', 'question'])
    timing = targets.loc[pd.MultiIndex.from_frame(prefix[['session_key', 'question']])]
    change = timing.checkpoint_position.to_numpy() + 1 > timing.trigger_position.to_numpy()
    features = prefix.columns[3:].tolist()
    assert features == checkpoint.columns[3:].tolist()
    capped = checkpoint.copy()
    capped[features] = np.where(change[:, None], prefix[features].to_numpy(float), checkpoint[features].to_numpy(float))
    flags = json.loads(inputs[3].read_text())['workflows']['jowilder']['W3a']['flags_development'][str(0.7)]
    unpaired = json.loads(inputs[4].read_text())['jowilder']['W3a_trigger_window_control_202401']
    pairs, units = ([], {})
    for r in flags:
        q, f = (r['target'], r['feature'])
        keep = ((checkpoint.question.astype(str) == q) & checkpoint.y.notna() & checkpoint[f].notna() & capped[f].notna()).to_numpy()
        y = checkpoint.y[keep]
        units[q] = {'units': int(keep.sum()), 'windows_shortened_by_cap': int((keep & change).sum()), 'windows_unchanged_by_cap': int((keep & ~change).sum()), 'sessions': int(checkpoint.session_key[keep].nunique())}
        pairs.append({'target': q, 'feature': f, 'checkpoint': folded_auroc(y, checkpoint[f][keep].to_numpy(float)), 'capped_at_trigger': folded_auroc(y, capped[f][keep].to_numpy(float)), 'unpaired_trigger_table': unpaired[f'q{q}:{f}']['trigger']})
    above = [p for p in pairs if p['checkpoint'] is not None and p['checkpoint'] >= THRESHOLD]
    report = {'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), 'purpose': 'paired version of the trigger-window control; same units, labels, features and missing rule', 'window_rule': 'capped window = trigger window where checkpoint_position + 1 > trigger_position, else checkpoint window', 'threshold': THRESHOLD, 'sklearn': sklearn.__version__, 'units_by_target': units, 'units_total': sum((v['units'] for v in units.values())), 'pairs': pairs, 'pairs_at_or_above_threshold_on_checkpoint': len(above), 'max_capped_among_those': max((p['capped_at_trigger'] for p in above)), 'all_fall_below_threshold': all((p['capped_at_trigger'] < THRESHOLD for p in above)), 'input_sha256': {str(p.relative_to(B)): sha(p) for p in inputs}, 'script_sha256': sha(__file__)}
    dest = OUT / 'matched-trigger-control.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    assert not dest.exists(), dest
    dest.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=1))
if __name__ == '__main__':
    main()
