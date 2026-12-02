import hashlib
import json
from collections import Counter
from pathlib import Path
B = Path(__file__).resolve().parents[1]
D = B / 'build/shadowspect/confirmation'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    units_path = D / 'units.jsonl'
    scores_path = D / 'prediction-scores.json'
    protocol_path = B / 'source/protocol-shadowspect-transfer.json'
    protocol = json.loads(protocol_path.read_text())
    frozen = json.loads(scores_path.read_text())['levels']['task_mapping']
    cells = {fam: Counter() for fam in ('completion', 'first_submission')}
    with units_path.open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            present = r['unit']['source_target_id'] is not None
            state = r['states']['task_mapping']
            cells[r['family']]['completion_present' if present else 'completion_absent', state] += 1
    by_family = {}
    for fam, c in cells.items():
        meets = c['completion_present', 'supported'] + c['completion_absent', 'unknown']
        total = sum(c.values())
        violated = sum((v for (_, s), v in c.items() if s == 'violated'))
        by_family[fam] = {'states': {side: {s: v for (p, s), v in sorted(c.items()) if p == side} for side in ('completion_present', 'completion_absent')}, 'units': total, 'units_meeting_stated_prediction': meets, 'hit_stated_prediction': meets == total, 'hit_frozen_rule_no_violation': violated == 0, 'frozen_program_hit': frozen['by_family'][fam]['hit']}
        assert by_family[fam]['hit_frozen_rule_no_violation'] == by_family[fam]['frozen_program_hit']
    report = {'purpose': 'post hoc unit-level check of the frozen task-mapping prediction; frozen scores unchanged', 'prediction': protocol['predictions']['levels']['task_mapping'], 'stated_rule': 'supported where the closing completion names a task, unknown otherwise, for every unit', 'frozen_rule': 'no violated unit in the family (score_shadowspect_predictions.py)', 'by_family': by_family, 'hit_stated_prediction': all((v['hit_stated_prediction'] for v in by_family.values())), 'hit_frozen_rule': all((v['hit_frozen_rule_no_violation'] for v in by_family.values())), 'frozen_program_hit': frozen['hit'], 'input_sha256': {str(p.relative_to(B)): sha(p) for p in (units_path, scores_path, protocol_path)}}
    dest = D / 'mapping-recheck.json'
    assert not dest.exists(), dest
    dest.write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=1))
if __name__ == '__main__':
    main()
