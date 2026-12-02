import json
from pathlib import Path
import shadowspect_transfer_adapter as adapter
B = Path(__file__).resolve().parents[1]
frozen = adapter.parse_correct

def parse_either(x):
    if x is not None and str(x).strip().startswith('[') and str(x).strip().endswith(']'):
        x = str(x).strip()[1:-1]
    return frozen(x)

def main():
    adapter.parse_correct = parse_either
    sel = json.loads(adapter.PROTOCOL.read_text())['release_selection']
    adapter.run('confirmation-posthoc-encoding', sel['confirmation_months'], 'development')
    a = json.loads((B / 'build/shadowspect/confirmation-posthoc-encoding/audit.json').read_text())
    seg = a['task_metrics']['segments']
    out = {'label': 'post hoc sensitivity after confirmation scoring; not a prediction test', 'checks': seg['checks'], 'checks_unparsed': seg.get('checks_unparsed', 0), 'checks_mixed': seg['checks_mixed'], 'first_check_incorrect_then_complete': seg['first_check_incorrect_then_complete'], 'first_submission_missingness': a['core_states']['first_submission']['missingness'], 'documentation_reference_target_agreement': a['documentation_reference_target_agreement']}
    (B / 'build/shadowspect/confirmation-posthoc-encoding/summary.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out))
if __name__ == '__main__':
    main()
