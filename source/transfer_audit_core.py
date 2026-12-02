import math
from dataclasses import dataclass, field
STATES = ('supported', 'violated', 'unknown', 'not_applicable')

def result(state, reason, **witness):
    assert state in STATES
    return {'state': state, 'reason': reason, 'witness': witness}

def equality(left, right, *, evidence=(), applicable=True):
    if not applicable:
        return result('not_applicable', 'Property not claimed for this unit')
    if left is None or right is None or (not evidence):
        return result('unknown', 'Comparison or its source evidence is absent')
    return result('supported' if left == right else 'violated', 'Compare declared values against cited reference', observed=left, reference=right, evidence=list(evidence))

def availability(cutoff, latest_available, *, trace_complete):
    if cutoff is None or latest_available is None or (not trace_complete):
        return result('unknown', 'Boundary or feature provenance incomplete')
    return result('supported' if latest_available < cutoff else 'violated', 'Features must be available strictly before exclusive cutoff', cutoff=cutoff, latest_available=latest_available)

def prediction_timing(cutoff, outcome_position, *, intended_pre_outcome):
    if not intended_pre_outcome:
        return result('not_applicable', 'No pre-outcome prediction claim')
    if cutoff is None or outcome_position is None:
        return result('unknown', 'Boundary or observed outcome absent')
    return result('supported' if cutoff <= outcome_position else 'violated', 'Exclusive feature cutoff must not include the target event', cutoff=cutoff, outcome_position=outcome_position)

def missingness(declared_label, observed_outcome, *, source_observation_complete):
    if not source_observation_complete:
        return result('unknown', 'Outcome scan not complete over observed records')
    if observed_outcome is None:
        return result('supported' if declared_label is None else 'violated', 'Unobserved outcomes retain missing labels', declared_label=declared_label)
    if declared_label is None:
        return result('unknown', 'Observed outcome has no declared label')
    return result('supported', 'An observed outcome supports label presence')

def online_eligibility(declared, reference, witness_positions, cutoff, *, evidence):
    if declared is None or reference is None or cutoff is None or (not evidence):
        return result('unknown', 'Prefix eligibility not identified from evidence')
    if witness_positions is None:
        return result('unknown', 'Eligibility evidence positions absent')
    late = [p for p in witness_positions if p >= cutoff]
    if late:
        return result('violated', 'Eligibility depends on unavailable observations', cutoff=cutoff, unavailable_positions=late)
    return equality(declared, reference, evidence=evidence)

def group_isolation(training, evaluation, *, identity_scope):
    if not identity_scope:
        return result('unknown', 'Grouping identity scope not specified')
    shared = set(training) & set(evaluation)
    return result('violated' if shared else 'supported', 'Compare identities within declared scope', scope=identity_scope, shared_count=len(shared))

def audit(unit, mode='full'):
    assert mode in ('generic', 'boundary', 'full')
    checks = {}
    required = ['unit_id', 'target_id', 'window', 'label', 'cutoff']
    absent = [k for k in required if k not in unit]
    checks['schema'] = result('violated' if absent else 'supported', 'Required keys are present', missing_keys=absent)
    if mode == 'generic':
        return checks
    checks['feature_availability'] = availability(unit.get('cutoff'), unit.get('feature_latest_available'), trace_complete=unit.get('feature_trace_complete', False))
    checks['pre_outcome_timing'] = prediction_timing(unit.get('cutoff'), unit.get('outcome_position'), intended_pre_outcome=unit.get('intended_pre_outcome', True))
    if mode == 'boundary':
        return checks
    checks['target_agreement'] = equality(unit.get('candidate_label'), unit.get('reference_label'), evidence=unit.get('target_evidence', ()))
    checks['missingness'] = missingness(unit.get('label'), unit.get('outcome_position'), source_observation_complete=unit.get('outcome_scan_complete', False))
    checks['task_mapping'] = equality(unit.get('target_id'), unit.get('source_target_id'), evidence=unit.get('mapping_evidence', ()))
    checks['online_eligibility'] = online_eligibility(unit.get('eligible_at_boundary'), unit.get('reference_eligibility'), unit.get('eligibility_positions'), unit.get('cutoff'), evidence=unit.get('eligibility_evidence', ()))
    checks['deployment_version'] = equality(unit.get('deployed_revision'), unit.get('reference_revision'), evidence=unit.get('version_evidence', ()))
    return checks

def verdict_stratum(checks):
    states = {x['state'] for x in checks.values()}
    if 'violated' in states:
        return 'violation'
    if 'unknown' in states:
        return 'unknown'
    return 'supported'

@dataclass
class PrefixAccumulator:
    categories: tuple
    counts: list = field(init=False)
    n: int = 0
    levels: set = field(default_factory=set)
    last_level: float = -1

    def __post_init__(self):
        assert len(set(self.categories)) == len(self.categories)
        self._indices = {v: i for i, v in enumerate(self.categories)}
        self.counts = [0] * (len(self.categories) + 1)

    def observe(self, event, level, position):
        if position != self.n:
            raise ValueError('Observations must have contiguous local positions')
        self.counts[self._indices.get(event, len(self.categories))] += 1
        self.n += 1
        if isinstance(level, (int, float)) and (not isinstance(level, bool)):
            if not math.isfinite(level):
                raise ValueError('Nonfinite level')
            self.levels.add(level)
            self.last_level = level

    def snapshot(self):
        return tuple([math.log1p(v) for v in self.counts] + [math.log1p(self.n), math.log1p(len(self.levels)), self.last_level])

    @property
    def latest_available(self):
        return self.n - 1
