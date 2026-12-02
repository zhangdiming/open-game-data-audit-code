import copy
import unittest
from transfer_audit_core import audit, PrefixAccumulator, group_isolation

class CoreMechanisms(unittest.TestCase):

    def setUp(self):
        self.unit = dict(unit_id='unit', target_id='task', window='prefix', label=1, cutoff=5, feature_latest_available=4, feature_trace_complete=True, outcome_position=8, intended_pre_outcome=True, candidate_label=1, reference_label=1, target_evidence=['source:outcome'], outcome_scan_complete=True, source_target_id='task', mapping_evidence=['source:mapping'], eligible_at_boundary=True, reference_eligibility=True, eligibility_positions=[2], eligibility_evidence=['source:branch'], deployed_revision='r', reference_revision='r', version_evidence=['source:deployment'])

    def test_supported_and_localized_faults(self):
        self.assertTrue(all((r['state'] == 'supported' for r in audit(self.unit).values())))
        for key, value, check in [('feature_latest_available', 5, 'feature_availability'), ('cutoff', 9, 'pre_outcome_timing'), ('candidate_label', 0, 'target_agreement'), ('source_target_id', 'different', 'task_mapping'), ('eligibility_positions', [6], 'online_eligibility')]:
            u = copy.deepcopy(self.unit)
            u[key] = value
            self.assertEqual(audit(u)[check]['state'], 'violated')

    def test_missing_is_not_failure_and_unknown_is_not_supported(self):
        u = copy.deepcopy(self.unit)
        u.update(label=0, outcome_position=None)
        self.assertEqual(audit(u)['missingness']['state'], 'violated')
        u['label'] = None
        self.assertEqual(audit(u)['missingness']['state'], 'supported')
        self.assertEqual(audit(u)['pre_outcome_timing']['state'], 'unknown')
        u['deployed_revision'] = None
        self.assertEqual(audit(u)['deployment_version']['state'], 'unknown')

    def test_delayed_payload_and_equal_boundary(self):
        u = copy.deepcopy(self.unit)
        u['feature_latest_available'] = 6
        self.assertEqual(audit(u)['feature_availability']['state'], 'violated')
        u.update(cutoff=8, feature_latest_available=7)
        self.assertEqual(audit(u)['pre_outcome_timing']['state'], 'supported')

    def test_suffix_and_ablation(self):
        a = PrefixAccumulator(('action', 'feedback'))
        for i, e in enumerate(['action', 'action', 'other']):
            a.observe(e, 1, i)
        snap = a.snapshot()
        self.assertEqual(a.latest_available, 2)
        b = copy.deepcopy(a)
        for i, e in enumerate(['feedback', 'other'], 3):
            b.observe(e, 2, i)
        self.assertEqual(a.snapshot(), snap)
        self.assertNotEqual(b.snapshot(), snap)
        u = copy.deepcopy(self.unit)
        u['candidate_label'] = 0
        self.assertNotIn('target_agreement', audit(u, 'boundary'))
        self.assertEqual(audit(u)['target_agreement']['state'], 'violated')
        self.assertEqual(group_isolation(['a'], ['a'], identity_scope='session')['state'], 'violated')
if __name__ == '__main__':
    unittest.main()
