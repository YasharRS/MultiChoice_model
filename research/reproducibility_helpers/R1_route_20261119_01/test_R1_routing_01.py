"""A provisional R1 improvement requests replication, never final acceptance."""
import unittest
from tools.route_registered_sensitivity_R1 import decision,GUARDS


class ConfirmationRouting(unittest.TestCase):
    def test_improving_with_unresolved_bias_is_confirmed_not_accepted(self):
        guards=dict.fromkeys(GUARDS,0.);guards['max_response_bias']=.002
        result=decision(1.3,1.2,guards)
        self.assertEqual(result['action'],'prepare_paired_R3_confirmation')
        self.assertEqual(result['unresolved_point_guards'],['max_response_bias'])
        self.assertFalse(result['accepted']);self.assertFalse(result['scientific_promotion_allowed'])

    def test_even_within_HH_R1_is_never_a_final_model(self):
        result=decision(1.3,.9,dict.fromkeys(GUARDS,-.001))
        self.assertTrue(result['actual_R3_required'])
        self.assertFalse(result['final_R10_nomination_allowed'])
        self.assertFalse(result['neural_uncertainty_estimated_from_R1'])

    def test_negative_or_unchanged_point_not_repeated(self):
        for candidate in (1.3,1.31,1.3-1e-7):
            result=decision(1.3,candidate,dict.fromkeys(GUARDS,0.))
            self.assertEqual(result['action'],'review_bottleneck_no_unchanged_R3')

    def test_unresolved_accuracy_is_visible_and_cannot_be_hidden(self):
        guards=dict.fromkeys(GUARDS,0.);guards['accuracy_mae']=.001
        result=decision(2.,1.5,guards)
        self.assertFalse(result['five_point_guard_flags']['accuracy_mae'])
        self.assertTrue(result['guard_uncertainty_review_required'])
        self.assertFalse(result['scientific_promotion_allowed'])

    def test_no_missing_nonfinite_or_boolean_guard_values(self):
        for guards in ({k:0. for k in GUARDS if k!='tie_fraction'},
                       dict.fromkeys(GUARDS,float('nan')),dict.fromkeys(GUARDS,False)):
            with self.assertRaises(ValueError):decision(1.3,1.2,guards)

    def test_no_nonfinite_negative_or_boolean_costs(self):
        for candidate in (float('inf'),float('nan'),-1.,True):
            with self.assertRaises(ValueError):decision(1.3,candidate,dict.fromkeys(GUARDS,0.))


if __name__=='__main__':unittest.main(verbosity=2)
