"""Ensure confidence categories use reports, not misleading binned means."""
import unittest
from unittest.mock import patch
import numpy as np
from tools import compare_incumbent_ordinal_transfer as compare


class OrdinalHeldComparisonGuards(unittest.TestCase):
    def test_category_distribution_preserves_high_low_mixture(self):
        # Mean50 is medium, while neither actual report was medium.
        p=compare.bin_distribution([0,100],[.5,.5],3)
        np.testing.assert_array_equal(p,[.5,0,.5])
        self.assertNotEqual(int(np.argmax(p)),1)

    def test_fixed_boundaries_and_final100(self):
        np.testing.assert_allclose(compare.bin_distribution([0,100/3,200/3,100],[1,1,1,1],3),[.25,.25,.5])
        np.testing.assert_allclose(compare.bin_distribution([0,20,40,60,80,100],[1]*6,5),[1/6,1/6,1/6,1/6,2/6])
        with self.assertRaises(ValueError):compare.bin_distribution([np.nan],[1],3)

    def test_held_access_needs_exact_verified_TRAIN_and_roles(self):
        ledger=dict(registration={'path':'reg','sha256':'reg'},training_signature='train')
        reg=dict(primary='ordinal3',secondary=['ordinal5'])
        proof=dict(status='verified',producer={'path':'train','sha256':'sealed'},registration=ledger['registration'],
            original_held_outcomes_read=False,held_scoring_performed=False,inner_selection={'winner':'ordinal3'},
            original_TRAIN_signature='train',models={n:{'status':'verified'} for n in ['ordinal3','ordinal5']})
        with patch.object(compare,'bind',return_value=proof['producer']):
            compare.verified_TRAIN(proof,ledger,reg)
            proof['models']['ordinal5']['status']='invalid'
            with self.assertRaises(ValueError):compare.verified_TRAIN(proof,ledger,reg)
            proof['models']['ordinal5']['status']='verified';reg['primary']='ordinal5'
            with self.assertRaises(ValueError):compare.verified_TRAIN(proof,ledger,reg)


if __name__=='__main__':unittest.main()
