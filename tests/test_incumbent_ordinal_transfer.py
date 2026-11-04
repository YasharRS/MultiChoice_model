"""Protect the new continuation's TRAIN-only selection and cache eligibility."""
import copy
import unittest
from unittest.mock import patch
from tools import fit_incumbent_ordinal_transfer as transfer


class OrdinalTransferGuards(unittest.TestCase):
    def policy(self):
        return dict(task='4class',context='source_0',primary='ordinal3',secondary=['ordinal5'],levels=[3,5],
            original_TRAIN_signature=transfer.EXPECTED_TRAIN,attempt_seconds=120.,max_nfev=2000,
            original_held_outcomes_used=False,allow_held_scoring=False)

    def test_locked_family_and_no_held_permission(self):
        transfer.policy(self.policy())
        for key,value in [('primary','ordinal5'),('context','source_1'),('allow_held_scoring',True),
                ('original_held_outcomes_used',True),('attempt_seconds',121.),('original_TRAIN_signature','other')]:
            item=self.policy();item[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):transfer.policy(item)

    def cache(self):
        spec={'path':'ledger','sha256':'same'};registration={'path':'oldreg','sha256':'old'}
        ledger=dict(status='all_attempts_terminal',error=None,original_TRAIN_signature=transfer.EXPECTED_TRAIN,
            selected_by_ownTRAIN='ordinal3',registration=registration,folds=[dict(models={
                n:dict(status='valid',model={'path':n,'sha256':'frozen'}) for n in ['ordinal3','ordinal5']}) for _ in range(5)])
        review=dict(status='verified',producer=spec,registration=registration,selected_by_ownTRAIN='ordinal3',
            held_human_outcomes_read=False,attempts_replayed=60,checks=[{}]*25)
        values={'ledger':ledger,'review':review,'ordinal3':dict(status='converged',levels=3),'ordinal5':dict(status='converged',levels=5)}
        return spec,values

    def test_incomplete_or_outcome_exposed_cache_cannot_unlock_refit(self):
        spec,values=self.cache()
        def lookup(s):return values[s['path']]
        with patch.object(transfer,'bound',side_effect=lookup):
            transfer.verified_cache(spec,{'path':'review'})
            values['review']['held_human_outcomes_read']=True
            with self.assertRaises(ValueError):transfer.verified_cache(spec,{'path':'review'})
            values['review']['held_human_outcomes_read']=False
            values['ordinal5']['status']='invalid_no_converged_attempt'
            with self.assertRaises(ValueError):transfer.verified_cache(spec,{'path':'review'})

    def test_source0_winner_not_copied_from_incomplete_fold_cache(self):
        spec,values=self.cache();values['ledger']['folds'].pop()
        with patch.object(transfer,'bound',side_effect=lambda s:values[s['path']]):
            with self.assertRaises(ValueError):transfer.verified_cache(spec,{'path':'review'})


if __name__=='__main__':unittest.main()
