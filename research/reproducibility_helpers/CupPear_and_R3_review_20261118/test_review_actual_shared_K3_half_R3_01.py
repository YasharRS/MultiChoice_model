"""Synthetic/manual-arithmetic tests only; never inspect a running native bank."""
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
import unittest
from unittest.mock import patch

SOURCE=Path(__file__).with_name('review_actual_shared_K3_half_R3_01.py')
spec=importlib.util.spec_from_file_location('_prepared_half_R3_independent',SOURCE)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture():
    metadata={};cells=[];rows=[];bins=(.68,.74,.80,.86,.92)
    for n,noise in enumerate(bins):
        for label in range(3):
            response=[.25]*3;response[label]=.5
            cells.append(dict(noise_level=noise,label=label,choice=response+[0.,0.],DT=.7))
            others=[c for c in range(3) if c!=label]
            for j in range(36):
                i=(n*3+label)*36+j;metadata[str(i)]=[f'source-{i}',noise,label]
                for rep in range(3):
                    rows.append(dict(index=i,repeat=rep,native_seed=2026110201+rep,slot=i%20,
                        source_id=f'source-{i}',label=label,noise_level=noise,
                        choice=label if j<18 else others[(j-18)//9],tie=False,timeout=False,
                        L_s=.7-m.OFFSET,total_neurons=3000,geometry_sha256='g',native_protocol_sha256='p'))
    target=dict(cells=cells,margins=dict(accuracy=.1,DT=.1),image_metadata=metadata)
    plan=dict(repeats=[dict(seed=2026110201+r,batches=[[dict(index=i) for i in range(b*20,(b+1)*20)] for b in range(27)]) for r in range(3)])
    identity=dict(geometry=dict(geometry_sha256='g'),native_protocol=dict(protocol_sha256='p'))
    return target,rows,identity,plan


class PreparedReviewerTests(unittest.TestCase):
    def test_perfect_response_mean_and_DT_have_zero_cost(self):
        target,rows,_,_=fixture();score=m.manual_score(target,rows,m.OFFSET)
        self.assertAlmostEqual(score['J'],0.,places=12)
        self.assertTrue(all(abs(x)<1e-12 for x in score['metrics'].values()))

    def test_ties_timeouts_retained_as_different_response_categories(self):
        target,rows,_,_=fixture();subset=[r for r in rows if r['repeat']==0]
        # Replace two originally correct choices from one of the fifteen cells.
        for record,kind in ((subset[0],'tie'),(subset[1],'timeout')):
            record['choice']=-1;record[kind]=True;record['L_s']=None
        score=m.manual_score(target,subset,m.OFFSET)
        self.assertAlmostEqual(score['metrics']['tie_fraction'],1/540)
        self.assertAlmostEqual(score['metrics']['timeout_fraction'],1/540)
        self.assertAlmostEqual(score['metrics']['accuracy_mae'],2/36/15)
        self.assertGreater(score['metrics']['choice_jsd'],0)
        self.assertAlmostEqual(score['metrics']['DT_mean_mae_s'],0)

    def test_bias_is_not_hidden_by_true_class_accuracy(self):
        target,rows,_,_=fixture()
        for row in rows:row['choice']=0
        score=m.manual_score(target,rows,m.OFFSET)
        self.assertAlmostEqual(score['metrics']['max_response_bias'],2/3)
        self.assertAlmostEqual(score['metrics']['accuracy_mae'],.5)
        self.assertAlmostEqual(score['J'],5.)

    def test_missing_decisions_cannot_form_a_valid_time_score(self):
        target,rows,_,_=fixture()
        for row in rows:
            if row['noise_level']==.68 and row['label']==0:
                row.update(choice=-1,tie=False,timeout=True,L_s=None)
        with self.assertRaises(AssertionError):m.manual_score(target,rows,m.OFFSET)

    def test_full_540_times_three_stream_contract(self):
        target,rows,identity,plan=fixture()
        streams=m.validate_rows(rows,target,identity,plan)
        self.assertEqual(len(streams),1620)
        for change in ('missing','duplicate','wrong_seed','wrong_slot','wrong_label','fourth_repeat'):
            part=deepcopy(rows)
            if change=='missing':part.pop()
            elif change=='duplicate':part[-1]=deepcopy(part[0])
            elif change=='wrong_seed':part[-1]['native_seed']=2026110201
            elif change=='wrong_slot':part[-1]['slot']=99
            elif change=='wrong_label':part[-1]['label']=0
            else:part.append(dict(part[0],repeat=3,native_seed=2026110204))
            with self.subTest(change=change),self.assertRaises(AssertionError):
                m.validate_rows(part,target,identity,plan)

    def test_paired_SEM_prevents_ambiguous_mean_only_promotion(self):
        reference=[dict(repeat=r,kind='reference') for r in range(3)]
        candidate=[dict(repeat=r,kind='candidate') for r in range(3)]
        def score(target,rows,offset):
            delta=(-.1,-.1,.05)
            value=2. if rows[0]['kind']=='reference' else 2.+sum(delta[r['repeat']] for r in rows)/len(rows)
            return dict(J=value,metrics={g:0. for g in m.GUARDS})
        with patch.object(m,'manual_score',score):result=m.pair({},candidate,reference)
        self.assertTrue(result['aggregate_and_paired_J_improve'])
        self.assertTrue(result['all_five_guards_qualified'])
        self.assertFalse(result['descriptive_mean_plus_one_SEM_screen_resolved'])
        self.assertFalse(result['bridge_stage_qualified'])

    def test_dual_reference_rule_needs_both_not_best_one(self):
        target,rows,_,_=fixture();same=m.pair(target,rows,rows)
        self.assertFalse(same['bridge_stage_qualified'])
        self.assertEqual(same['paired_J']['SEM'],0.)
        self.assertEqual(same['aggregate_J_delta'],0.)

    def test_all_predeclared_source_and_input_pins_match(self):
        for path,digest in m.PINNED.items():
            with self.subTest(path=path):self.assertEqual(m.pin(path)['sha256'],digest)


if __name__=='__main__':unittest.main(verbosity=2)
