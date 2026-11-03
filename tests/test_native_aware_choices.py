import csv
import math

import numpy as np
import pytest

from tools.screen_native_aware_choices import own_rows, stream_map
from tools.review_native_aware_choices import response_counts, scalar_metrics
from tools.propose_wang_bo_contexts import metrics
from behavioral.research.pooled_observation import make_target
from tools.bounded_coupling_counter import slots_from_plan


def native_rows():
    return [dict(index=i, repeat=repeat, slot=repeat, source_id=f'source{i}', label=i % 3,
                 noise_level=.68, native_seed=12, choice=i % 3, tie=False, timeout=False)
            for i in range(3) for repeat in range(3)]


def test_pairing_requires_actual_repeats_and_slots():
    rows = native_rows()
    original = stream_map(rows, range(3))
    with pytest.raises(ValueError, match='complete actual R3'):
        stream_map(rows[:-1], range(3))
    with pytest.raises(ValueError, match='Duplicated'):
        stream_map(rows + [rows[0]], range(3))
    changed = [dict(r) for r in rows]
    changed[0]['native_seed'] += 1
    assert stream_map(changed, range(3)) != original
    changed[0]['slot'] = 20
    with pytest.raises(ValueError, match='slot'):
        stream_map(changed, range(3))


def test_ties_timeouts_are_disjoint_and_not_filled():
    rows = native_rows()
    rows[0].update(choice=-1, tie=True)
    rows[1].update(choice=-1, timeout=True)
    stream_map(rows, range(3))
    rows[0]['timeout'] = True
    with pytest.raises(ValueError, match='tie or timeout'):
        stream_map(rows, range(3))


def test_foreign_outcomes_are_not_interpreted(tmp_path):
    fields = ['task','source_id','decision_time_s','reaction_time_s','confidence_0_100',
              'noise_level','true_label_vision','choice_vision','valid_choice','valid_DT','valid_RT','valid_C']
    local = dict(zip(fields, ['3class','train','1','2','60','.68','0','0','True','True','True','True']))
    held = {name:'unparseable-held-outcome' for name in fields}
    held.update(task='3class', source_id='held')
    p = tmp_path/'trials.csv'
    def write(rows):
        with p.open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    write([local,held]); first=own_rows(p,{'train'})
    held['choice_vision']='another-invalid-value';write([local,held])
    assert own_rows(p,{'train'}) == first
    assert len(first) == 1 and first[0]['choice_vision'] == 0


def test_scalar_human_balancing_replays_existing_metric():
    humans=[];native=[]
    for ni,noise in enumerate((.68,.74,.8,.86,.92)):
        for label in range(3):
            for source in range(2):
                sid=f'{label}:{source}'
                for subject in range(3):
                    humans.append(dict(task='3class',source_id=sid,subject_id=str(subject),
                        noise_level=noise,true_label_vision=label,choice_vision=(label+subject+ni)%3,
                        valid_choice=True,decision_time_s=1.,reaction_time_s=2.,confidence_0_100=50.,
                        valid_DT=True,valid_RT=True,valid_C=True))
                for repeat in range(3):
                    native.append(dict(source_id=sid,noise_level=noise,label=label,
                        choice=-1 if repeat==2 else (label+ni)%3,tie=repeat==2,timeout=False,
                        L_s=.1,gap_hz=10.))
    target=make_target(humans,3,norms=dict(choice_jsd=1.,DT=1.,RT=1.,C=1.))
    fast=metrics(native,3,target.matrix)
    independent=scalar_metrics(response_counts(humans,True),response_counts(native,False))
    assert all(math.isfinite(v) for v in independent.values())
    for key in fast:
        np.testing.assert_allclose(independent[key],fast[key],atol=1e-12,rtol=0)


def test_counter_preserves_native_padding_and_repeat_slot_rotation():
    batches=[]
    for repeat,slot in enumerate((1,0,2)):
        items=[None]*20
        items[slot]=dict(index=7,repeat=repeat,expected_slot=slot)
        batches.append(dict(phase='bounded_coupling_TRAIN_paired_R3_images',items=items))
    plan=dict(coverage=dict(image_indices=[7]),batches=batches)
    ids,slots=slots_from_plan(plan)
    assert ids == [7] and slots.tolist() == [[1,0,2]]
    plan['batches'].append(batches[0])
    with pytest.raises(ValueError,match='Duplicate'):
        slots_from_plan(plan)
