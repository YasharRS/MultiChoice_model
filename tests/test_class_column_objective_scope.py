"""Scope checks for native R3 endpoints; no real human outcomes or fits."""
from copy import deepcopy
import pytest
from tools.fit_class_column_native import check_rows, paired_streams


def pilot():
    samples=[]
    for label in range(3):
        for source in range(10):
            for noise in (.68,.74,.80,.86,.92):
                samples.append(dict(index=len(samples),source_id=f'{label}/{source}',
                    label=label,noise_level=noise,inner_source_block=source%5))
    rows=[]
    for repeat in range(3):
        for sample in samples:
            i=sample['index']; slot=i%20; seed=1729+repeat
            rows.append(dict(sample,repeat=repeat,slot=slot,native_seed=seed,
                phase='goal35_class_column_actual_pilot_image_paths',choice=sample['label'],
                tie=False,timeout=False,L_s=.5,gap_hz=2.,
                physical_native_path=dict(ref=f'test/repeat{repeat}',version=1,
                    batch=i//20,slot=slot,seed=seed)))
    return dict(rows=samples),rows


def test_real_r3_is_not_replaced_by_duplicate_or_missing_repeat():
    selection,rows=pilot()
    assert len(check_rows(rows,selection))==450
    bad=deepcopy(rows);bad[-1]=deepcopy(bad[0])
    with pytest.raises(ValueError,match='Duplicate image/repeat'):
        check_rows(bad,selection)
    with pytest.raises(ValueError,match='450|R3'):
        check_rows(rows[:-1],selection)


def test_image_noise_and_physical_slot_alignment_cannot_drift():
    selection,rows=pilot();bad=deepcopy(rows);bad[0]['noise_level']=.92
    with pytest.raises(ValueError,match='alignment'):
        check_rows(bad,selection)
    bad=deepcopy(rows);bad[0]['physical_native_path']['slot']=19
    with pytest.raises(ValueError,match='physical path'):
        check_rows(bad,selection)


def test_pairing_uses_real_stream_not_candidate_batch_number():
    _,rows=pilot();other=deepcopy(rows)
    for row in other: row['physical_native_path']['batch']+=100
    assert paired_streams(rows)==paired_streams(other)
    other[0]['native_seed']+=1
    assert paired_streams(rows)!=paired_streams(other)


def test_missing_decision_cannot_be_given_fabricated_choice():
    selection,rows=pilot();bad=deepcopy(rows)
    bad[0].update(timeout=True,choice=0)
    with pytest.raises(ValueError,match='Unique decisions'):
        check_rows(bad,selection)
    bad[0].update(timeout=True,tie=False,choice=-1,L_s=None,gap_hz=None)
    assert len(check_rows(bad,selection))==450
