"""A full-data fit cannot silently use partial, reused or invented neural paths."""
import json
from pathlib import Path
import pytest
from behavioral.pilot.common import read,write,sha
from tools import fit_repeated_wang_humans as fitting
from decision.extended import ExtendedCircuit


def fixture(tmp_path,monkeypatch):
    human_root=tmp_path/'human';write(human_root/'cohort.json',dict(fixture=True))
    subjects=range(20);sources=[(f'{c}/{i}',c) for c in range(3) for i in range(36)]
    levels=(.68,.74,.8,.86,.92)
    human=[dict(subject_id=str(s),source_id=name,true_label_vision=label,noise_level=noise)
           for name,label in sources for noise in levels for s in subjects]
    monkeypatch.setattr(fitting,'load_rows',lambda *args:human)
    setting=dict(id='locked',circuit=ExtendedCircuit().to_dict())
    rows=[]
    for name,label in sources:
        for noise in (0.,*levels):
            for repeat in range(10):
                batch=len(rows);slot=repeat
                rows.append(dict(task='3class',source_id=name,label=label,noise_level=noise,repeat=repeat,
                    phase='full_repeated_evaluation',setting=setting,candidate='locked',threshold_hz=25.,
                    readout_gate_fraction=.75,slot=slot,expected_slot=slot,batch=batch,native_seed=20261031,
                    physical_native_path=dict(ref='owner/exact-v1',version=1,batch=batch,slot=slot,seed=20261031)))
    raw=tmp_path/'raw.jsonl';merged=tmp_path/'merged.jsonl'
    text=''.join(json.dumps(row,separators=(',',':'))+'\n' for row in rows)
    raw.write_text(text);merged.write_text(text)
    source=tmp_path/'native.json'
    write(source,dict(status='verified',jobs=[dict(task='3class',status='verified',ref='owner/exact-v1',version=1,
        full_repeated_coverage=dict(fixture=True),evaluation_lock_sha256='fixed-lock',endpoint_path=str(raw),endpoint_sha256=sha(raw))]))
    proof=tmp_path/'merged-proof.json'
    write(proof,dict(schema='robust_wang_full_repeated_bank_v1',status='verified',cohort_sha256=sha(human_root/'cohort.json'),
        evaluation_lock_sha256='fixed-lock',inputs=[dict(proof=str(source),sha256=sha(source),ref='owner/exact-v1',version=1)],
        jobs=[dict(task='3class',status='verified',endpoint_path=str(merged),endpoint_sha256=sha(merged),
            locked_candidate=setting,decision_readout=dict(threshold_hz=25.,gate_fraction=.75),
            full_repeated_coverage=dict(repetitions_per_image=10,clean_images=108,noisy_images=540,
                native_data_paths=6480,fresh_native_seed=20261031))]))
    return human_root,proof,merged,rows


def test_complete_full_native_data_is_required_for_all20_human_fit(tmp_path,monkeypatch):
    human,proof,_,_=fixture(tmp_path,monkeypatch)
    _,_,humans,native=fitting.checked_inputs(human,proof,'3class')
    assert len(humans)==10800 and len(native)==5400


@pytest.mark.parametrize('damage',['subset','missing_clean','duplicate_path','changed_class','old_seed','reused_slot','invented_source_row'])
def test_partial_or_inconsistent_paths_never_pass_full_data_acceptance(tmp_path,monkeypatch,damage):
    human,proof,merged,rows=fixture(tmp_path,monkeypatch);value=read(proof)
    if damage=='subset':value['schema']='robust_wang_subset_repeated_bank_v1'
    else:
        if damage=='missing_clean':rows=[r for r in rows if r['noise_level']>0]
        elif damage=='duplicate_path':rows[-1]=dict(rows[0])
        elif damage=='changed_class':rows[0]['label']=1
        elif damage=='old_seed':rows[0]['native_seed']=1729
        elif damage=='reused_slot':
            rows[1]['slot']=rows[1]['expected_slot']=rows[0]['slot'];rows[1]['physical_native_path']['slot']=rows[0]['slot']
        else:rows[0]['physical_native_path']['ref']='invented/never-ran'
        merged.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
        value['jobs'][0]['endpoint_sha256']=sha(merged)
    write(proof,value)
    with pytest.raises(ValueError):fitting.checked_inputs(human,proof,'3class')


def test_an_existing_fit_output_is_preserved_before_any_input_or_parameter_work(tmp_path):
    output=tmp_path/'keep-fit';write(output/'progress.json',dict(status='complete'))
    before=sha(output/'progress.json')
    with pytest.raises(FileExistsError):
        fitting.fit_task(tmp_path/'unused-human',tmp_path/'unused-bank','3class',output,tmp_path/'unused-benchmark')
    assert sha(output/'progress.json')==before
