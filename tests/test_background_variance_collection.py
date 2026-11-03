"""New native scope/stream/argument proofs must reject plausible wrong runs."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import pytest
from behavioral.pilot.common import read,sha
from behavioral.research.background_variance_plan import DATA_PHASE
from behavioral.research.background_variance_validation import validate_rows,verify_background_arguments
from behavioral.research.case_locked_readout import row_metadata
from tools.collect_background_variance import controlled_coupling_scope

ROOT=Path(__file__).resolve().parents[1]
RUN='20261031t201300z-wang-bgvar-20261103t070842z'


def jobs():return read(ROOT/'dist/kaggle_parallel_vision'/RUN/'jobs_manifest.json')['jobs']


def test_all_six_have_visual_only_scope_not_old_mean_drive_or_human_head():
    for job in jobs():
        assert controlled_coupling_scope(job)['human_supervision_used'] is False
        bad=deepcopy(job);bad['human_supervised_connector']=True
        with pytest.raises(ValueError):controlled_coupling_scope(bad)
        bad=deepcopy(job);bad['current_background_variance_v29']=False
        with pytest.raises(ValueError):controlled_coupling_scope(bad)


def test_actual_R3_paths_omission_duplicate_and_slot_changes_are_rejected():
    job=jobs()[0];plan=job['native_plan'];policy=job['decision_readout'];rows=[]
    for b in plan['batches']:
        if b['phase']!=DATA_PHASE:continue
        for slot,item in enumerate(b['items']):
            if item is None:continue
            rows.append(dict(item,candidate=b['setting']['id'],setting=b['setting'],batch=b['index'],
                slot=slot,phase=DATA_PHASE,threshold_hz=policy['threshold_hz'],readout_gate_fraction=policy['gate_fraction'],
                native_seed=2026110201,**row_metadata(policy),
                physical_native_path=dict(ref=job['kernel_slug'],version=1,batch=b['index'],slot=slot,seed=2026110201)))
    assert validate_rows(rows,plan,policy)['native_data_paths']==plan['coverage']['native_data_paths']
    for bad in (rows[:-1],rows+[rows[0]]):
        with pytest.raises(ValueError):validate_rows(bad,plan,policy)
    bad=deepcopy(rows);bad[-1]['slot']=(bad[-1]['slot']+1)%20
    with pytest.raises(ValueError):validate_rows(bad,plan,policy)


def test_jump_and_rate_are_both_audited_and_wrong_mean_is_rejected(tmp_path):
    job=jobs()[0];setting=job['native_plan']['candidates'][0];k=job['n_choices'];eta=setting['background_variance']['eta']
    arrays={}
    for label,n,jump in [('background_e',1600,2.1/25),('background_i',400,1.62/20)]:
        base=np.where(np.arange(n)<k*240,2392.,2400.) if label=='background_e' else np.full(n,2400.)
        arrays[label+'_hz']=np.tile(base,20)/eta;arrays[label+'_jump']=np.full(n*20,jump*eta)
    path=tmp_path/'background_arguments.npz';np.savez_compressed(path,**arrays)
    class Inv:
        def get(self,name):return path
    class Config:n_choices=k
    verify_background_arguments(Inv(),'',Config(),setting,dict(actual_background_arguments_sha256=sha(path)))
    arrays['background_e_hz']*=eta
    np.savez_compressed(path,**arrays)
    with pytest.raises(ValueError):verify_background_arguments(Inv(),'',Config(),setting,dict(actual_background_arguments_sha256=sha(path)))
