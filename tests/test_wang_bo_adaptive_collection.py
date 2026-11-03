from pathlib import Path
from copy import deepcopy
import pytest
from behavioral.pilot.common import read
from behavioral.research.wang_bo_adaptive_plan import make_plan,physical_groups,DATA_PHASE,NATIVE_SEED
from behavioral.research.wang_bo_adaptive_validation import validate_rows
from behavioral.research.case_locked_readout import row_metadata
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def case():
    task='3class';g=read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json')['tasks'][task];b=g['capsule_manifest']
    cap=FrozenCaseEvidenceCapsule(Path(b['path']).parent,b['sha256'],task,g['identity']['checkpoint_sha256'])
    proposals=read(ROOT.parent/'work/pooled_human_fit_20261103_v29/Wang_BO_factored_ownTRAIN_GP_proposals_01/proposals.json')
    logical=[dict(context=x['context'],**{k:x['new_proposals'][0][k] for k in ('candidate','original_ownTRAIN_signature','pilot_TRAIN_signature')}) for x in proposals['proposals'] if x['task']==task]
    p=make_plan(cap,task,g['reference_candidate'],physical_groups(task,logical),0)
    policy=next(j for j in read(ROOT/'dist/kaggle_parallel_vision/20261031t201300z-wang-bo-init-20261103t005211z/jobs_manifest.json')['jobs'] if j['tasks']==[task])['decision_readout']
    rows=[]
    for batch in p['batches']:
        if batch['phase']!=DATA_PHASE:continue
        for slot,item in enumerate(batch['items']):
            if item is not None:rows.append(dict(item,**row_metadata(policy),threshold_hz=policy['threshold_hz'],readout_gate_fraction=policy['gate_fraction'],candidate=batch['setting']['id'],setting=batch['setting'],batch=batch['index'],slot=slot,phase=DATA_PHASE,native_seed=NATIVE_SEED,physical_native_path=dict(ref='unit/synthetic-metadata',version=1,batch=batch['index'],slot=slot,seed=NATIVE_SEED)))
    return p,policy,rows

def test_canonical_data_paths_are_only_counted_once(case):
    p,policy,rows=case;proof=validate_rows(rows,p,policy)
    assert proof['native_data_paths']==p['coverage']['native_data_paths']
    assert proof['native_repeats_per_image']==3

def test_logical_sharing_cannot_duplicate_physical_repetitions(case):
    p,policy,rows=case
    with pytest.raises(ValueError):validate_rows([*rows,deepcopy(rows[0])],p,policy)
