from pathlib import Path
from copy import deepcopy
import pytest
from behavioral.pilot.common import read
from behavioral.research.incumbent_wang_plan import make_plan,dispatch,DATA_PHASE
from bridge.incumbent_wang_capsule import EvidenceCapsule
from tools.incumbent_wang_source import derive
from tools.incumbent_wang_collector_source import derive as derive_collector

ROOT=Path(__file__).resolve().parents[1]


def actual():
    reg=read(ROOT/'research/INCUMBENT_WANG_REFINEMENT_20261103_v29.json')
    job=next(j for j in read(reg['source_of_transfer']['path'])['jobs'] if j['tasks']==['3class'])
    c=reg['human_capsule'];cap=EvidenceCapsule(Path(c['path']).parent,c['sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    own=job['native_plan']['coverage']['candidate_owners'][job['native_plan']['candidates'][0]['id']][0]
    return make_plan(cap,job['native_plan']['reference_candidate'],reg['comparison'],own,reg['native_image_indices']),job


def test_two_arm_actual_R3_input_streams_and_old_anchor():
    plan,original=actual();assert plan['human_supervised_connector'] is True
    assert plan['coverage']['native_data_paths']==810 and plan['batches'][:3]==original['native_plan']['batches'][:3]
    actual_streams={}
    for b in plan['batches']:
        if b['phase']!=DATA_PHASE:continue
        name=b['setting']['id'];streams=actual_streams.setdefault(name,set())
        for s,item in enumerate(b['items']):
            if item is not None:streams.add((item['index'],item['repeat'],s))
    left,right=actual_streams.values();assert left==right and len(left)==405
    allocation=dispatch(plan);a,b=map(set,allocation['batches_by_gpu'].values())
    assert not a&b and a|b==set(range(len(plan['batches'])))


def test_supervised_scope_and_neuronal_function_preservation():
    for kind in ('gpu','validation'):
        assert derive((ROOT/f'behavioral/research/native_critic_wang_{kind}.py').read_bytes())==(ROOT/f'behavioral/research/incumbent_wang_{kind}.py').read_bytes()
    assert derive_collector(ROOT)==(ROOT/'tools/collect_incumbent_wang.py').read_bytes()
    plan,_=actual();bad=deepcopy(plan);bad['human_supervised_connector']=False
    # Preserve the normal plan fingerprint gate rather than blessing a forged
    # source scope through the generic visual-only input interface.
    with pytest.raises(ValueError):dispatch(bad)


def test_assembled_one_job_stage_rejects_false_visual_only_declaration():
    from tools.run_incumbent_wang_stage import check_preflight
    from tools.verify_incumbent_wang_submission import stage_jobs
    run='20261031t201300z-incumbent-wang-20261103t103824z'
    path=ROOT/'dist/kaggle_parallel_vision'/run/'jobs_manifest.json'
    manifest=check_preflight(path,ROOT.parent/'work/kaggle_parallel_vision'/run)
    assert len(manifest['jobs'])==1
    forged=deepcopy(manifest);forged['jobs'][0]['human_supervised_connector']=False
    with pytest.raises(ValueError):stage_jobs(forged)
