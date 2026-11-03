from copy import deepcopy
import json
from pathlib import Path

import pytest
from behavioral.research.nmda_train_confirmation_plan import dispatch,image_partition
from behavioral.research.nmda_charge_image_plan import candidate as old_pilot_candidate
from tools.nmda_train_confirmation_source import worker_source,validation_source

ROOT=Path(__file__).resolve().parents[1]


def registered_jobs():
    design=json.loads((ROOT/'research/NMDA_FULL_TRAIN_CONFIRMATION_20261103_v29.json').read_text())
    manifests=list((ROOT/'dist/kaggle_parallel_vision').glob('*-nmda-fulltrain-*/jobs_manifest.json'))
    matched=[json.loads(p.read_text()) for p in manifests]
    return design,next(m for m in matched if {j['job'] for j in m['jobs']}==set(design['jobs']))['jobs']


def test_complement_preserves_all_sources_no_cached_or_held_paths():
    design,jobs=registered_jobs();counts={};images=set();sources_by_shard=[]
    for job in jobs:
        plan=job['native_plan'];dispatch(plan)
        current=set(plan['coverage']['image_indices']);assert not current & images
        assert not current & set(design['cached_pilot_image_indices'])
        images|=current
        source_ids={i['source_id'] for b in plan['batches'] for i in b['items']
                    if i is not None and b['phase'].endswith('_R3_images')}
        assert len(source_ids)==19
        assert not any(source_ids & s for s in sources_by_shard)
        sources_by_shard.append(source_ids)
        for b in plan['batches']:
            if not b['phase'].endswith('_R3_images'):continue
            for item in b['items']:
                if item is None:continue
                key=b['setting']['circuit']['tau_nmda_ms'],item['index'],item['repeat']
                assert key not in counts
                counts[key]=item['expected_slot']
    assert len(images)==285 and len(counts)==1710
    assert images | set(design['cached_pilot_image_indices'])==set(design['all_full_TRAIN_image_indices'])
    for i in images:
        assert {counts[100.,i,r] for r in range(3)}=={counts[75.,i,r] for r in range(3)}
        assert len({counts[100.,i,r] for r in range(3)})==3


def test_old_pilot_guards_are_not_relaxed_for_new_coverage():
    _,jobs=registered_jobs();base=jobs[0]['native_plan']['fixed_link_candidate']
    with pytest.raises(ValueError,match='missing matched visual reference'):
        old_pilot_candidate('3class',base,'100')
    plan=deepcopy(jobs[0]['native_plan'])
    plan['coverage']['image_indices'][0]=plan['coverage']['cached_pilot_image_indices'][0]
    with pytest.raises(ValueError):dispatch(plan)


def test_runtime_worker_and_independent_physical_checks_are_exact_derivations():
    assert (ROOT/'behavioral/research/nmda_train_confirmation_gpu.py').read_bytes()==worker_source(ROOT)
    assert (ROOT/'behavioral/research/nmda_train_confirmation_validation.py').read_bytes()==validation_source(ROOT)


def test_partial_source_noise_group_is_rejected():
    class Capsule:
        samples={'test_noisy':[]}
    c=Capsule()
    for label in range(3):
        for source in range(28):
            for noise in range(5):
                c.samples['test_noisy'].append(dict(label=label,source_id=f'{label}-{source}',noise_level=noise))
    full=list(range(420))
    cached=[i for i,r in enumerate(c.samples['test_noisy'])
            if int(r['source_id'].split('-')[1])<(10,9,8)[r['label']]]
    parts=image_partition(c,full,cached)
    assert list(map(len,parts))==[95,95,95]
    broken=deepcopy(c)
    # Same number of rows, but two source labels merge, breaking complete noise groups.
    for i in range(50,55):broken.samples['test_noisy'][i]['source_id']='0-11'
    with pytest.raises(ValueError):image_partition(broken,full,cached)
