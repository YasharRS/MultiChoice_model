from pathlib import Path
from types import SimpleNamespace
import hashlib
import numpy as np
import pytest
from PIL import Image

from vision.frozen_case_cache import source_shard,tasks_rows,training_input,bind_input
from vision.research_training import Inputs
from tools.build_frozen_case_cache import execution


def test_sharding_preserves_every_noise_variant_and_every_original_row_index():
    canonical=[dict(source_id=f'{c}/{i}',label=c) for c in range(3) for i in range(6)]
    manifests={split:[SimpleNamespace(source_id=f'{c}/test{i}',label=c,noise_level=noise)
                     for c in range(3) for i in range(2) for noise in levels]
               for split,levels in [('test_clean',[0.]),('test_noisy',[.68,.74,.8,.86,.92])]}
    rows=tasks_rows(canonical,manifests)
    parts=[[r for r in rows if source_shard(r['source_id'],2)==s] for s in range(2)]
    identities=lambda rs:{(r['split'],r['row_index']) for r in rs}
    assert identities(parts[0]).isdisjoint(identities(parts[1]))
    assert identities(parts[0])|identities(parts[1])==identities(rows)
    for part in parts:
        for source in {r['source_id'] for r in part}:
            assert [r for r in rows if r['source_id']==source]==[r for r in part if r['source_id']==source]
    assert len(rows)==18*6+6+30


def test_explicit_cache_pixels_reproduce_the_training_recipe_without_path_seed_dependence(tmp_path):
    image=tmp_path/'image.png';mask=tmp_path/'mask.png'
    x=np.arange(8*8*3,dtype=np.uint8).reshape(8,8,3)
    Image.fromarray(x).save(image)
    m=np.zeros((8,8),dtype=np.uint8);m[1:7,1:7]=255;Image.fromarray(m).save(mask)
    row=dict(path=str(image),mask=str(mask),source_id='cow/source',label=0,original_manifest_path=str(image))
    transform=lambda im:np.asarray(im).copy()
    reference=Inputs('gray_background',42);reference.transform=transform
    for level in (0.,.68,.92):
        expected,_,_=reference(row,level,0)
        actual,audit=training_input(row,level,transform)
        np.testing.assert_array_equal(actual,expected)
        assert len(audit['encoded_sha256'])==64
        assert audit['selected_pixels']==int(36*level)
        assert not audit['legacy_absolute_path_seed']


def test_checkpoint_binding_uses_complete_hash_instead_of_first_matching_filename(tmp_path):
    wrong=tmp_path/'wrong';right=tmp_path/'right';wrong.mkdir();right.mkdir()
    (wrong/'best.net').write_bytes(b'wrong');(right/'best.net').write_bytes(b'exact')
    digest=hashlib.sha256(b'exact').hexdigest()
    assert bind_input(tmp_path,'best.net',digest)==right/'best.net'
    with pytest.raises(ValueError):bind_input(tmp_path,'best.net','f'*64)


def test_extraction_notebook_runs_the_cache_in_a_subprocess_and_labels_it_without_training():
    source=execution()
    assert 'from vision.frozen_case_cache import run' in source
    assert 'VISION_CACHE ' in source and "out/'feature_cache/progress.json'" in source
    assert 'feature_result=result' in source and 'from vision.balanced_retraining import' not in source
    assert 'os.killpg(process.pid' in source


def test_dashboard_does_not_call_four_class_training_three_class_or_cache_learning(tmp_path):
    from datetime import datetime,timezone
    from tools.watch_research import enrich
    job=dict(job='cache',kernel_slug='owner/cache',tasks=['4class'],plasticity_variant='multiwinner_class_modulated')
    entry=dict(job=job,state_path=tmp_path/'deployment.json')
    row=enrich(dict(status='RUNNING',lines=[]),entry,datetime.now(timezone.utc))
    assert row['role'].startswith('4class k8')
    job.pop('plasticity_variant');job['stage']='research_frozen_case_cache'
    row=enrich(dict(status='RUNNING',lines=['VISION_CACHE {"phase":"frozen_case_extraction","done":17,"total":48,"snn_training":false}']),entry,datetime.now(timezone.utc))
    assert row['role'].startswith('4class frozen') and 'no learning' in row['role']
    assert '17/48' in row['stage_line']
