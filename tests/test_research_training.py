from types import SimpleNamespace
import numpy as np
from PIL import Image
from vision import research_training as rt

def test_clean_decimal_suffix_maps_to_original_mask_and_train_png(tmp_path,monkeypatch):
    stem='pear1-022-000';mask=tmp_path/'maps/maps/7/1/maps'/(stem+'-map.png');mask.parent.mkdir(parents=True)
    source=tmp_path/'4-class/4-class/train/pear'/(stem+'-0.00.jpg');source.parent.mkdir(parents=True)
    original=tmp_path/'4-class/4-class/train_noisy/pear'/(stem+'.png');original.parent.mkdir(parents=True)
    Image.fromarray(np.full((8,8),255,dtype=np.uint8)).save(mask)
    Image.fromarray(np.full((8,8,3),200,dtype=np.uint8)).save(source)
    Image.fromarray(np.full((8,8,3),210,dtype=np.uint8)).save(original)
    item=SimpleNamespace(source_id='pear/'+stem,class_name='pear',path=str(source),label=3)
    monkeypatch.setattr(rt,'task_manifests',lambda *a:{'train_clean':[item]})
    row=rt.training_sources(tmp_path,SimpleNamespace(data_subdir='4-class/4-class'))[0]
    assert row['mask']==str(mask) and row['path']==str(original)
    assert row['original_manifest_path']==str(source)

def test_source_fold_and_probe_never_include_validation_sources():
    rows=[dict(source_id=f'{c}-{i}',label=c) for c in range(3) for i in range(10)]
    fit,validation=rt.split_sources(rows,3,0);probe=rt.balanced_subset(fit,3,3,0)
    assert len(fit)==24 and len(validation)==6
    assert not {r['source_id'] for r in fit}&{r['source_id'] for r in validation}
    assert {r['source_id'] for r in probe}<={r['source_id'] for r in fit}

def test_complete_corruption_encodes_no_artificial_spike_frame(tmp_path):
    source=tmp_path/'source.png';mask=tmp_path/'mask.png'
    Image.fromarray(np.full((256,256,3),220,dtype=np.uint8)).save(source)
    m=np.zeros((256,256),dtype=np.uint8);m[30:220,30:220]=255;Image.fromarray(m).save(mask)
    row=dict(source_id='cow/cow1',label=0,path=str(source),mask=str(mask),original_manifest_path=str(source))
    loader=rt.Inputs('gray_background',42);spikes,label,audit=loader(row,1.)
    assert spikes.shape==(30,2,262,262) and not spikes.any() and label==0
    assert audit['selected_pixels']==int((m>0).sum())
