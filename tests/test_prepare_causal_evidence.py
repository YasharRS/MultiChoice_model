from pathlib import Path
import numpy as np
import pytest
from bridge.causal_calibration import CausalCalibratedEvidenceModel
from behavioral.pilot.common import read,write,sha
from tools.prepare_causal_evidence import selection,ROOT


def setup(parent,study):
    parent.mkdir();source=dict(status='prepared',human_data_included=False,test_training=False,tasks={})
    lock=dict(test_used_for_selection=False,human_outcomes_used=False,selection={})
    for k in (3,4):
        task=f'{k}class';classes=[f'c{i}' for i in range(k)]
        source['tasks'][task]=dict(classes=classes,cases={'reference-global-temporal':dict(mapping_sha256='base',threshold=2.)})
        lock['selection'][task]={'reference-global-temporal':dict(model_sha256='base')}
    write(parent/'visual_train_selection.json',lock);source['selection_sha256']=sha(parent/'visual_train_selection.json');write(parent/'manifest.json',source)
    for k in (3,4):
        task=f'{k}class';folder=study/task;folder.mkdir(parents=True);model_path=folder/'mapping.npz'
        model=CausalCalibratedEvidenceModel(tuple(source['tasks'][task]['classes']),'global_sum',False,
            np.zeros((k,400)),np.ones(400),np.ones(k),1.,dict(base_mapping_sha256='base',drive_mode='signed_integrated',class_rms_beta=.5,time_power=1.),1.)
        model.save(model_path)
        report=dict(status='complete',bank_sha256=sha(parent/'manifest.json'),uses_human_data=False,uses_test_features=False,uses_test_labels=False,snn_training=False,
            nominees=[dict(id='new',base_case='reference-global-temporal')],exports=[dict(id='new',path=str(model_path),sha256=sha(model_path),metadata_sha256=sha(model_path.with_suffix('.json')))])
        write(folder/'comparison.json',report)
        write(study/f'review_{task}/verification.json',dict(status='verified',source_sha256=sha(folder/'comparison.json'),
            code_sha256=sha(ROOT/'tools/review_causal_train_evidence.py'),exports=[dict(full_train_gain8_valid=True)],nominees=report['nominees']))


def test_selection_can_be_locked_with_all_test_features_and_labels_absent(tmp_path):
    parent=tmp_path/'parent';study=tmp_path/'study';setup(parent,study)
    locked=selection(study,parent)
    assert locked['test_used_for_selection'] is False and locked['human_outcomes_used'] is False
    assert locked['selection']['3class']['new']['time_power']==1.
    assert locked['selection']['4class']['new']['class_rms_beta']==.5


def test_any_declared_test_selection_or_unverified_mapper_blocks_preparation(tmp_path):
    parent=tmp_path/'parent';study=tmp_path/'study';setup(parent,study)
    p=study/'3class/comparison.json';v=read(p);v['uses_test_labels']=True;write(p,v)
    with pytest.raises(ValueError):selection(study,parent)
