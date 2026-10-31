import json
from pathlib import Path
import nbformat
import pytest
from tools.build_multiwinner_snn_jobs import build
from vision.multiwinner_training import multiwinner_contract


def test_only_fifth_gpu_account_gets_the_controlled_additive_k8_training(tmp_path):
    root=Path(__file__).resolve().parents[1];(tmp_path/'vision').mkdir()
    for name in ('__init__.py','balanced_retraining.py','multiwinner_learning.py','multiwinner_training.py','homeostatic_controls.py'):
        (tmp_path/'vision'/name).write_bytes((root/'vision'/name).read_bytes())
    m=json.loads(Path(build('20261031t201300z',root=tmp_path)['jobs']).read_text());assert len(m['jobs'])==1
    job=m['jobs'][0]
    assert job['account']=='ibrainbytes' and job['tasks']==['3class']
    assert job['kwta']==8 and job['inhibition_radius']==1 and not job['use_stabilizer']
    assert not job['paper_replication'] and job['teaching_signal_scope']=='per_winner_class_specific'
    assert multiwinner_contract(job)['conv3_t']==10
    code=nbformat.read(Path(job['directory'])/'research.ipynb',as_version=4).cells[1].source
    assert 'from vision.multiwinner_training import run as run' in code
    bad=dict(job,tasks=['4class'])
    with pytest.raises(ValueError):multiwinner_contract(bad)
