import ast
import hashlib
import json
import zipfile
from pathlib import Path
import nbformat
import pytest
from tools.build_competition_snn_jobs import build, ASSIGNMENTS, PARENT_TRAINING_SHA


def test_interventions_bind_immutable_parent_and_private_separate_weights(tmp_path):
    root=Path(__file__).resolve().parents[1]
    (tmp_path/'vision').mkdir()
    for name in ('__init__.py', 'balanced_retraining.py', 'plasticity_competition.py', 'plasticity_training.py'):
        (tmp_path/'vision'/name).write_bytes((root/'vision'/name).read_bytes())
    result=build('20261031t195500z', root=tmp_path)
    manifest=json.loads(Path(result['jobs']).read_text())
    assert len(manifest['jobs']) == 3
    assert len({j['account'] for j in manifest['jobs']}) == 3
    assert {j['plasticity_variant'] for j in manifest['jobs']} == {'synaptic_normalization', 'winner_history'}
    for job in manifest['jobs']:
        assert job['family']=='rstdp' and job['parent_training_source_sha256']==PARENT_TRAINING_SHA
        assert job['wall_seconds']==3600 and not job['human_data_uploaded']
        directory=Path(job['directory'])
        metadata=json.loads((directory/'kernel-metadata.json').read_text())
        assert metadata['is_private'] and metadata['enable_gpu']
        notebook=nbformat.read(directory/'research.ipynb',as_version=4)
        code=notebook.cells[1].source
        ast.parse(code)
        assert 'from vision.plasticity_training import run as run' in code
        assert 'from vision.balanced_retraining import run as run' not in code
        with zipfile.ZipFile(job['bundle_path']) as archive:
            assert hashlib.sha256(archive.read('vision/balanced_retraining.py')).hexdigest()==PARENT_TRAINING_SHA
            assert not any(n.startswith(('behavioral/','work/')) for n in archive.namelist())
    with pytest.raises(FileExistsError):
        build('20261031t195500z',root=tmp_path)
