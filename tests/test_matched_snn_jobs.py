import ast
import base64
import json
import zipfile
from pathlib import Path
import nbformat
import pytest
from tools.build_matched_snn_jobs import build, ASSIGNMENTS


def test_five_private_jobs_bind_one_source_and_keep_learning_pairs_matched(tmp_path):
    vision = tmp_path/'vision'
    vision.mkdir()
    (vision/'__init__.py').write_text('')
    (vision/'balanced_retraining.py').write_text('def run(*a): pass\ndef layer_audit(*a): pass\n')
    result = build('20261031t185643z', root=tmp_path)
    manifest = json.loads(Path(result['jobs']).read_text())
    jobs = manifest['jobs']
    assert len(jobs) == 5 and len({j['account'] for j in jobs}) == 5
    assert not any(j['account'] == 'thisisyrs' for j in jobs)
    assert len({j['bundle_sha256'] for j in jobs}) == 1
    for task in ('3class', '4class'):
        pair = [j for j in jobs if j['tasks'] == [task]]
        assert {j['family'] for j in pair} == {'stdp', 'rstdp'}
        for key in ('training_initial_model_settings', 'expected_checkpoint_sha256', 'seed', 'learning_rate', 'max_epochs', 'wall_seconds'):
            assert pair[0][key] == pair[1][key]
    for job in jobs:
        directory = Path(job['directory'])
        metadata = json.loads((directory/'kernel-metadata.json').read_text())
        assert metadata['is_private'] and metadata['enable_gpu']
        assert metadata['machine_shape'] == 'NvidiaTeslaP100'
        assert not job['human_data_uploaded'] and not job['human_fit_accepted']
        notebook = nbformat.read(directory/'research.ipynb', as_version=4)
        code = notebook.cells[1].source
        ast.parse(code)
        entrypoint = 'layer_audit' if job['family']=='layer_audit' else 'run'
        assert 'from vision.balanced_retraining import '+entrypoint+' as run' in code
        assert "('complete','partial','partial_budget')" in code
        assert 'os.killpg' in code and 'snapshot' not in code
        assert job['expected_version_number'] == 1 and not job['human_fit_accepted']
    with zipfile.ZipFile(jobs[0]['bundle_path']) as archive:
        assert 'vision/balanced_retraining.py' in archive.namelist()
        assert not any(n.startswith(('behavioral/', 'work/')) for n in archive.namelist())
    with pytest.raises(FileExistsError):
        build('20261031t185643z', root=tmp_path)


def test_account_assignment_has_the_correct_personal_profile():
    assert next(a[1] for a in ASSIGNMENTS if a[0]=='yasharrshahir') == 'personal'
