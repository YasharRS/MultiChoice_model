"""The new pilot cannot masquerade as a historical context bank."""
from pathlib import Path
import copy, json
import pytest
from tools.verify_native_critic_submission import stage_jobs
from tools.run_native_critic_wang_stage import check_preflight

ROOT = Path(__file__).resolve().parents[1]
RUN = '20261031t201300z-wang-critic-20261103t101453z'


def test_actual_assembled_proof_and_registered_sources():
    path = ROOT / 'dist/kaggle_parallel_vision' / RUN / 'jobs_manifest.json'
    manifest = check_preflight(path, ROOT.parent / 'work/kaggle_parallel_vision' / RUN)
    assert sum(j['native_plan']['coverage']['native_data_paths'] for j in manifest['jobs']) == 915


def test_scope_rejects_foreign_owner_and_old_bank_flags():
    manifest = json.loads((ROOT / 'dist/kaggle_parallel_vision' / RUN / 'jobs_manifest.json').read_text())
    changed = copy.deepcopy(manifest)
    owners = changed['jobs'][0]['native_plan']['coverage']['candidate_owners']
    next(iter(owners.values()))[0]['context'] = 'source_1'
    with pytest.raises(ValueError, match='Foreign'):
        stage_jobs(changed)
    changed = copy.deepcopy(manifest)
    changed['jobs'][0]['current_Wang_BO_adaptive_v29'] = True
    with pytest.raises(ValueError, match='Exactly two'):
        stage_jobs(changed)
