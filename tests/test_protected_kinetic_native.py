import json
from pathlib import Path
import pytest
from decision.protected_kinetic_validation import load_index,bound_file
from decision.config import WangConfig
from tools.protected_kinetic_nominal_source import derive
from tools.protected_kinetic_collector_source import derive as collector
from tools.build_protected_kinetic_jobs import portable_fixtures

ROOT=Path(__file__).resolve().parents[1]


def test_registered_points_survive_relocation_and_both_slot_orders(tmp_path):
    root=tmp_path/'fixtures';portable_fixtures(root)
    for k in (3,4):
        index,task=load_index(root,k)
        assert len(task['cases'])==5
        cfg=WangConfig(**task['config'])
        assert cfg.n_e+cfg.n_i==2000
    p=root/'index.json';value=json.loads(p.read_text())
    value['tasks']['3']['cases']['K3_E24_ab']['parameters'].reverse()
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='physical values'):load_index(root,3)


def test_relocated_snapshot_tampering_is_rejected(tmp_path):
    root=tmp_path/'fixtures';portable_fixtures(root)
    index,task=load_index(root,4)
    p=bound_file(root,task['cases']['K4_G6_ba']['snapshot'])
    p.write_bytes(p.read_bytes()+b'corruption')
    with pytest.raises(ValueError,match='path/hash'):load_index(root,4)


def test_fixture_escape_and_missing_slot_order_are_rejected(tmp_path):
    root=tmp_path/'fixtures';portable_fixtures(root)
    with pytest.raises(ValueError,match='path/hash'):
        bound_file(root,dict(relative_path='../escape.npz',sha256='0'*64))
    p=root/'index.json';value=json.loads(p.read_text());del value['tasks']['3']['cases']['K3_E24_ba']
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='slot orders'):load_index(root,3)


def test_native_probe_preserves_model_and_child_code_scope():
    text=derive(ROOT).decode()
    assert (ROOT/'behavioral/research/protected_kinetic_nominal.py').read_bytes()==derive(ROOT)
    assert "PYTHONPATH=str(Path(__file__).resolve().parents[2])" in text
    assert "n_e=" not in text and 'batch_size=20' in text
    assert 'run_verified_argument_transport' in text
    assert "if (temp/'gate').exists():shutil.copytree" in text


def test_independent_collector_keeps_all_native_acceptance_checks():
    text=collector(ROOT).decode()
    assert (ROOT/'tools/collect_protected_kinetic_nominal.py').read_bytes()==collector(ROOT)
    for marker in ('verify_receipt','scalar_preference','original_default','serial_parallel_',
                   "bg['background_crossings']<=1",'physical_overlap_seconds','allclose','backup_complete'):
        assert marker in text


def test_new_gpu_controls_never_display_cpu_or_human_fit_completion(tmp_path):
    from tools.goal30_followup_dashboard import kinetic_stage
    from tools.watch_research import current_wang_bo
    assert current_wang_bo(dict(current_protected_kinetic_v30=True))
    entries=[dict(state_path=tmp_path/'deployment.json',stamp='2026-11-04')]
    assert 'controls pending' in kinetic_stage(entries)
    (tmp_path/'verified_nominal_01.json').write_text(json.dumps(dict(status='verified',jobs=[dict(cases=[dict(nominal_control_eligible=True),dict(nominal_control_eligible=False)])])))
    text=kinetic_stage(entries)
    assert '1/4 nominal-qualified' in text and 'behavioral scoring pending' in text and 'not accepted' in text
