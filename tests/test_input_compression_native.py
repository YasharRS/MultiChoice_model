"""CPU/source checks only; runtime CUDA parity and actual anchors remain gates."""
import ast
import inspect
from pathlib import Path
from copy import deepcopy
import numpy as np
import pytest
from tools.input_compression_source import derive, PARENT_SHA256
from behavioral.research import shared_variability_gpu as parent
from behavioral.research import input_compression_gpu as actual
from behavioral.research.input_compression_validation import evidence as independent_input
from bridge.input_compression_capsule import transform, batch_input
from behavioral.pilot.common import read, sha

ROOT = Path(__file__).resolve().parents[1]


def test_only_declared_input_hooks_differ_from_qualified_executor():
    for kind in ('gpu', 'validation'):
        source = ROOT/f'behavioral/research/shared_variability_{kind}.py'
        assert sha(source) == PARENT_SHA256[kind]
        assert derive(source.read_bytes(), kind) == (ROOT/f'behavioral/research/input_compression_{kind}.py').read_bytes()
        with pytest.raises(ValueError, match='qualified parent'):
            derive(source.read_bytes() + b'\n', kind)
    original = ROOT/'tools/collect_shared_variability.py'
    derived = ROOT/'tools/collect_input_compression.py'
    assert sha(original) == PARENT_SHA256['collector']
    assert derive(original.read_bytes(), 'collector') == derived.read_bytes()
    assert "['sensory_variability']" not in derived.read_text(encoding='utf-8')
    from tools.collect_input_compression import STAGES
    from behavioral.research.input_compression_plan import STAGE
    assert set(STAGES) == {STAGE}
    for name in ('worker_environment', 'validate_counts', 'verify_old_anchor', 'merge_worker_results',
                 'physical_device', 'child', 'run_stage'):
        assert ast.dump(ast.parse(inspect.getsource(getattr(parent, name)))) == ast.dump(ast.parse(inspect.getsource(getattr(actual, name))))


@pytest.mark.parametrize('k', [3, 4])
def test_independent_physical_input_reconstruction(k):
    e = np.random.default_rng(7).exponential(4., (30, k)); e[11] = 0
    for g, c in ((1., 1.), (.5, 1.), (.5, .0625), (1., .25)):
        spec = dict(gain_fraction=g, contrast_fraction=c)
        assert np.allclose(independent_input(e, spec, {}, f'{k}class', tuple(range(k))), transform(e, spec), atol=1e-12, rtol=1e-12)
    tree = ast.parse(inspect.getsource(independent_input))
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'transform' for n in ast.walk(tree))


def test_saved_counts_and_input_audit_binding_without_GPU(tmp_path):
    from tests.test_case_parallel_gpu import fixture
    from tests.test_shared_variability_capsule import Capsule
    cfg, raw, batch, job = fixture(); cap = Capsule()
    cap.cases = {'causal-kernel': dict(mapping_sha256='unchanged-mapping')}
    batch['setting'].update(gain=16., input_compression=dict(gain_fraction=.5, contrast_fraction=.25))
    e, g, v, p, _, audit = batch_input(cap, batch, cfg)
    metadata = actual.save_batch(tmp_path/'saved', batch, raw, e, g, v, p, cap, cfg, job, audit)
    assert metadata['input_compression_sha256'] == sha(tmp_path/'saved/input_compression.json')
    assert read(tmp_path/'saved/input_compression.json') == audit
    with np.load(tmp_path/'saved/activity.npz') as a:
        assert np.array_equal(a['pool_counts'], raw['pool_counts'])
        assert np.array_equal(a['input_evidence'], e)
    with pytest.raises(ValueError, match='Replayed'):
        actual.save_batch(tmp_path/'bad', batch, raw, e * 0, g, v, p, cap, cfg, job, audit)
    assert not (tmp_path/'bad').exists()
