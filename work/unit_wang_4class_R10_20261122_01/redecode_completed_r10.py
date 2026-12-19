"""Replay the frozen fixed decoder on all actual R10 raw outputs; no neural run."""
from pathlib import Path
import json
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SAVED = ROOT / 'output/unit_wang_4class_R10_20261122_01/yasharrs_v1/extracted'
CODE = SAVED / 'payload/code'
sys.path.insert(0, str(CODE))
import r10_driver as frozen


if __name__ == '__main__':
    started = time.monotonic()
    protocol = frozen.validate_protocol(SAVED / 'payload/native_source', SAVED / 'payload/reference',
                                       SAVED / 'payload/protocol.json', CODE)
    manifests = list((SAVED / 'native_engine').rglob('dataset_manifest.json'))
    assert len(manifests) == 1
    output = HERE / 'qa_final/redecode_all_R10'
    summary = frozen.evaluate_streaming(manifests[0].parent, SAVED / 'payload/reference', output, protocol)
    with np.load(SAVED / 'r10_4class/pooled/evaluation_arrays.npz', allow_pickle=False) as z:
        expected = {k: z[k] for k in z.files}
    with np.load(output / 'pooled/evaluation_arrays.npz', allow_pickle=False) as z:
        actual = {k: z[k] for k in z.files}
    assert set(actual) == set(expected)
    checks = {}
    for key in actual:
        x = actual[key]; y = expected[key]
        # NumPy dtype=int is int32 on this Windows runtime and int64 on the
        # Kaggle Linux runtime. Require identical values, shape and kind;
        # raw neuronal count dtype was audited separately as exact uint16.
        assert x.shape == y.shape and x.dtype.kind == y.dtype.kind, key
        if np.issubdtype(x.dtype, np.floating):
            np.testing.assert_allclose(x, y, atol=1e-12, rtol=0, equal_nan=True, err_msg=key)
            diff = np.abs(x - y)
            checks[key] = dict(shape=list(x.shape), max_absolute_difference=float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.)
        else:
            np.testing.assert_array_equal(x, y, err_msg=key)
            checks[key] = dict(shape=list(x.shape), exact_value_match=True,
                local_dtype=str(x.dtype), saved_dtype=str(y.dtype))
    previous = frozen.read(SAVED / 'r10_4class/pooled/summary.json')
    for key in ('accuracy_MAE_pp', 'DT_MAE_ms', 'confidence_MAE_points', 'response_fraction',
                'confidence_C1_coverage', 'J_joint', 'worst_normalized_cell'):
        np.testing.assert_allclose(summary[key], previous[key], atol=1e-12, rtol=0)
    report = dict(status='passed_full_R10_fixed_offline_redecode', native_runs=0,
        native_trials=7200, actual_repeats=10, all_arrays_compared=checks,
        semantic_summary_matches=True, confidence_mapping_refitted=False,
        DT_offset_refitted=False, readout_refitted=False, elapsed_s=time.monotonic() - started,
        source_protocol_sha256=frozen.digest(SAVED / 'payload/protocol.json'))
    frozen.write(HERE / 'qa_final/full_fixed_R10_redecode_review.json', report)
    print(json.dumps({k: report[k] for k in ('status', 'native_runs', 'native_trials', 'actual_repeats', 'elapsed_s')}, indent=2), flush=True)
