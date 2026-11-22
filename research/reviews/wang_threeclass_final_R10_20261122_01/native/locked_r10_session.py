"""Metadata-only R10 extension of the proven, full-duration native engine.

Neural construction, equations, run arguments, recording and runtime seeding
remain in the unmodified audited CandidateSession/FullNativeSession modules.
"""
from candidate_session import CandidateSession
from native_session import write_json, now
import json


class LockedR10Session(CandidateSession):
    def _declare_full_duration(self, proof):
        assert self.expected_data_launches == 25
        assert len(self.registered_repeat_ids) == 5
        self.runtime_ticks = 30000
        contract = dict(status='full_duration_native_required_no_prefix_test', created_at_utc=now(),
            executable_sha256=self.executable_sha256, compiled_horizon_ms=3000.,
            unchanged_network_run_duration_ms=3000., selected_runtime_ticks=30000,
            selected_runtime_duration_ms=3000., prefix_optimization_enabled=False,
            prefix_callback_count=0, technical_neural_launches=0,
            data_launches_required=25, global_R10_data_launches_required=50,
            worker_id=self.worker_id, worker_repeat_ids=self.registered_repeat_ids,
            physical_GPU_visible_device=self.visible_device,
            scope='One prelocked142 input, ten fresh repeats of all540. This worker owns five repeats, 25 full3s batches. No pilot, prefix test or neural warmup.',
            collector_fix='All30000 actual monitor.t samples required; allocated buffer is not evidence of observed samples.',
            legacy_raw_field_note='Raw prefix_equivalence_receipt fields pin this full-duration contract for compatibility; no equivalence claim.')
        self.prefix_receipt = proof / 'full_duration_contract.json'
        write_json(self.prefix_receipt, contract)
        print('FULL_DURATION_CONTRACT ' + json.dumps(contract), flush=True)
