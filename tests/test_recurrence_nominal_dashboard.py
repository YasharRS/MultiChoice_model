import hashlib
import json

from tools.recurrence_nominal_dashboard_status import verified_review


def test_sealed_nominal_closure_requires_exact_bank_and_never_human_fit(tmp_path):
    root = tmp_path / 'repo'; research = root / 'research'; research.mkdir(parents=True)
    run = 'round-recurrence'; directory = tmp_path / 'work/kaggle_parallel_vision' / run / 'verified_02'
    directory.mkdir(parents=True)
    def save(name, data):
        path = directory / name; path.write_text(json.dumps(data))
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    proof = dict(status='verified_physical_canary_label_free_control_only', run_id=run,
        human_fit_accepted=False, Wang_added_value_established=False, all_available_outputs_preserved=True,
        native_bank=save('comparison.json', dict(status='verified', all84argument_receipts_independently_verified=True)),
        preservation=save('preserved.json', dict(status='verified_all_published_hashes', files=1062)),
        label_free_readout_review=save('readout.json', dict(status='verified_control_only')))
    path = research / 'TRUE_RECURRENCE_NOMINAL_RESULT_20261103_v29.json'
    path.write_text(json.dumps(proof))
    assert verified_review(root, run) == proof
    assert verified_review(root, 'other-run') is None
    path.write_text(json.dumps(dict(proof, human_fit_accepted=True)))
    assert verified_review(root, run) is None
    path.write_text(json.dumps(proof))
    (directory / 'comparison.json').write_text('{}')
    assert verified_review(root, run) is None
