"""Display only the exact sealed nominal bank; never infer a human fit."""
import hashlib
import json
from pathlib import Path


def verified_review(root, run_id):
    try:
        path = Path(root) / 'research/TRUE_RECURRENCE_NOMINAL_RESULT_20261103_v29.json'
        proof = json.loads(path.read_text(encoding='utf-8'))
        expected = (Path(root).parent / 'work/kaggle_parallel_vision' / run_id / 'verified_02/comparison.json').resolve()
        if (proof.get('status') != 'verified_physical_canary_label_free_control_only'
                or proof.get('run_id') != run_id or proof.get('human_fit_accepted') is not False
                or proof.get('Wang_added_value_established') is not False
                or not proof.get('all_available_outputs_preserved')
                or Path(proof['native_bank']['path']).resolve() != expected):
            return None
        for key in ('native_bank', 'preservation', 'label_free_readout_review'):
            spec = proof[key]; raw = Path(spec['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != spec['sha256']:
                return None
            data = json.loads(raw)
            if key == 'native_bank' and (data.get('status') != 'verified' or not data.get('all84argument_receipts_independently_verified')):
                return None
            if key == 'preservation' and (data.get('status') != 'verified_all_published_hashes' or data.get('files') != 1062):
                return None
            if key == 'label_free_readout_review' and data.get('status') != 'verified_control_only':
                return None
        return proof
    except (OSError, ValueError, KeyError, TypeError):
        return None
