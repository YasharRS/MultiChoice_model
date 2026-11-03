"""Read the exact negative class-mix review; completion is not fit acceptance."""
import hashlib
import json
from pathlib import Path


def verified_review(root, run_id):
    try:
        proof = json.loads((Path(root)/'research/POST_RELU_CLASS_MIX_NATIVE_RESULT_20261103_v29.json').read_text(encoding='utf-8'))
        expected = (Path(root).parent/'work/kaggle_parallel_vision'/run_id/'verified_01/comparison.json').resolve()
        if (proof.get('status') != 'scientific_negative_independently_verified'
                or proof.get('run_id') != run_id or proof.get('human_fit_accepted') is not False
                or proof.get('best_replaced') is not False or proof.get('new_observer_fits') != 0
                or not proof.get('all_available_outputs_preserved')
                or Path(proof['native_bank']['path']).resolve() != expected):
            return None
        for key in ('native_bank', 'choice_TRAIN_review', 'preservation'):
            spec = proof[key]; raw = Path(spec['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != spec['sha256']: return None
            value = json.loads(raw)
            if key == 'native_bank' and (value.get('status') != 'verified' or value.get('native_data_paths') != 600): return None
            if key == 'choice_TRAIN_review' and (value.get('status') != 'verified'
                    or value.get('eligible_for_matched_TRAIN_observer_calibration') is not False): return None
            if key == 'preservation' and (value.get('status') != 'verified_all_published_hashes' or value.get('files') != 1088): return None
        return proof
    except (OSError, ValueError, KeyError, TypeError):
        return None


def stage_label():
    return 'Goal29: class-mix native result reviewed; bias improves but3original choice guards fail; no new time/confidence fit or best promotion; Goal unmet'
