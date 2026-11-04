"""Read-only independently sealed full-TRAIN result; never overall success."""
from pathlib import Path
import json
import hashlib


def reviewed(root,run_id):
    try:
        root=Path(root);path=root/'research/SENSORY_FULL_TRAIN_RESULT_20261104_v30.json'
        value=json.loads(path.read_text(encoding='utf-8-sig'))
        expected=root.parent/'work/kaggle_parallel_vision'/run_id/'full_TRAIN_verified_01/comparison.json'
        if (value['schema']!='sealed_locked_sensory_full_original_ownTRAIN_confirmation_v30'
                or Path(value['native_bank']['path']).resolve()!=expected.resolve()
                or value['goal_complete'] or value['human_fit_accepted']):return None
        for n in ('native_bank','choices','independent_choice_review','account_costs','no_new_observer_decision'):
            s=value[n]
            if hashlib.sha256(Path(s['path']).read_bytes()).hexdigest()!=s['sha256']:return None
        return value
    except (OSError,ValueError,KeyError,TypeError):return None


def stage_label(proof):
    return 'Goal30: full K3 420-image/R3 confirmation reviewed; choice errors lower, horse bias worse; no new time/confidence fit or best promotion; Goal unmet'


def local_row(proof):
    a,b=proof['candidate'],proof['reference']
    return dict(task='3class',stage='Full420image ownTRAIN sensory-a2.5 native confirmation',status='reviewed_bias_guard_failed',
        phase=f"JSD {b['choice_jsd']:.4f}->{a['choice_jsd']:.4f}; bias {100*b['max_response_bias']:.2f}->{100*a['max_response_bias']:.2f}pp; no new DT/RT/C fit",
        fit_complete=True,independent_review_verified=True,full_human_fit_acceptance_met=False)
