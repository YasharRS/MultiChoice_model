"""Read a bound closed result without promoting a partial score to acceptance."""
from pathlib import Path
import hashlib
import json


def reviewed(root,run_id):
    try:
        root=Path(root);path=root/'research/POPULATION_COMMON_GAIN_RESULT_20261104_v30.json'
        proof=json.loads(path.read_text(encoding='utf-8-sig'))
        expected=root.parent/'work/kaggle_parallel_vision'/run_id/'verified_population_01/comparison.json'
        if (proof['schema']!='sealed_mean_preserving_population_gain_review_v30'
                or Path(proof['native_bank']['path']).resolve()!=expected.resolve()
                or proof['human_fit_accepted'] or proof['protected_best_replaced']):return None
        for name in ('native_bank','fit_ledger','independent_choice_review','account_costs','MC_precision_sensitivity','no_new_observer_decision'):
            spec=proof[name]
            if hashlib.sha256(Path(spec['path']).read_bytes()).hexdigest()!=spec['sha256']:return None
        return proof
    except (OSError,ValueError,KeyError,TypeError):return None


def stage_label():
    return 'Goal30: population-gain TRAIN review closed; K3 choices/bias partly closer but omissions fail; K4 <2% gain/bias+omissions fail. No best replacement or new DT/RT/confidence fit.'
