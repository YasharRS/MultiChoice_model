"""Read-only ordinal pilot: raw-scale improvement is never full acceptance."""
from pathlib import Path
import hashlib,json


def reviewed(root):
    try:
        p=Path(root)/'research/ORDINAL_CONFIDENCE_RESULT_20261104_v30.json';v=json.loads(p.read_text(encoding='utf-8-sig'))
        if v['schema']!='sealed_numeric_three_five_level_confidence_pilot_v30' or v['human_fit_accepted'] or v['goal_complete']:return None
        for n in ('producer','independent_review','costs'):
            s=v[n]
            if hashlib.sha256(Path(s['path']).read_bytes()).hexdigest()!=s['sha256']:return None
        return v
    except (OSError,ValueError,TypeError,KeyError):return None


def local_rows(value):
    return [dict(task=task,stage='Numeric/3level/5level confidence / inner sourceCV',status='reviewed_partial_not_accepted',
        phase=f"RawCMAE {s['numeric']['C_mean_MAE']:.2f} -> {s['3']['C_mean_MAE']:.2f}/{s['5']['C_mean_MAE']:.2f}; noise-only {s['3']['noimage_numeric_C_mean_MAE']:.2f} still better; choices/DT/RT unchanged",
        fit_complete=True,independent_review_verified=True,full_human_fit_acceptance_met=False) for task,s in value['summary'].items()]


def stage_label(value):
    return 'Goal30: native bias rejection preserved; ordinal confidence improves numeric innerCV but not noise-only; whole human fit still unmet'
