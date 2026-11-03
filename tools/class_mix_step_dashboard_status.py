"""Read-only, exact-run display of native optimizer points and their review."""
import hashlib
import json
from pathlib import Path


def verified_choices(root,run_id):
    try:
        work=Path(root).parent/'work/kaggle_parallel_vision'/run_id
        proof=json.loads((work/'ownTRAIN_choice_review_01.json').read_text())
        spec=proof['native_bank'];path=Path(spec['path'])
        if (proof['status']!='verified' or proof['held_human_outcomes_read']
                or proof['human_fit_accepted'] or proof['goal_complete']
                or path.resolve()!=(work/'verified_01/comparison.json').resolve()
                or hashlib.sha256(path.read_bytes()).hexdigest()!=spec['sha256']):return None
        bank=json.loads(path.read_text())
        if bank['status']!='verified' or bank['native_data_paths']!=1800 or len(proof['cases'])!=3:return None
        return proof
    except (OSError,ValueError,KeyError,TypeError):return None


def role(job):
    point=job['native_plan']['candidates'][0]
    return (f"4-choice actual native optimization p{job['class_mix_step_design']['point_index']+1}/3 | "
        f"mix strength{point['class_mix_strength']:.3g}, contrast{point['contrast']:.3g} | "
        '600pairedR3 paths; full2000neurons/two GPUs; SNN/intrinsics fixed; no accepted human fit')


def stage(root,job,status,previous='Waiting for progress logs'):
    proof=verified_choices(root,job['run_id'])
    if proof:
        n=sum(c['eligible_for_matched_TRAIN_observer_calibration'] for c in proof['cases'])
        return f'All1800native paths independently reviewed; {n}/3points pass original choice guards; matched reporting/final human fit not established'
    if status=='COMPLETE':return 'Execution ended; all outputs/native paths and ownTRAIN choices still require independent review; not a fit result'
    return previous+' | native optimizer initial point; actual behavioral fit pending'
