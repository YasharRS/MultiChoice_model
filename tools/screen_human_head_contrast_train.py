"""The preregistered K3 native-choice guard, without held scoring or refitting."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.human_native_comparison import training_rows,native_rows
from behavioral.research.pooled_observation import make_target
from tools.summarize_staged_pooled_fit import manual_choice
from tools.fit_human_bridge_native import check_native,binding
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.kaggle_parallel_vision import write_json


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve this TRAIN screen')
    reg=read(registration)
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered K3 screen changed')
    for n in ('native_bank','baseline_native_bank','baseline_observer_registration','prior_ledger','protocol','scientific_registration'):
        if binding(reg[n]['path'])!=reg[n]:raise ValueError('Bound K3 screen input changed: '+n)
    tick=time.monotonic();cpu=time.process_time();oldreg=read(reg['baseline_observer_registration']['path']);reference,heads=check_native(reg['baseline_native_bank']['path'],oldreg)
    bank=read(reg['native_bank']['path'])
    if bank['schema']!='human_head_contrast_native_R1_bank_v1' or bank['status']!='verified' or bank['native_data_paths']!=4320 or bank['collector_sha256']!=sha(ROOT/'tools/collect_human_head_contrast.py'):raise ValueError('Exact complete K3 contrast bank required')
    protocol=checked_protocol(reg['protocol']['path']);humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='3class']
    if len(humans)!=10800 or len({r['subject_id'] for r in humans})!=20:raise ValueError('Original K3 observations changed')
    results=[]
    for candidate in bank['candidates']:
        name=candidate['context'];fraction=candidate['contrast_fraction'];group,number=name.split('_')
        if (name not in heads or fraction not in (.5,.25) or candidate['native_paths']!=540 or not candidate['readout_eligible']
                or sha(candidate['endpoint_path'])!=candidate['endpoint_sha256']):raise ValueError('Invalid/changed candidate')
        rows=read_native(candidate['endpoint_path']);original={r['index']:r for r in heads[name]}
        if len(rows)!=540 or {r['index'] for r in rows}!=set(original):raise ValueError('Missing540image coverage')
        for row in rows:
            old=original[row['index']]
            if any(row[k]!=old[k] for k in ('slot','source_id','label','noise_level','native_seed','repeat','threshold_hz','readout_rule','readout_gate_fraction','readout_dwell_ms')):raise ValueError('Head/c1 neural stream or readout pairing changed')
            if row['setting']['mapping_sha256']!=old['setting']['mapping_sha256']:raise ValueError('Frozen head changed')
        fold=next(f for f in protocol['tasks']['3class']['folds'][group] if f['fold']==int(number));train=training_rows(humans,fold,group)
        train=make_target(train,3,norms=fold['norms']).rows
        metric=lambda n:manual_choice(train,native_rows(n,fold,group),3)[3]
        base,point,visual=metric(heads[name]),metric(rows),metric(reference)
        passed=all(point[m]<=base[m]+1e-12 for m in base) and any(point[m]<base[m]-1e-12 for m in base)
        results.append(dict(context=name,contrast_fraction=fraction,TRAIN_signature=fold['train_signature'],reference=visual,head_c1=base,candidate=point,
            choice_guard_passed=passed,also_nonworse_than_visual_reference=all(point[m]<=visual[m]+1e-12 for m in base),
            endpoint=binding(candidate['endpoint_path']),held_human_outcomes_used=False))
    if len(results)!=8 or len({(r['context'],r['contrast_fraction']) for r in results})!=8:raise ValueError('All8registeredconditions required')
    passed=[dict(context=r['context'],contrast_fraction=r['contrast_fraction']) for r in results if r['choice_guard_passed']]
    result=dict(schema='K3_human_head_contrast_native_TRAIN_guard_v1',status='eligible_for_TRAIN_observer_calibration' if passed else 'closed_no_native_TRAIN_choice_guard',
        registration=binding(registration),candidates=results,eligible_candidates=passed,new_process_seconds={'3class':time.process_time()-cpu,'4class':0.},
        wall_seconds=time.monotonic()-tick,prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,new_observer_fits=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],eligible_candidates=r['eligible_candidates'],new_fits=0)))
