"""Paired source0/R1 sensitivity of the fixed K3 trial11, without any fit.

Temporary leave-one-source summaries assess influence; no original row is
removed from a fitting set, no model is selected and no acceptance is changed.
This conditional ownTRAIN diagnostic does not estimate neural-stream variance
or correct for having selected the point using the same TRAIN data.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.score_goal33_native_point import prepare,read,bind,bound
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from behavioral.research.population_gain_fit import metrics
from tools.kaggle_parallel_vision import write_json


def outcome(r,k):return r['choice'] if r['choice']>=0 else k if r['tie'] else k+1


def audit(registration,output):
    if Path(output).exists():raise FileExistsError('Preserve sensitivity diagnostics')
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    if reg['source']!=bind(__file__) or reg['held_outcomes_used'] or reg['new_model_selection']:
        raise ValueError('Explicit fixed-point TRAIN-only diagnostic required')
    s=bound(reg['measurement']);proof=bound(reg['independent_wave_review'])
    if s['task']!='3class' or s['status']!='valid' or proof['status']!='verified':raise ValueError('Independently valid K3 point required')
    if not any(r['result']==reg['measurement'] and r['trial_index']==11 for r in proof['records']):
        raise ValueError('Trial11 is not covered by that independent review')
    d=prepare(reg['objective']['path'],s['native_bank']['path'],s['reference_bank']['path'],'3class',s['parameter_key'])
    sources=sorted({r['source_id'] for r in d['rows']});reference={r['index']:r for r in d['reference']}
    changed=[];paired_latencies=[];paired_gaps=[];groups={}
    for row in d['rows']:
        ref=reference[row['index']]
        if row['input_mean_hz']!=ref['input_mean_hz']:raise ValueError('Intrinsic comparison altered sensory input')
        key=(row['noise_level'],row['label']);g=groups.setdefault(key,Counter(images=0,changed=0))
        g['images']+=1
        if outcome(row,3)!=outcome(ref,3):
            g['changed']+=1
            changed.append({n:row[n] for n in ('index','source_id','noise_level','label','choice','tie','timeout')}
                |dict(reference_choice=ref['choice'],reference_tie=ref['tie'],reference_timeout=ref['timeout']))
        if row['choice']>=0 and ref['choice']>=0:
            paired_latencies.append(float(row['L_s']-ref['L_s']));paired_gaps.append(float(row['gap_hz']-ref['gap_hz']))
    influence=[]
    for source in sources:
        train=[r for r in d['train'] if r['source_id']!=source]
        target=make_target(train,3,norms=d['fold']['norms']);values={}
        for arm,key in (('candidate','rows'),('reference','reference')):
            native=make_native([r for r in d[key] if r['source_id']!=source],3)
            if native.groups!=target.groups:raise ValueError('Influence summary lost a class/noise cell')
            values[arm]=metrics(target.matrix,native.matrix,3)
        influence.append(dict(temporarily_omitted_source=source,
            candidate_minus_reference={n:values['candidate'][n]-values['reference'][n] for n in values['candidate']}))
    summaries={}
    for name in ('choice_jsd','accuracy_mae','max_response_bias'):
        a=np.array([r['candidate_minus_reference'][name] for r in influence])
        summaries[name]=dict(full_TRAIN_delta=d['models']['candidate'][name]-d['models']['reference'][name],
            leave_one_source_min=float(a.min()),leave_one_source_max=float(a.max()),
            leaves_with_nonworse_delta=int(np.count_nonzero(a<=1e-12)),leaves=len(a))
    result=dict(schema='fixed_goal33_K3_trial11_paired_sensitivity_v1',status='completed_fixed_point_diagnostic',registration=bind(registration),
        original_TRAIN_signature=d['fold']['train_signature'],original_human_rows=len(d['train']),original_native_paths_per_arm=len(d['rows']),
        original_TRAIN_sources=len(sources),actual_repetitions_per_image=1,changed_outcomes=len(changed),
        unchanged_outcomes=len(d['rows'])-len(changed),changed_images=changed,
        per_cell=[dict(noise=noise,label=label,**counts) for (noise,label),counts in sorted(groups.items())],
        both_unique_decision_paths=len(paired_latencies),neural_latency_delta_quantiles_s=np.quantile(paired_latencies,[0,.25,.5,.75,1]).tolist(),
        native_gap_delta_quantiles_Hz=np.quantile(paired_gaps,[0,.25,.5,.75,1]).tolist(),
        influence_summary=summaries,influence_records=influence,
        neuron_or_observer_parameters_refit=False,original_rows_deleted=0,new_fits=0,new_native_paths=0,
        no_sensory_input_changes=True,held_human_outcomes_read=False,selection_bias_corrected=False,neural_uncertainty_estimated=False,
        limitation='Descriptive adaptive ownTRAIN/R1 sensitivity of a previously selected point. It is not held validation, parameter recovery, a confidence interval or final R10 confirmation.',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(Path(output),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();v=audit(a.registration,a.output);print(json.dumps({k:v[k] for k in ('status','changed_outcomes','unchanged_outcomes','influence_summary')}))
