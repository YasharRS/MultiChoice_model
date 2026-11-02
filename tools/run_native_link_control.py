"""TRAIN-only conditional native-choice link and bounded K4 head screen.

Reuse preserved Wang endpoints, not new simulations. The scalar temperature is
calibrated to native choices, never human validation outcomes. Human TRAIN is
then fitted through this surrogate; it is not a reported full Wang human fit.
"""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import argparse,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.native_choice_link import proportions,temperature_fit,neural_nll,fit_head,link_probabilities
from behavioral.research.human_spike_bridge import evidence,choice_summary,qualify,ridge_grid,PREFIXES
from behavioral.research.case_locked_readout import require_row_policy
from tools.run_human_spike_bridge import mean_scores
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def binding(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def checked(spec):
    if binding(spec['path'])!=spec:raise ValueError('Bound input changed: '+spec['path'])
    return read(spec['path'])


def neural_table(reg,features,output):
    baseline=checked(reg['neural_reference']);compressed=checked(reg['neural_compression'])
    if baseline['status']!='verified' or compressed['status']!='verified':raise ValueError('Reviewed native data required')
    reference=next(e for e in baseline['jobs'] if e['task']=='4class')
    fixed=reference['locked_candidate'];policy=reference['decision_readout']
    if fixed['mapping_sha256']!=features['fixed_visual_mapping']['sha256'] or reference['snn_case_identity']!=features['case_identity']:
        raise ValueError('Neural calibration and frozen spike basis differ')
    candidates=[dict(name='reference_R10',endpoint_path=reference['endpoint_path'],endpoint_sha256=reference['endpoint_sha256'],n=7200)]
    for item in compressed['candidates']:
        if item['task']!='4class':continue
        if not item['readout_eligible'] or item['candidate']['mapping_sha256']!=fixed['mapping_sha256']:
            raise ValueError('Mismatched/ineligible compression calibration')
        candidates.append(dict(name=item['candidate']['id'],endpoint_path=item['endpoint_path'],endpoint_sha256=item['endpoint_sha256'],n=720))
    if len(candidates)!=4:raise ValueError('Reference plus exact three preserved K4 compression conditions required')
    samples=features['samples'];lookup={(s['source_id'],s['noise_level']):i for i,s in enumerate(samples)}
    rates=[];choices=[];indices=[];conditions=[];paths=set();proof=[]
    for condition,item in enumerate(candidates):
        if sha(item['endpoint_path'])!=item['endpoint_sha256']:raise ValueError('Native endpoints changed')
        rows=read_native(item['endpoint_path'])
        if len(rows)!=item['n']:raise ValueError('Native coverage differs')
        seen=set()
        for r in rows:
            idx=lookup[r['source_id'],r['noise_level']];s=samples[idx];p=r['physical_native_path']
            key=(p['ref'],p['version'],p['batch'],p['slot'],p['seed'])
            if key in paths:raise ValueError('A native path was duplicated')
            paths.add(key);seen.add((idx,r['repeat']))
            require_row_policy(r,policy)
            if (r['index']!=idx or r['label']!=s['label'] or r['native_seed']!=2026110201
                    or r['setting']['circuit']!=fixed['circuit'] or r['setting']['window_ms']!=1000.
                    or r['setting']['gain']!=8.):raise ValueError('Native physical/stimulus identity differs')
            rate=np.array(r['input_mean_hz'],dtype=float)
            if rate.shape!=(4,) or np.any(rate<0) or not np.isfinite(rate).all():raise ValueError('Wrong physical Hz summary')
            rates.append(rate);choices.append(r['choice']);indices.append(idx);conditions.append(condition)
        expected={(i,j) for i in range(720) for j in range(10 if condition==0 else 1)}
        if seen!=expected:raise ValueError('Incomplete native image/repeat coverage')
        proof.append(dict(condition=item['name'],source=binding(item['endpoint_path']),paths=len(rows),
            unique_choices=sum(r['choice']>=0 for r in rows),actual_repeats=10 if condition==0 else 1))
    data=dict(rates=np.array(rates),choices=np.array(choices,dtype=np.int16),sample_index=np.array(indices,dtype=np.int32),condition=np.array(conditions,dtype=np.int8))
    np.savez_compressed(output/'neural_table.npz',**data)
    write_json(output/'neural_table_provenance.json',dict(status='verified',conditions=proof,total_paths=len(paths),
        mean_rates_Hz=True,conditional_unique_choice_surrogate_only=True,human_response_rows_loaded=False,new_native_paths=0))
    return data


def neural_subset(data,allowed,samples):
    mask=allowed[data['sample_index']]&(data['choices']>=0)&(data['rates'].sum(1)>0)
    ids=np.flatnonzero(mask)
    if not len(ids):raise ValueError('No unique positive-input native TRAIN choices')
    index=data['sample_index'][ids];condition=data['condition'][ids];w=np.zeros(len(ids))
    cases=np.unique(condition)
    for case in cases:
        groups=sorted({(samples[index[j]]['label'],samples[index[j]]['noise_level']) for j in np.flatnonzero(condition==case)})
        for label,noise in groups:
            at=np.array([j for j in np.flatnonzero(condition==case) if samples[index[j]]['label']==label and samples[index[j]]['noise_level']==noise])
            _,inverse,count=np.unique(index[at],return_inverse=True,return_counts=True)
            w[at]=1./len(cases)/len(groups)/len(count)/count[inverse]
    if not np.isclose(w.sum(),1.):raise ValueError('Neural case/class/noise/source weighting differs')
    return proportions(data['rates'][ids]),data['choices'][ids],w


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Do not duplicate or overwrite an attempt')
    reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered source changed: '+name)
    for key in ('authorization','feature_plan','prior_review','prior_ledger','TRAIN_trigger','neural_table_provenance'):checked(reg[key])
    parent=read(reg['feature_plan']['path']);f=parent['features']
    for spec in [f[key] for key in ('phi','clean_phi','prior')]+[reg['neural_table']]:
        if binding(spec['path'])!=spec:raise ValueError('Bound numerical input changed')
    if parent['task']!='4class' or reg['scope']['grouping']!='source' or reg['scope']['alpha']!=.01:
        raise ValueError('Only the registered fixed-alpha K4 source screen is supported')
    output.mkdir(parents=True);tick=time.monotonic();cpu=time.process_time();result=dict(schema='native_link_K4_source_screen_v1',status='running',contexts=[],
        registration=binding(registration),held_human_outcomes_evaluated=False,new_neural_paths=0,new_SNN_training=False,
        ready_for_native_preparation=False,human_fit_accepted=False,goal_complete=False)
    write_json(output/'run_record.json',dict(pid=os.getpid(),registration=binding(registration),status='running',started_at=datetime.now(timezone.utc).isoformat()))
    def progress(**detail):
        if time.monotonic()-tick>3000:raise TimeoutError('Native-link control operational save watchdog')
        value=dict(pid=os.getpid(),elapsed_seconds=time.monotonic()-tick,measured_at=datetime.now(timezone.utc).isoformat(),**detail)
        write_json(output/'progress.json',value);print('NATIVE_LINK '+json.dumps(value),flush=True)
    try:
        with np.load(reg['neural_table']['path'],allow_pickle=False) as table:data={key:table[key].copy() for key in table.files}
        if len(data['choices'])!=9360:raise ValueError('The exact preserved neural table is required')
        phi=np.load(f['phi']['path'],mmap_mode='r');clean=np.load(f['clean_phi']['path'],mmap_mode='r');prior=np.load(f['prior']['path'])
        lengths=np.array(f['lengths_s']);labels=np.array([s['label'] for s in f['samples']]);noise=np.array([s['noise_level'] for s in f['samples']]);visual=evidence(phi,prior)
        for ctx in [c for c in parent['contexts'] if c['grouping']=='source']:
            progress(context=ctx['name'],phase='native_temperature_calibration',contexts_done=len(result['contexts']))
            if binding(ctx['targets']['path'])!=ctx['targets'] or binding(ctx['warm_model']['path'])!=ctx['warm_model']:
                raise ValueError('OwnTRAIN targets or exact warm head changed')
            with np.load(ctx['targets']['path'],allow_pickle=False) as z:full,tr,va=z['full'].copy(),z['inner_train'].copy(),z['inner_valid'].copy()
            with np.load(ctx['warm_model']['path'],allow_pickle=False) as z:warms=z['inner_weights'][:,2].copy();old_full=z['weights'].copy()
            folder=output/ctx['name'];folder.mkdir();inner=[];temperatures=[];new_scores=[];old_scores=[];all_valid=True
            for number in range(3):
                train_data=neural_subset(data,tr[number].sum(1)>0,f['samples']);held_data=neural_subset(data,va[number].sum(1)>0,f['samples'])
                temperature=temperature_fit(*train_data)
                temperature.update(inner_fold=number,held_neural_link_nll=neural_nll(*held_data,temperature['temperature']),held_neural_ratio_nll=neural_nll(*held_data,None),
                    conditional_choices=True,human_responses_used_for_temperature=False)
                temperatures.append(temperature);write_json(folder/'temperatures.json',temperatures)
            proxy_ok=all(t['status']=='converged' for t in temperatures) and np.mean([t['held_neural_link_nll']-t['held_neural_ratio_nll'] for t in temperatures])< -1e-9
            if not proxy_ok:
                result['contexts'].append(dict(name=ctx['name'],status='invalid_or_unhelpful_neural_proxy',temperatures=temperatures,ownTRAIN_gate_qualified=False));write_json(output/'result.json',result);continue
            for number,t in enumerate(temperatures):
                progress(context=ctx['name'],inner_fold=number,phase='fixed_alpha_native_link_head',contexts_done=len(result['contexts']))
                record,w=fit_head(phi,tr[number],prior,warms[number],.01,lengths,t['temperature'],seconds=60.)
                record.update(inner_fold=number,temperature=t['temperature'],alpha=.01)
                if w is not None:
                    path=folder/f'inner_{number}_weights.npy';np.save(path,w);record['weights']=binding(path);record['weights_valid']=record['status']=='converged'
                if record['status']=='converged':
                    new_scores.append(choice_summary(va[number],link_probabilities(evidence(phi,w),lengths,t['temperature'],diagnostic=True),labels,noise))
                    old_scores.append(choice_summary(va[number],link_probabilities(visual,lengths,t['temperature'],diagnostic=True),labels,noise))
                else:all_valid=False
                inner.append(record);write_json(folder/'inner_attempts.json',inner)
            if not all_valid:
                result['contexts'].append(dict(name=ctx['name'],status='invalid_inner_head',temperatures=temperatures,attempts=inner,ownTRAIN_gate_qualified=False));write_json(output/'result.json',result);continue
            temperature=temperature_fit(*neural_subset(data,full.sum(1)>0,f['samples']))
            if temperature['status']!='converged':raise ValueError('Final neural temperature is noninformative')
            warm=old_full if ctx['warm_alpha']==.01 else ridge_grid(phi[:,np.array(PREFIXES)-1],full,prior,(.01,))[0]['weights']
            progress(context=ctx['name'],phase='final_ownTRAIN_native_link_head',contexts_done=len(result['contexts']))
            final,w=fit_head(phi,full,prior,warm,.01,lengths,temperature['temperature'],seconds=60.)
            if w is None or final['status']!='converged':
                if w is not None:
                    invalid_path=folder/'invalid_final_weights.npy';np.save(invalid_path,w);final['weights']=binding(invalid_path);final['weights_valid']=False
                result['contexts'].append(dict(name=ctx['name'],status='invalid_final_head',temperatures=temperatures,attempts=inner,final_attempt=final,ownTRAIN_gate_qualified=False));write_json(output/'result.json',result);continue
            e=evidence(phi,w);ce=evidence(clean,w);positive=ce[ce>0];scale=float(np.quantile(positive,.95)) if len(positive) else 0.
            maximum=float(max(e.max(),ce.max())*40*f['native_gain']/scale*.0001) if scale>0 else None
            new,old=mean_scores(new_scores),mean_scores(old_scores);gate=maximum is not None and qualify(new,old,positive_scale=scale,maximum_step_probability=maximum,k=4)
            model=folder/'model.npz';np.savez_compressed(model,weights=w,final_warm_weights=warm)
            ep=folder/'evidence.npz';np.savez_compressed(ep,evidence=e,diagnostic_probabilities=link_probabilities(e,lengths,temperature['temperature'],diagnostic=True))
            entry=dict(name=ctx['name'],status='converged',train_signature=ctx['train_signature'],temperatures=temperatures,final_temperature=temperature,
                attempts=inner,final_attempt=final,alpha=.01,model=binding(model),evidence=binding(ep),
                positive_cleanTRAIN_scale95=scale,maximum_step_probability=maximum,inner_diagnostic=new,visual_inner_diagnostic=old,ownTRAIN_gate_qualified=bool(gate))
            result['contexts'].append(entry);write_json(output/'result.json',result)
        valid=len(result['contexts'])==5 and all(c['status']=='converged' for c in result['contexts']);gates=sum(c['ownTRAIN_gate_qualified'] for c in result['contexts'])
        result.update(status='source_TRAIN_screen_complete' if valid else 'source_TRAIN_screen_partial_or_invalid',source_contexts_qualified=gates,
            all_source_contexts_converged=valid,ready_for_subject_extension=valid and gates>=3,
            subject_contexts_fitted=0,ready_for_native_preparation=False)
    except Exception as exc:result.update(status='failed_or_incomplete',error=type(exc).__name__+': '+str(exc))
    result['process_wall_seconds']=time.monotonic()-tick;result['process_seconds']=time.process_time()-cpu;write_json(output/'result.json',result)
    write_json(output/'outer_ledger.json',dict(status='terminal',result=binding(output/'result.json'),registration=binding(registration),
        new_process_seconds={'3class':0.,'4class':result['process_seconds']},wall_seconds=result['process_wall_seconds'],prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,
        local_numerical_cap_seconds_per_task=None,held_human_outcomes_evaluated=False,goal_complete=False))
    write_json(output/'run_record.json',dict(pid=os.getpid(),status='terminal',result=binding(output/'result.json')));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):r=run(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],source_contexts_qualified=r.get('source_contexts_qualified'),ready_for_native_preparation=False)))
