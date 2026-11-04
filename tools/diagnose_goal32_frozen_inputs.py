"""Fixed ownTRAIN image-aggregate audit of the submitted Goal32 sensory inputs.

No model, observer or human response is fitted. Human outcomes are read only
through the registered own_rows filter; no subject rows are exported.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse,csv,hashlib,json,sys,time
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import spearmanr
from behavioral.research.goal32_native_objective import (
    registration_inputs,input_diagnostics,bind,sha,read,INPUTS,HEADS)
from behavioral.research.joint_intrinsic_image_plan import load_capsule
from bridge.schedule import construct_schedule

REG=ROOT/'research/GOAL32_FROZEN_INPUT_AUDIT_20261105.json'
OBJECTIVE=ROOT/'research/GOAL32_NATIVE_OBJECTIVE_20261105.json'
JOBS=ROOT/'dist/kaggle_parallel_vision/goal32-six-intrinsic-initial-20261104t210000z/jobs_manifest.json'


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')


def array_hash(value):
    a=np.ascontiguousarray(value,dtype=np.float64)
    return hashlib.sha256(a.tobytes()).hexdigest()


def corr(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    keep=np.isfinite(x)&np.isfinite(y);x,y=x[keep],y[keep]
    return float(spearmanr(x,y).statistic) if len(x)>2 and np.ptp(x)>0 and np.ptp(y)>0 else None


def register():
    if REG.exists():raise FileExistsError('Preserve the prospective input audit')
    jobs=read(JOBS);tasks={}
    for task in INPUTS:
        j=next(j for j in jobs['jobs'] if j['tasks']==[task]);p=Path(j['evidence_origin_manifest'])
        m=read(p);case=INPUTS[task]['evidence_case']
        c=m['contexts'][case] if task=='3class' else m['cases'][case]
        if c['mapping_sha256']!=HEADS[task] or sha(p)!=j['evidence_origin_manifest_sha256']:
            raise ValueError('Only exact submitted frozen head/capsule is eligible')
        tasks[task]=dict(job=j['job'],manifest=bind(p),head_sha256=HEADS[task],
            SNN_checkpoint_sha256=j['expected_checkpoint_sha256'][task],input_settings=INPUTS[task],
            static_clean_visual_TRAIN_q95=c['positive_scale95'],expected_TRAIN_images=420 if task=='3class' else 560,
            expected_TRAIN_human_rows=8400 if task=='3class' else 11200)
    r=dict(schema='prospective_goal32_frozen_input_TRAIN_diagnostic_v1',
        status='registered_before_fixed_input_diagnostics',recorded_at=datetime.now(timezone.utc).isoformat(),
        objective_registration=bind(OBJECTIVE),jobs_manifest=bind(JOBS),tasks=tasks,
        source_sha256={p:sha(ROOT/p) for p in ('tools/diagnose_goal32_frozen_inputs.py',
            'behavioral/research/goal32_native_objective.py','behavioral/research/joint_intrinsic_image_plan.py',
            'bridge/schedule.py')},
        scope='Original source_0 ownTRAIN only; all20people/image. Export aggregate image choices/DT/RT/C, never individual rows.',
        fixed_diagnostics=['all six ordered prefixes 5/10/15/20/25/30',
            'raw evidence and exact contrast/gain/q95 physical additional Poisson-rate schedules',
            'all true-class/response/noise cells, zero/tie and identical-input groups',
            'global and within-noise descriptive associations; no thresholds or settings selected'],
        normalized_input_mass='Diagnostic only, never sensory probabilities or actual native choice probabilities.',
        biological_interpretation='Rates/integrals are additional Poisson input, not measured postsynaptic AMPA current; decoder weakness is not proof of SNN information loss.',
        new_fits=0,new_native_paths=0,held_outcomes_used=False,model_selected=False,raw_human_upload=False,goal_complete=False)
    save(REG,r);return r


def task_audit(task,spec,folder):
    cpu,tick=time.process_time(),time.monotonic()
    reg,protocol,fold,train,samples=registration_inputs(OBJECTIVE,task)
    manifest=Path(spec['manifest']['path'])
    if bind(manifest)!=spec['manifest']:raise ValueError('Submitted input capsule changed')
    cap=load_capsule(manifest.parent,spec['manifest']['sha256'],task,spec['SNN_checkpoint_sha256'])
    case=INPUTS[task]['evidence_case'];k=int(task[0]);cfg=INPUTS[task]
    aligned=all(all(sample[n]==cap.samples['test_noisy'][i][n] for n in ('source_id','label','noise_level'))
                and sample['index']==i for i,sample in enumerate(samples))
    if (len(samples)!=180*k or not aligned
            or cap.cases[case]['mapping_sha256']!=spec['head_sha256']
            or cap.cases[case]['positive_scale95']!=spec['static_clean_visual_TRAIN_q95']):
        raise ValueError('Original stimulus order, head and TRAIN scale differ')
    evidence=np.stack([cap.evidence(case,dict(s,index=i,split='test_noisy')) for i,s in enumerate(samples)])
    result=input_diagnostics(evidence,samples,train,k,gain_multiplier=cfg['gain'],contrast=cfg['contrast'],
        clean_TRAIN_q95=spec['static_clean_visual_TRAIN_q95'],window_ms=cfg['window_ms'])
    if result['images']!=spec['expected_TRAIN_images'] or len(train)!=spec['expected_TRAIN_human_rows']:
        raise ValueError('All ownTRAIN images and20original people are required')
    ids=np.array([r['index'] for r in result['per_image']],int);raw=evidence[ids]
    modified=cfg['contrast']*raw+(1-cfg['contrast'])*raw.mean(2,keepdims=True)
    rates=modified*(40*cfg['gain']/spec['static_clean_visual_TRAIN_q95'])
    lens=np.asarray(result['physical_bin_lengths_seconds']);integrals=np.cumsum(rates*lens[None,:,None],axis=1)
    # Independently expand one full physical .1ms rate program for each task;
    # the reviewed helper handles every TRAIN image using the same boundaries.
    schedule=construct_schedule(modified[:1],40*cfg['gain']/spec['static_clean_visual_TRAIN_q95'],offset_ms=1050.)
    np.testing.assert_allclose(schedule.sum(0)[0]*.0001,integrals[0,-1],rtol=1e-12,atol=1e-9)
    if schedule[:500].any() or schedule[10500:].any():raise ValueError('Sensory clock changed')
    groups={}
    for at,r in enumerate(result['per_image']):
        r['raw_evidence_sha256']=array_hash(raw[at]);r['physical_rates_sha256']=array_hash(rates[at])
        groups.setdefault(r['physical_rates_sha256'],[]).append(at)
        np.testing.assert_allclose(r['prefixes'][-1]['integrated_additional_rate_Hz_seconds'],integrals[at,-1],rtol=0,atol=0)
    duplicates=[]
    for h,positions in groups.items():
        if len(positions)<2:continue
        rows=[result['per_image'][i] for i in positions]
        duplicates.append(dict(physical_rates_sha256=h,images=len(rows),indices=[r['index'] for r in rows],
            labels=sorted({r['label'] for r in rows}),noise_levels=sorted({r['noise_level'] for r in rows}),
            human_choice_fraction_range=np.ptp([r['human_choice_fraction'] for r in rows],axis=0).tolist()))
    cells=[];confusions=[];temporal=[];relations=[]
    for prefix in (5,10,15,20,25,30):
        v=integrals[:,prefix-1];total=v.sum(1)
        mass=np.divide(v,total[:,None],out=np.zeros_like(v),where=total[:,None]>0)
        largest=v.max(1);unique=(v==largest[:,None]).sum(1)==1
        hard=np.zeros_like(v);good=(total>0)&unique
        hard[np.flatnonzero(good),np.argmax(v[good],axis=1)]=1
        for noise in sorted({r['noise_level'] for r in result['per_image']}):
            mask=np.array([r['noise_level']==noise for r in result['per_image']]);rr=[r for r in result['per_image'] if r['noise_level']==noise]
            human=np.array([r['human_choice_fraction'] for r in rr]);truth=np.array([r['label'] for r in rr])
            human_acc=np.mean(human[np.arange(len(rr)),truth]);input_acc=np.mean(hard[mask][np.arange(len(rr)),truth])
            temporal.append(dict(prefix=prefix,noise=noise,images=len(rr),mean_total_additional_Hz=float(total[mask].mean()/lens[:prefix].sum()),
                mean_integrated_input_events=float(total[mask].mean()),human_accuracy=float(human_acc),hard_input_accuracy=float(input_acc),
                input_relative_gap_mean=float(np.mean([r['prefixes'][prefix//5-1]['integrated_diagnostic_winner_runnerup_relative_gap'] for r in rr]))))
            for endpoint in ('DT','RT','C'):
                y=[np.nan if r['human_means'][endpoint] is None else r['human_means'][endpoint] for r in rr]
                gaps=[r['prefixes'][prefix//5-1]['integrated_diagnostic_winner_runnerup_relative_gap'] for r in rr]
                relations.append(dict(prefix=prefix,noise=noise,endpoint=endpoint,images=len(rr),
                    Spearman_total_strength=corr(total[mask],y),Spearman_relative_gap=corr(gaps,y)))
            for label in range(k):
                sel=mask&np.array([r['label']==label for r in result['per_image']]);rows=[r for r in rr if r['label']==label]
                h=np.mean([r['human_choice_fraction'] for r in rows],axis=0)
                mm=mass[sel].mean(0);hm=hard[sel].mean(0)
                means={}
                for ep in ('DT','RT','C'):
                    vv=[r['human_means'][ep] for r in rows if r['human_means'][ep] is not None]
                    means[ep]=float(np.mean(vv)) if vv else None
                cells.append(dict(prefix=prefix,noise=noise,true_label=label,images=len(rows),human_response=h.tolist(),
                    normalized_input_mass=mm.tolist(),hard_input_response=hm.tolist(),
                    mean_rate_Hz_by_class=(v[sel].mean(0)/lens[:prefix].sum()).tolist(),
                    human_means=means))
                for response in range(k):
                    if response!=label:
                        confusions.append(dict(prefix=prefix,noise=noise,true_label=label,response=response,human_response_fraction=float(h[response]),
                            normalized_diagnostic_mass=float(mm[response]),hard_input_response_fraction=float(hm[response])))
    folder.mkdir()
    arrays=folder/'TRAIN_input_arrays.npz'
    np.savez_compressed(arrays,index=ids,raw_nonnegative_evidence=raw,physical_additional_rates_Hz=rates,
        bin_lengths_seconds=lens,integrated_additional_rates_Hz_seconds=integrals,
        labels=np.array([r['label'] for r in result['per_image']]),noise=np.array([r['noise_level'] for r in result['per_image']]),
        source_ids=np.array([r['source_id'] for r in result['per_image']]))
    flat=[]
    for r in result['per_image']:
        for p in r['prefixes']:
            row={key:r[key] for key in ('index','source_id','label','noise_level','human_rows','human_valid_choice_count','raw_evidence_sha256','physical_rates_sha256')}
            row.update(prefix=p['prefix'],**{'human_mean_'+key:value for key,value in r['human_means'].items()},
                zero_evidence=p['zero_evidence'],input_relative_gap=p['integrated_diagnostic_winner_runnerup_relative_gap'])
            for cls in range(k):
                row['human_fraction_'+str(cls)]=r['human_choice_fraction'][cls]
                row['integrated_input_'+str(cls)]=p['integrated_additional_rate_Hz_seconds'][cls]
                row['mean_rate_Hz_'+str(cls)]=p['rate_mean_by_class_Hz'][cls]
            flat.append(row)
    csvpath=folder/'TRAIN_imagewise_input_human.csv'
    with csvpath.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    result.update(task=task,classes=list(cap.classes),registration=bind(REG),objective_registration=bind(OBJECTIVE),
        capsule=spec['manifest'],mapping_sha256=spec['head_sha256'],SNN_checkpoint_sha256=spec['SNN_checkpoint_sha256'],
        ownTRAIN_signature=fold['train_signature'],all_human_observations_retained=True,
        unique_physical_input_programs=len(groups),identical_program_groups=duplicates,
        class_noise_prefix_cells=cells,all_confusion_coordinates=confusions,noise_temporal_summaries=temporal,
        within_noise_image_associations=relations,arrays=bind(arrays),imagewise_CSV=bind(csvpath),
        exported_individual_human_rows=False,physical_schedule_one_full_image_replay_verified=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    save(folder/'report.json',result);return result


def run(output):
    cpu,tick=time.process_time(),time.monotonic();reg=read(REG)
    if bind(OBJECTIVE)!=reg['objective_registration'] or bind(JOBS)!=reg['jobs_manifest']:raise ValueError('Original registration/run bindings changed')
    for p,h in reg['source_sha256'].items():
        if sha(ROOT/p)!=h:raise ValueError('Audit source changed after registration')
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every audit attempt')
    output.mkdir(parents=True)
    reports={}
    for task,spec in reg['tasks'].items():
        result=task_audit(task,spec,output/task);reports[task]=bind(output/task/'report.json')
        print(json.dumps(dict(task=task,status=result['status'],images=result['images'],human_rows=result['human_TRAIN_rows'])),flush=True)
    summary=dict(schema='goal32_frozen_input_TRAIN_audit_v1',status='complete_fixed_diagnostic_no_selection',
        registration=bind(REG),tasks=reports,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,new_fits=0,new_native_paths=0,held_outcomes_used=False,
        original_sources_unchanged=True,model_selected=False,goal_complete=False)
    save(output/'report.json',summary);return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','run']);p.add_argument('--output',type=Path)
    a=p.parse_args();result=register() if a.action=='register' else run(a.output)
    print(json.dumps(dict(status=result['status'])))
