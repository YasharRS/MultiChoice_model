"""Describe frozen sensory versus native evidence on the same human stimuli.

No decoder, circuit or report parameters are selected/fitted. Every temporal
prefix is reported; these TEST diagnostics are not a selection rule or an
information bound. Pooled human/model correlations are descriptive.
"""
from pathlib import Path
from collections import defaultdict
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from bridge.evidence_capsule import EvidenceCapsule
from tools.benchmark_human_image_relations import rho,centered


def measures(evidence,window_ms=1000.,prefix=30):
    e=np.asarray(evidence,float)
    if (e.ndim!=3 or e.shape[1]!=30 or e.shape[2]<2 or not np.isfinite(e).all() or np.any(e<0)
            or prefix not in (5,10,15,20,25,30) or not np.isfinite(window_ms) or window_ms<=0):
        raise ValueError('Nonnegative thirty-bin evidence and an ordered registered prefix required')
    lengths=np.diff(np.rint(np.linspace(50,50+window_ms,31)/.1)*.1)[:prefix]
    if np.any(lengths<=0):raise ValueError('Each evidence bin must occupy a positive physical time interval')
    rates=np.einsum('ntk,t->nk',e[:,:prefix],lengths)/lengths.sum()
    top=np.partition(rates,-2,axis=1);largest=top[:,-1];runner=top[:,-2]
    unique=(largest>1e-12)&(np.isclose(rates,largest[:,None],rtol=1e-8,atol=1e-12).sum(axis=1)==1)
    return dict(choice=np.where(unique,np.argmax(rates,axis=1),-1),gap_hz=largest-runner,
                rate_sum_hz=rates.sum(axis=1),zero=np.all(e[:,:prefix]==0,axis=(1,2)))


def correlation(images,predictor,outcome):
    selected=[r for r in images if r.get(predictor) is not None and r.get(outcome) is not None]
    x=np.array([r[predictor] for r in selected],float);y=np.array([r[outcome] for r in selected],float)
    groups=np.array([str((r['label'],r['noise_level'])) for r in selected])
    return dict(images=len(selected),overall=rho(x,y),within_class_noise=rho(centered(x,groups),centered(y,groups)))


def run(jobs_path,bank_path,human_root,pooled_fit_path,output):
    jobs_path,bank_path,human_root,pooled_fit_path,output=map(Path,(jobs_path,bank_path,human_root,pooled_fit_path,output))
    if output.exists():raise FileExistsError('Keep each diagnostic and its native/human lineage immutable')
    manifest,bank,pooled=read(jobs_path),read(bank_path),read(pooled_fit_path)
    if (bank.get('schema')!='robust_wang_full_repeated_bank_v1' or bank.get('status')!='verified'
            or pooled.get('status')!='converged' or len(bank['jobs'])!=1):raise ValueError('Verified full R10 bank and converged descriptive pooled refit required')
    entry=bank['jobs'][0];task=entry['task'];job=next(j for j in manifest['jobs'] if j['tasks']==[task])
    if (pooled['binding']['bank_sha256']!=sha(bank_path) or pooled['task']!=task
            or sha(entry['endpoint_path'])!=entry['endpoint_sha256']):raise ValueError('Pooled fit/native bank differs')
    for key,name in [('cohort_sha256','cohort.json'),('trials_sha256','trials.csv')]:
        if pooled['binding'][key]!=sha(human_root/name):raise ValueError('Human data changed')
    origin=Path(job['evidence_origin_manifest'])
    if sha(origin)!=job['evidence_origin_manifest_sha256']:raise ValueError('Frozen sensory data changed')
    capsule=EvidenceCapsule(origin.parent,sha(origin),task,job['expected_checkpoint_sha256'][task])
    case=entry['locked_candidate']['evidence_case'];setting=entry['locked_candidate']
    if (job['kernel_slug'] not in {r['ref'] for r in bank['inputs']}
            or capsule.cases[case]['mapping_sha256']!=setting['mapping_sha256']):
        raise ValueError('Sensory source job or frozen mapping differs from the actual native bank')
    if setting['contrast']!=1.:raise ValueError('This diagnostic uses the actual unmodified contrast1 reference')
    evidence=capsule.arrays[case]['test_noisy']*capsule.gain_hz(case,setting['gain'])
    human=defaultdict(list);native=defaultdict(list)
    for r in load_rows(human_root,task):human[r['source_id'],float(r['noise_level'])].append(r)
    for r in read_endpoints(entry['endpoint_path']):
        if r['noise_level']>0:native[r['source_id'],float(r['noise_level'])].append(r)
    model={(r['source_id'],float(r['noise_level'])):r['model'] for r in pooled['diagnostics']['images']}
    images=[]
    for item in capsule.samples['test_noisy']:
        key=item['source_id'],item['noise_level'];h=human[key];n=native[key];valid=[r for r in n if r['choice']>=0]
        if len(h)!=20 or len(n)!=10 or any(r['label']!=item['label'] for r in n):raise ValueError('Actual human/native/sensory image alignment differs')
        images.append(dict(source_id=key[0],noise_level=key[1],label=item['label'],
            human_C=float(np.mean([r['confidence_0_100'] for r in h])),human_DT=float(np.mean([r['decision_time_s'] for r in h])),
            human_RT=float(np.mean([r['reaction_time_s'] for r in h])),human_accuracy=float(np.mean([r['correct'] for r in h])),
            native_accuracy=float(np.mean([r['choice']==item['label'] for r in n])),
            native_gap=None if not valid else float(np.mean([r['gap_hz'] for r in valid])),
            native_latency=None if not valid else float(np.mean([r['L_s'] for r in valid])),
            model_C=model[key]['C']))
    records=[]
    for prefix in (5,10,15,20,25,30):
        values=measures(evidence,setting['window_ms'],prefix)
        rows=[dict(row,input_gap=float(values['gap_hz'][i]),input_strength=float(values['rate_sum_hz'][i])) for i,row in enumerate(images)]
        records.append(dict(prefix_bins=prefix,accuracy=float(np.mean(values['choice']==np.array([r['label'] for r in images]))),
            undefined_input_choices=int(np.sum(values['choice']<0)),zero_evidence_images=int(values['zero'].sum()),
            input_gap_human_C=correlation(rows,'input_gap','human_C'),input_strength_human_C=correlation(rows,'input_strength','human_C'),
            input_strength_human_DT=correlation(rows,'input_strength','human_DT'),input_strength_human_RT=correlation(rows,'input_strength','human_RT'),
            input_gap_native_gap=correlation(rows,'input_gap','native_gap')))
    result=dict(schema='frozen_input_human_native_relationships_v1',status='complete',task=task,case=case,
        prefixes=records,native_gap_human_C=correlation(images,'native_gap','human_C'),
        model_C_human_C=correlation(images,'model_C','human_C'),native_latency_human_DT=correlation(images,'native_latency','human_DT'),
        images=images,jobs_sha256=sha(jobs_path),bank_sha256=sha(bank_path),pooled_fit_sha256=sha(pooled_fit_path),
        evidence_manifest_sha256=sha(origin),cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        checkpoint_sha256=job['expected_checkpoint_sha256'][task],mapping_sha256=capsule.cases[case]['mapping_sha256'],
        new_neural_simulations=0,new_calibration_fits=0,parameters_selected=False,goal_achieved=False,
        interpretation='Descriptive diagnostics on already-used visual TEST/human stimuli; not selection, cross-validation or an SNN information bound. All six ordinal prefixes are reported. Strength/gap use physical bin durations and global TRAIN scaling; there is no image normalization. Old full-reference gated threshold policy stays unchanged.')
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs-path','bank-path','human-root','pooled-fit-path','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();r=run(a.jobs_path,a.bank_path,a.human_root,a.pooled_fit_path,a.output)
    print(json.dumps(dict(task=r['task'],prefix30=r['prefixes'][-1],native_gap_human_C=r['native_gap_human_C'],model_C_human_C=r['model_C_human_C'])))
