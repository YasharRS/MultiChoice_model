"""One registered K4 ownTRAIN pilot; do not read any outer-held target file."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research.class_mix_bridge import fit,crossentropy,apply
from tools.seal_nmda_charge_image_review import read,meta
from tools.kaggle_parallel_vision import write_json
from tools.cpu_fit_slots import reserve


def run(registration):
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    for name,h in reg['source_sha256'].items():
        if meta(ROOT/name)['sha256']!=h:raise ValueError('Registered class-mix source changed')
    spec=reg['feature_plan'];plan=read(spec['path'])
    if meta(spec['path'])!=spec:raise ValueError('Frozen input/partition plan changed')
    context=next(c for c in plan['contexts'] if c['name']=='source_0');f=plan['features']
    if plan['task']!='4class' or f['classes']!=['car','cow','cup','pear']:raise ValueError('Wrong frozen task/class order')
    if (f['case_identity']!=reg['fixed_case_identity'] or f['fixed_visual_mapping']!=reg['fixed_visual_mapping']
            or f['original_visual_evidence_reproduced'] is not True
            or f['baseline_scale95']!=reg['fixed_scale95']):raise ValueError('Frozen SNN/visual-head/input identity changed')
    for key in ('phi','prior'):
        if meta(f[key]['path'])!=f[key]:raise ValueError('Frozen visual features/weights changed')
    if meta(context['targets']['path'])!=context['targets']:raise ValueError('Original ownTRAIN counts changed')
    phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False);prior=np.load(f['prior']['path'],allow_pickle=False)
    evidence=np.maximum(np.asarray(phi)@prior,0.)
    if evidence.shape!=(720,30,4):raise ValueError('Original30-bin spike-derived geometry required')
    inputs=np.sum(evidence*np.asarray(f['lengths_s'])[None,:,None],axis=1)
    with np.load(context['targets']['path'],allow_pickle=False) as targets:
        full,tr,va=targets['full'],targets['inner_train'],targets['inner_valid']
    out=Path(reg['output'])
    if out.exists():raise FileExistsError('Inspect existing fitter/result, do not duplicate')
    out.mkdir(parents=True)
    record=dict(schema='K4_ownTRAIN_postrectification_class_mix_pilot_v29',status='running',
        registration=meta(registration),feature_plan=spec,context='source_0',train_signature=context['train_signature'],
        partition_signatures=context['inner_partitions'],attempts=[],held_human_outcomes_used=False,
        Wang_simulated=False,SNN_retrained=False,native_scale95_unchanged=f['baseline_scale95'],
        CPU_loss_fractions_not_Wang_input=True,raw_evidence_interface='evidence @ M',
        best_replaced=False,human_fit_accepted=False,goal_complete=False)
    def save():
        record.update(actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
        write_json(out/'result.json',record)
    values={a:[] for a in reg['alphas']};models=np.zeros((3,len(reg['alphas']),4,4))
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        for fold in range(3):
            for j,alpha in enumerate(reg['alphas']):
                attempt,m=fit(inputs,tr[fold],alpha,seconds=reg['attempt_seconds']);attempt['inner_fold']=fold
                if attempt['status']=='converged':
                    models[fold,j]=m;attempt['inner_valid_crossentropy']=crossentropy(m,inputs,va[fold]);values[alpha].append(attempt['inner_valid_crossentropy'])
                record['attempts'].append(attempt);np.savez_compressed(out/'inner_checkpoints.npz',weights=models)
                print('CLASS_MIX '+json.dumps(attempt),flush=True);save()
        eligible=[a for a in reg['alphas'] if len(values[a])==3]
        record['eligible_alphas']=eligible
        if not eligible:
            record['status']='invalid_all_regularizers';save();return record
        scores={a:float(np.mean(values[a])) for a in eligible};best=min(scores.values())
        alpha=max(a for a in eligible if scores[a]<=best+1e-12)
        final,m=fit(inputs,full,alpha,seconds=reg['attempt_seconds']);record.update(alpha=alpha,inner_scores=scores,final_attempt=final)
    if final['status']!='converged':record['status']='invalid_final_fit';save();return record
    old=float(np.mean([crossentropy(np.eye(4),inputs,va[i]) for i in range(3)]))
    improvement=1-scores[alpha]/old
    transformed=apply(evidence,m)
    later=evidence[:1].copy();later[:,15:]+=.123
    causal=bool(np.array_equal(apply(later,m)[:,:15],transformed[:1,:15]))
    maximum=float(transformed[full.sum(1)>0].max()*40*f['native_gain']/f['baseline_scale95']*.0001)
    np.savez_compressed(out/'matrix.npz',matrix=m,inner_weights=models)
    record.update(status='CPU_pilot_locked_independent_review_pending',matrix=meta(out/'matrix.npz'),
        reference_inner_crossentropy=old,relative_inner_loss_reduction=improvement,
        proposal_gate_passed=improvement>=reg['minimum_inner_improvement'] and maximum<=1. and causal,
        maximum_ownTRAIN_Poisson_step_probability=maximum,
        row_weights=m.tolist(),all_input_activity_preserved=True,
        fully_zero_input_stays_zero=bool(np.array_equal(apply(np.zeros_like(evidence[:1]),m),np.zeros_like(evidence[:1]))),
        temporal_order_preserved=causal,native_evidence_not_classifier_probabilities=True,
        no_claim_of_native_or_human_time_confidence_improvement=True)
    save();return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True)
    a=p.parse_args();r=run(a.registration);print(json.dumps(dict(status=r['status'],gate=r.get('proposal_gate_passed'))))
