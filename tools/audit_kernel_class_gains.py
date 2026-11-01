"""Conditional TRAIN-only class-gain audit of frozen cumulative-kernel folds.

Reuse the previously selected, converged outer-fold models. Reconstruct only
their TRAIN responses and heldout visual-TRAIN responses; fit no Ridge weights,
read no TEST/human rows, and nominate no gain setting from these diagnostics.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from bridge.frozen_case_data import load_case
from bridge.cumulative_kernel import CumulativeKernelEvidenceModel,PREFIXES
from bridge.causal_calibration import BETAS,class_scales,clean_scale
from tools.fit_augmented_connectors import source_folds,LEVELS


def summarize(evidence,rows,k):
    """All metrics are visual evidence diagnostics, never human confidence."""
    by_noise={};labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows])
    for level in LEVELS:
        mask=noise==level;e=evidence[mask];truth=labels[mask];total=e.sum(1)
        unique=(total==total.max(1,keepdims=True)).sum(1)==1;choice=np.where(unique,total.argmax(1),k)
        matrix=np.zeros((k,k+1),dtype=int)
        for c in range(k):matrix[c]=np.bincount(choice[truth==c],minlength=k+1)
        recall=np.diag(matrix[:,:k])/matrix.sum(1);ordered=np.sort(total,axis=1);gap=ordered[:,-1]-ordered[:,-2]
        correct=unique&(choice==truth);other=total.copy();other[np.arange(len(truth)),truth]=-np.inf
        temporal={}
        for prefix in PREFIXES:
            scores=e[:,:prefix].sum(1);ok=(scores==scores.max(1,keepdims=True)).sum(1)==1;pred=scores.argmax(1)
            temporal[str(prefix)]=float(np.mean([np.mean(ok[truth==c]&(pred[truth==c]==c)) for c in range(k)]))
        by_noise[str(level)]=dict(n=len(truth),balanced_accuracy=float(recall.mean()),recall=recall.tolist(),
            response_frequencies=(matrix.sum(0)/len(truth)).tolist(),confusion_matrix=matrix.tolist(),unresolved=int((~unique).sum()),
            zero_evidence=int(np.sum(total.sum(1)==0)),prefix_balanced_accuracy=temporal,
            strength_and_unscaled_confidence_proxy=dict(mean_reference40hz_rate=float(e.mean()),
                positive_reference40hz_rate95=float(np.quantile(e[e>0],.95)) if np.any(e>0) else None,
                integrated_winner_runner_gap_mean=float(gap.mean()),
                integrated_gap_mean_correct=float(gap[correct].mean()) if np.any(correct) else None,
                integrated_gap_mean_incorrect=float(gap[~correct].mean()) if np.any(~correct) else None,
                integrated_true_vs_best_other_margin=float(np.mean(total[np.arange(len(truth)),truth]-other.max(1))),
                interpretation='TRAIN-scaled spike-derived input/gap diagnostics; no fitted human confidence or Wang rates'))
    return dict(by_noise=by_noise,clean_balanced_accuracy=by_noise['0.0']['balanced_accuracy'],
        mean_noisy_balanced_accuracy=float(np.mean([by_noise[str(n)]['balanced_accuracy'] for n in LEVELS[1:]])))


def run(phase,output,seconds=300):
    phase,output=Path(phase).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every fixed-gain audit')
    if not 0<seconds<=300:raise ValueError('At most five minutes in one single-thread process')
    output.mkdir(parents=True);started=time.monotonic();deadline=started+seconds
    protocol=dict(schema='conditional_kernel_class_gain_audit_v1',code_sha256=sha(__file__),
        kernel_code_sha256=sha(ROOT/'bridge/cumulative_kernel.py'),class_gain_code_sha256=sha(ROOT/'bridge/causal_calibration.py'),
        betas=list(BETAS),fit_gains_scope='Each outer fold TRAIN only; class/noise-balanced RMS of30bin rectified kernel evidence, clean plus five noisy TRAIN derivatives',
        current_cases=['trained','original','physical_initial'],new_Ridge_fits=0,new_neural_runs=0,TEST_or_human_rows_read=False,
        candidate_nomination=False,normalization='One fixed class gain per fold, geometric mean1; one clean-TRAIN positive95 global scale per beta. No per-image or per-noise normalization.',
        time_causality='A bin is multiplied only by the prefit constant for its class. Zero input remains zero.',
        scope='Conditional posthoc development diagnostic of previously audited models and frozen SNN choices; not newly nested gain selection or human fitting.',
        cpu_seconds_cap=seconds,maximum_threads=1)
    write(output/'protocol.json',protocol);cases={};budget_exhausted=False
    def check(**detail):
        if time.monotonic()>=deadline-8:raise TimeoutError('Five-minute audit limit; completed cases retained')
        p=dict(status='running',phase='TRAIN_kernel_fixed_gain_inference',elapsed_seconds=time.monotonic()-started,remaining_seconds=deadline-time.monotonic(),**detail)
        write(output/'progress.json',p);print('KERNEL_CLASS_GAIN '+json.dumps(p),flush=True)
    try:
        # Trained cases first: the current K3 imbalance is the immediate question.
        for case in ('trained','original','physical_initial'):
            for task in ('3class','4class'):
                check(task=task,case=case,stage='load_audited_TRAIN_only')
                source_path=phase/f'frozen_case_analysis_{task}_02/comparison.json';source=read(source_path);entry=source['cases'][case]
                review_path=Path(entry['review']);study=Path(entry['study']);report_path=study/'comparison.json';report=read(report_path);registered=read(study/'protocol.json')
                if sha(review_path)!=entry['review_sha256'] or read(review_path)['status']!='verified' or report['status']!='complete':
                    raise ValueError('Audited frozen case or converged study changed')
                if sha(study/'protocol.json')!=report['protocol_sha256']:raise ValueError('Original visual-TRAIN protocol changed')
                reps={f['selected']['representation'] for f in report['outer_folds']}
                if len(reps)!=1:raise ValueError('This bounded audit requires one representation across cached selected folds')
                representation=next(iter(reps));proof=registered['proofs'][representation]
                if sha(proof['path'])!=proof['sha256']:raise ValueError('Frozen TRAIN source proof changed')
                data=load_case(proof['path'],case,'train_augmented',representation);rows=data['rows'];k=len(data['classes']);folds,assignment=source_folds(rows,k)
                if any(r['split']!='train_augmented' for r in rows):raise ValueError('Only visual TRAIN rows allowed')
                saved_assignment=read(study/'source_folds.json')['source_assignment']
                if saved_assignment!=assignment or data['provenance']!=read(study/'full_refit/context.json')['data_provenance']:
                    raise ValueError('Cached source folds or frozen data identity changed')
                pooled={beta:np.empty((len(rows),30,k),dtype=np.float64) for beta in BETAS};fold_records=[]
                with np.load(study/'outer_predictions.npz',allow_pickle=False) as a:
                    archived_oof=a['selected'].copy();np.testing.assert_array_equal(a['folds'],folds)
                for selected in report['outer_folds']:
                    number=selected['fold'];check(task=task,case=case,fold=number,stage='reuse_converged_fold')
                    context_path=study/f'outer{number}/refit'/representation/'context.json';context=read(context_path);arrays_path=context_path.with_suffix('.npz')
                    if context['protocol_sha256']!=report['protocol_sha256'] or sha(arrays_path)!=context['arrays_sha256'] or context['data_provenance']!=data['provenance']:
                        raise ValueError('Original outer fold payload changed')
                    train=np.flatnonzero(folds!=number);valid=np.flatnonzero(folds==number)
                    candidate=next(i for i,c in enumerate(context['candidates']) if c['id']==selected['selected']['id'])
                    spec=context['candidates'][candidate]
                    if spec['status']!='converged' or spec['relative_residual']>1e-8:raise ValueError('Only converged saved Ridge weights allowed')
                    with np.load(arrays_path,allow_pickle=False) as a:
                        np.testing.assert_array_equal(a['training_indices'],train);np.testing.assert_array_equal(a['validation_indices'],valid)
                        model=CumulativeKernelEvidenceModel(tuple(data['classes']),representation,a['inverse_rms'].copy(),a['weights'][candidate].copy(),spec['gamma'],1.,{},0)
                        cached_prefix=a['prefix_scores'][candidate].copy()
                    train_sources={rows[i]['source_id'] for i in train};valid_sources={rows[i]['source_id'] for i in valid}
                    if train_sources&valid_sources or fingerprint(sorted(train_sources))!=context['training_sources_sha256'] or fingerprint(sorted(valid_sources))!=context['validation_sources_sha256']:
                        raise ValueError('Training/validation source separation changed')
                    raw=np.empty((len(rows),30,k),dtype=np.float64)
                    for start in range(0,len(rows),256):
                        check(task=task,case=case,fold=number,stage='TRAIN_only_inference',rows_done=start,rows_total=len(rows))
                        ids=np.arange(start,min(start+256,len(rows)));raw[ids]=model.sparse_transform(data,ids)
                    replay=np.cumsum(raw[valid],axis=1)[:,np.array(PREFIXES)-1]
                    np.testing.assert_allclose(replay,cached_prefix,rtol=1e-10,atol=1e-10)
                    np.testing.assert_allclose(replay,archived_oof[valid],rtol=1e-10,atol=1e-10)
                    records={};training_rows=[rows[i] for i in train]
                    for beta in BETAS:
                        gains,rms=class_scales(raw[train],training_rows,beta);train_e=raw[train]*gains[None,None,:]
                        scale=clean_scale(train_e,training_rows);calibrated=raw[valid]*gains[None,None,:]
                        if not np.isclose(np.exp(np.log(gains).mean()),1.,rtol=0,atol=1e-12):raise ValueError('Class-gain geometric mean changed')
                        np.testing.assert_array_equal(np.zeros((1,30,k))*gains,np.zeros((1,30,k)))
                        future=raw[valid].copy();future[:,15:]+=1
                        np.testing.assert_array_equal((future*gains)[:,:15],calibrated[:,:15])
                        pooled[beta][valid]=calibrated*40/scale
                        records[str(beta)]=dict(gains=gains.tolist(),TRAIN_class_rms=rms.tolist(),clean_TRAIN_positive95=scale)
                    fold_records.append(dict(fold=number,selected_kernel=dict(id=spec['id'],representation=representation,gamma=spec['gamma']),
                        context_sha256=sha(context_path),arrays_sha256=sha(arrays_path),training_sources_sha256=context['training_sources_sha256'],
                        validation_sources_sha256=context['validation_sources_sha256'],training_rows=len(train),validation_rows=len(valid),
                        scales=records,identity_replays_archived_OOF=True,zero_anchor=True,time_causality=True))
                scores={str(beta):summarize(e,rows,k) for beta,e in pooled.items()}
                key=task+'/'+case;case_result=dict(task=task,case=case,classes=data['classes'],representation=representation,
                    source_comparison_sha256=sha(source_path),review_sha256=sha(review_path),study_sha256=sha(report_path),
                    source_protocol_sha256=sha(study/'protocol.json'),proof_sha256=proof['sha256'],identity=entry['identity'],
                    folds=fold_records,metrics=scores,candidate_nomination=False,new_Ridge_fits=0)
                cases[key]=case_result;write(output/(task+'_'+case+'.json'),case_result)
                write(output/'partial.json',dict(status='partial',completed_cases=list(cases),new_Ridge_fits=0,new_neural_runs=0))
                del data,raw,pooled
    except TimeoutError:
        budget_exhausted=True
    result=dict(schema='conditional_kernel_class_gain_audit_v1',status='budget_limited_partial' if budget_exhausted else 'complete',
        protocol_sha256=sha(output/'protocol.json'),completed_cases=cases,expected_cases=6,new_Ridge_fits=0,new_neural_runs=0,
        TEST_or_human_rows_read=False,candidate_nomination=False,human_fit_accepted=False,goal_complete=False,wall_seconds=time.monotonic()-started)
    write(output/'comparison.json',result);write(output/'progress.json',dict(status=result['status'],completed_cases=list(cases),wall_seconds=result['wall_seconds']))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=300);args=p.parse_args();result=run(args.phase,args.output,args.seconds)
    print(json.dumps(dict(status=result['status'],completed_cases=list(result['completed_cases']),new_Ridge_fits=0)))
