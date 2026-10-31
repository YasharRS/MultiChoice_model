"""Conditional visual-TRAIN CV of class gains and causal evidence envelopes.

Previously fitted source-fold Ridge weights and their fixed TRAIN-selected
regularization are reused, never fitted to held-out rows. New normalization
uses each fold's TRAIN only. These are conditional development estimates,
not a fresh unbiased validation set or a human fit.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,itertools,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha,fingerprint
from bridge.augmented_data import load_augmented
from bridge.augmented_evidence import drive,MODES,RobustEvidenceModel
from bridge.temporal_evidence import TemporalEvidenceModel
from bridge.causal_calibration import BETAS,POWERS,raw_sparse,class_scales,calibrate,clean_scale,CausalCalibratedEvidenceModel
from bridge.evidence import evidence_metrics
from tools.fit_augmented_connectors import source_folds,LEVELS,PREFIXES
from tools.cpu_fit_slots import reserve


def require(condition,message):
    if not condition:raise ValueError(message)


def cached_fold(folder,report,data,folds,assignment,number,value,temporal):
    path=Path(folder)/'folds'/f'lambda-{value:g}-f{number}.json';record=read(path);weights_path=path.with_suffix('.npz')
    expected=fingerprint(dict(binding=report['binding'],fold=number,lambda_value=value,assignment=assignment))
    train=np.flatnonzero(folds!=number)
    require(record['input_sha256']==expected and record['status']=='converged' and
        record['training_rows']==len(train) and record['effective_sum_loss_alpha']==value*len(train)
        and sha(weights_path)==record['model_sha256'],'Cached fold inputs, convergence or weight hash differ')
    require(all(r['istop'] in (1,2) for r in record['linear_fits']),'Cached Ridge fit did not converge')
    # The old runner used one .json path for the model metadata and completed
    # CV record. Recover its intact arrays through the record's exact hash and
    # original input binding; never overwrite the old record or infer fitting
    # provenance from array dimensions alone.
    with np.load(weights_path,allow_pickle=False) as arrays:w=arrays['weights'].copy();rms=arrays['rms'].copy()
    f=data['matrices']['times'].shape[1];k=len(data['classes'])
    require(w.shape==((30,k,f) if temporal else (k,f)) and rms.shape==((30,f) if temporal else (f,))
        and np.isfinite(w).all() and np.isfinite(rms).all() and np.all(rms>0),'Cached mapping arrays malformed')
    return w,rms,record,dict(path=str(weights_path.resolve()),sha256=sha(weights_path),record_path=str(path.resolve()),record_sha256=sha(path),input_sha256=expected,
        recovery='Original weights/RMS plus converged input-bound CV record; no refit and no overwritten source files')


def metrics(evidence,rows,k,scale):
    labels=np.array([r['label'] for r in rows]);noise=np.array([r['noise_level'] for r in rows]);by_noise={};strength={}
    for level in LEVELS:
        selected=noise==level;e=evidence[selected];y=labels[selected];parts={}
        for prefix in PREFIXES:
            score=evidence_metrics(e,y,k,prefix);score.pop('choices');parts[str(prefix)]=score
        late=evidence_metrics(e[:,25:],y,k,5);late.pop('choices');parts['late_support']=late;by_noise[str(level)]=parts
        integrated=e.sum(axis=1);truth=integrated[np.arange(len(y)),y]
        others=integrated.copy();others[np.arange(len(y)),y]=-np.inf
        total=e.sum();early=e[:,:10].sum()
        strength[str(level)]=dict(mean_reference_rate_hz=float(e.mean()*40/scale),maximum_reference_rate_hz=float(e.max()*40/scale),
            correct_margin_mean=float(np.mean(truth-others.max(axis=1))/scale),early_evidence_fraction=float(early/total) if total else 0.)
    noisy=[by_noise[str(level)]['30'] for level in LEVELS[1:]]
    return dict(by_noise=by_noise,strength_by_noise=strength,
        noisy_balanced_accuracy=float(np.mean([s['balanced_accuracy'] for s in noisy])),noisy_recall=np.mean([s['recall'] for s in noisy],axis=0).tolist(),
        clean_balanced_accuracy=by_noise['0.0']['30']['balanced_accuracy'],
        late_support_balanced_accuracy=float(np.mean([by_noise[str(level)]['late_support']['balanced_accuracy'] for level in LEVELS[1:]])),
        late_support_recall=np.mean([by_noise[str(level)]['late_support']['recall'] for level in LEVELS[1:]],axis=0).tolist(),
        gain8_max_step_probability=float(evidence.max()*40*8/scale*.0001))


def choose_nominees(candidates,k):
    eligible=[c for c in candidates if c['status']=='complete' and c['noisy_balanced_accuracy']>1/k and min(c['noisy_recall'])>0 and c['gain8_max_step_probability']<=1]
    if not eligible:return []
    simpler=lambda c:(c['class_rms_beta'],c['time_power'],c['base_parameters'],c['mode']!='instant',c['id'])
    reference=next((c for c in candidates if c.get('reference_input')),None)
    balanced=[c for c in eligible if reference is None or c['noisy_balanced_accuracy']>=reference['noisy_balanced_accuracy']-.01]
    if k==3 and balanced:
        best=min(balanced,key=lambda c:(-min(c['noisy_recall']),-c['noisy_balanced_accuracy'],*simpler(c)))
        first_reason='Strongest weakest-class recall with integrated balanced accuracy no more than1point below fixed reference; targets cow/dog loss without forcing per-image balance'
    else:
        best=min(eligible,key=lambda c:(-c['noisy_balanced_accuracy'],*simpler(c)));first_reason='Highest conditional noisy-TRAIN integrated balanced accuracy'
    remaining=[c for c in eligible if c['base_case']!=best['base_case']]
    late=min(remaining or eligible,key=lambda c:(-c['late_support_balanced_accuracy'],*simpler(c)))
    second_reason=('Distinct-base candidate' if remaining else 'Alternative setting within the sole eligible base')+' with strongest late instantaneous support; compatibility hypothesis for recurrent integration'
    return [dict(best,nomination_reason=first_reason)]+([] if late['id']==best['id'] else [dict(late,nomination_reason=second_reason)])


def run(bank_path,task,output,seconds=2700):
    bank_path,output=map(Path,(bank_path,output))
    if output.exists():raise FileExistsError('Preserve every TRAIN calibration study')
    require(0<seconds<=2700,'Keep local stage within45 minutes/task');started=time.monotonic();deadline=started+seconds
    source=read(bank_path);spec=source['tasks'][task];k=len(spec['classes']);output.mkdir(parents=True)
    protocol=dict(schema='conditional_causal_train_calibration_v1',task=task,bank=str(bank_path.resolve()),bank_sha256=sha(bank_path),
        class_rms_betas=BETAS,time_powers=POWERS,modes=MODES,seed=0,code_sha256=sha(__file__),model_code_sha256=sha(ROOT/'bridge/causal_calibration.py'),
        scope='Conditional extensions of previously selected visual-TRAIN models and regularization; not fresh unbiased CV. All new gains and clean scales fitted only in each training fold.',
        uses_test_features=False,uses_test_labels=False,uses_human_data=False,snn_training=False,new_ridge_fits=0,
        checkpoint_sha256=spec['checkpoint_sha256'],parameter_sha256=spec['parameter_sha256'],
        nomination='K3: strongest worst-class recall with1point balanced-accuracy floor against reference. K4: highest integrated balanced accuracy. Second: distinct base with strongest late support. This is not a human-fit acceptance rule.',
        neural_time_interpretation='30 ordinal SNN bins; neural embedding is not experimental display duration or human RT',
        zero_evidence='Zero additional drive',normalization='Static TRAIN-derived class gains; no image/noise-specific total normalization',
        literature=[dict(url='https://elifesciences.org/articles/84045',role='Motivates testing early and late temporal contributions; our static-image SNN timing is an assumption, not a reproduction of their DSS experiment'),
            dict(url='https://doi.org/10.1523/JNEUROSCI.3733-05.2006',role='Recurrent integration depends on circuit/input timescales; the new class-gain and ramp rules are our hypotheses, not claimed paper methods')])
    write(output/'protocol.json',protocol);all_candidates=[];source_records=[]
    def check(**details):
        if time.monotonic()>=deadline-20:raise TimeoutError('TRAIN study budget; completed folds retained')
        value=dict(status='running',task=task,phase='conditional_causal_train_cv',elapsed_seconds=time.monotonic()-started,remaining_seconds=deadline-time.monotonic(),**details)
        write(output/'progress.json',value);print('CAUSAL_TRAIN '+json.dumps(value),flush=True)
    for name,case in spec['cases'].items():
        check(base_case=name);binding=case['training_binding'];folder=Path(binding['report_path']).parent
        require(sha(binding['report_path'])==binding['report_sha256'] and sha(binding['train_proof_path'])==binding['train_proof_sha256'],'Original visual-TRAIN report/proof changed')
        report=read(binding['report_path']);data=load_augmented(binding['train_proof_path'],task,case['threshold']);rows=data['rows'];fold,assignment=source_folds(rows,k)
        require(data['provenance']['checkpoint_sha256']==spec['checkpoint_sha256'] and data['provenance']['parameter_sha256']==spec['parameter_sha256'],'SNN identity changed')
        require(report['binding']['proof_sha256']==sha(binding['train_proof_path']) and report['status']=='complete','Complete original TRAIN confirmation required')
        value=case['lambda_value'];temporal=case.get('temporal',False);case_dir=output/name;case_dir.mkdir()
        write(case_dir/'source_folds.json',dict(source_assignment=assignment,seed=0,grouped_noise_derivatives=True))
        configs=[dict(id=f'{name}__{mode}__b{beta:g}__p{power:g}',base_case=name,mode=mode,class_rms_beta=beta,time_power=power,
            base_parameters=report['selected']['parameters'],lambda_value=value,
            reference_input=name=='reference-global-temporal' and mode==case['drive_mode'] and beta==0 and power==0,
            folds=[]) for mode,beta,power in itertools.product(MODES,BETAS,POWERS)]
        for number in range(5):
            check(base_case=name,fold=number);train=np.flatnonzero(fold!=number);valid=np.flatnonzero(fold==number)
            w,rms,old,record=cached_fold(folder,report,data,fold,assignment,number,value,temporal)
            raw=raw_sparse(w,rms,temporal,data,np.arange(len(rows)));tr=[rows[i] for i in train];vr=[rows[i] for i in valid]
            raw_path=case_dir/f'fold{number}_raw_valid.npz';np.savez_compressed(raw_path,raw=raw[valid],indices=valid)
            record.update(raw_valid=str(raw_path.resolve()),raw_valid_sha256=sha(raw_path),training_sources_sha256=fingerprint(sorted({r['source_id'] for r in tr})))
            for mode in MODES:
                train_base=drive(raw[train],mode);normal={beta:class_scales(train_base,tr,beta) for beta in BETAS}
                for config in [c for c in configs if c['mode']==mode]:
                    check(base_case=name,fold=number,configuration=config['id']);gains,class_rms=normal[config['class_rms_beta']]
                    transformed_train=calibrate(raw[train],mode,gains,config['time_power']);scale=clean_scale(transformed_train,tr)
                    transformed=calibrate(raw[valid],mode,gains,config['time_power']);score=metrics(transformed,vr,k,scale)
                    if config['class_rms_beta']==0 and config['time_power']==0:
                        expected=old['metrics'][mode]
                        require(abs(score['noisy_balanced_accuracy']-expected['noisy_balanced_accuracy'])<1e-12 and
                            abs(score['clean_balanced_accuracy']-expected['clean_balanced_accuracy'])<1e-12 and
                            np.allclose(score['noisy_recall'],expected['noisy_recall'],rtol=0,atol=1e-12),'Identity calibration no longer reproduces previous fold predictions')
                    config['folds'].append(dict(fold=number,status='derived_from_converged_fold',class_scales=gains.tolist(),class_rms=class_rms.tolist(),positive_scale95=scale,metrics=score))
            write(case_dir/f'fold{number}_source.json',record)
            write(case_dir/'partial.json',dict(status='partial',candidates=configs))
        for config in configs:
            scores=[f['metrics'] for f in config['folds']];config.update(status='complete',
                noisy_balanced_accuracy=float(np.mean([s['noisy_balanced_accuracy'] for s in scores])),
                noisy_recall=np.mean([s['noisy_recall'] for s in scores],axis=0).tolist(),
                clean_balanced_accuracy=float(np.mean([s['clean_balanced_accuracy'] for s in scores])),
                late_support_balanced_accuracy=float(np.mean([s['late_support_balanced_accuracy'] for s in scores])),
                late_support_recall=np.mean([s['late_support_recall'] for s in scores],axis=0).tolist(),
                gain8_max_step_probability=max(s['gain8_max_step_probability'] for s in scores))
        all_candidates.extend(configs);write(case_dir/'comparison.json',dict(status='complete',candidates=configs,identity_reproduced=True))
        source_records.append(dict(base_case=name,training_report=binding['report_path'],training_report_sha256=binding['report_sha256'],proof=binding['train_proof_path'],proof_sha256=binding['train_proof_sha256']))
        del raw,data
    nominees=choose_nominees(all_candidates,k);exports=[]
    for nominee in nominees:
        name=nominee['base_case'];case=spec['cases'][name];check(base_case=name,phase_detail='full_visual_train_normalization')
        data=load_augmented(case['training_binding']['train_proof_path'],task,case['threshold']);base_path=bank_path.parent/case['mapping_relative_path']
        require(sha(base_path)==case['mapping_sha256'],'Full-TRAIN base mapping changed')
        base=(TemporalEvidenceModel if case.get('temporal',False) else RobustEvidenceModel).load(base_path)
        raw=raw_sparse(base.weights,base.rms,base.temporal,data,np.arange(len(data['rows'])));gains,rms=class_scales(drive(raw,nominee['mode']),data['rows'],nominee['class_rms_beta'])
        e=calibrate(raw,nominee['mode'],gains,nominee['time_power']);scale=clean_scale(e,data['rows'])
        fit_manifest=dict(base.fit_manifest,drive_mode=nominee['mode'],class_rms_beta=nominee['class_rms_beta'],time_power=nominee['time_power'],
            class_rms=rms.tolist(),base_case=name,base_mapping_sha256=sha(base_path),base_metadata_sha256=sha(base_path.with_suffix('.json')),
            conditional_cv_protocol_sha256=sha(output/'protocol.json'),normalization_source='All visual TRAIN only after selection; clean TRAIN only for positive95 scale')
        model=CausalCalibratedEvidenceModel(base.classes,base.representation,base.temporal,base.weights.copy(),base.rms.copy(),gains,scale,fit_manifest,base.alpha)
        path=output/'models'/(nominee['id']+'.npz');model.save(path);reloaded=CausalCalibratedEvidenceModel.load(path)
        require(np.array_equal(reloaded.weights,base.weights) and np.array_equal(reloaded.rms,base.rms),'Underlying Ridge weights or feature RMS changed')
        require(np.allclose(reloaded.sparse_transform(data,np.arange(min(10,len(data['rows'])))),e[:10],rtol=1e-12,atol=1e-12),'Saved calibrated mapping differs')
        exports.append(dict(id=nominee['id'],reason=nominee['nomination_reason'],path=str(path.resolve()),sha256=sha(path),metadata_sha256=sha(path.with_suffix('.json')),class_scales=gains.tolist(),positive_scale95=scale))
        del raw,data
    result=dict(protocol,status='complete',candidates=all_candidates,nominees=nominees,exports=exports,sources=source_records,
        identity_predictions_reproduced=True,wall_seconds=time.monotonic()-started,human_fit_complete=False,goal_complete=False)
    write(output/'comparison.json',result);write(output/'progress.json',dict(status='complete',task=task,phase='conditional_causal_train_cv',candidates_done=len(all_candidates),wall_seconds=result['wall_seconds']))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-path','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--task',choices=('3class','4class'),required=True);parser.add_argument('--seconds',type=float,default=2700);a=parser.parse_args()
    try:
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=a.seconds):r=run(a.bank_path,a.task,a.output,a.seconds)
    except Exception as exc:
        if not isinstance(exc,FileExistsError) and a.output.exists():write(a.output/'progress.json',dict(status='failed_or_incomplete',task=a.task,error=type(exc).__name__+': '+str(exc)))
        raise
    print(json.dumps(dict(task=a.task,status=r['status'],candidates=len(r['candidates']),nominees=[v['id'] for v in r['nominees']],goal_complete=False)))
