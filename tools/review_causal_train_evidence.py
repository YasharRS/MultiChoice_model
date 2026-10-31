"""Reconstruct TRAIN-only normalization, conditional CV and exported mappings."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,csv,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.augmented_data import load_augmented
from bridge.augmented_evidence import RobustEvidenceModel
from bridge.temporal_evidence import TemporalEvidenceModel
from bridge.causal_calibration import CausalCalibratedEvidenceModel,raw_sparse
from tools.audit_causal_train_evidence import cached_fold,choose_nominees,require
from tools.fit_augmented_connectors import source_folds,LEVELS,PREFIXES


def independent_transform(raw,mode,gains,power):
    signed=raw if mode=='instant' else np.cumsum(raw,axis=1)
    return np.maximum(0.,signed)*np.asarray(gains)[None,None,:]*(np.arange(1,31)/30.)[None,:,None]**power


def independent_statistics(raw,rows,mode,beta,power):
    positive=np.maximum(raw if mode=='instant' else np.cumsum(raw,axis=1),0.)
    counts={}
    for row in rows:
        key=row['label'],row['noise_level'];counts[key]=counts.get(key,0)+1
    weights=np.array([1/(len(counts)*counts[r['label'],r['noise_level']]) for r in rows])
    rms=np.sqrt(np.sum(np.mean(positive**2,axis=1)*weights[:,None],axis=0))
    gains=np.ones(raw.shape[2]) if beta==0 else (np.exp(np.mean(np.log(rms)))/rms)**beta
    clean=np.array([r['noise_level']==0 for r in rows]);e=independent_transform(raw,mode,gains,power)[clean]
    scale=float(np.quantile(e[e>0],.95));return gains,rms,scale


def classification(values,labels,k):
    scores=values.sum(axis=1);top=scores.max(axis=1);valid=(top>0)&((scores==top[:,None]).sum(axis=1)==1)
    choice=np.where(valid,scores.argmax(axis=1),k);matrix=np.zeros((k,k+1),dtype=int)
    for label,prediction in zip(labels,choice):matrix[label,prediction]+=1
    recall=matrix[np.arange(k),np.arange(k)]/matrix.sum(axis=1)
    return dict(balanced_accuracy=float(recall.mean()),recall=recall.tolist(),confusion_matrix=matrix.tolist(),unresolved=int((~valid).sum()))


def check_metrics(e,rows,scale,saved,k):
    noise=np.array([r['noise_level'] for r in rows]);labels=np.array([r['label'] for r in rows]);scores=[];late=[]
    for level in LEVELS:
        a=e[noise==level];y=labels[noise==level]
        for prefix in PREFIXES:
            expected=classification(a[:,:prefix],y,k);actual=saved['by_noise'][str(level)][str(prefix)]
            require(expected['confusion_matrix']==actual['confusion_matrix'] and expected['unresolved']==actual['unresolved'] and
                np.allclose(expected['recall'],actual['recall'],atol=1e-12,rtol=0),'Conditional prefix classification changed')
            if prefix==30 and level>0:scores.append(expected)
        expected=classification(a[:,25:],y,k);require(expected['confusion_matrix']==saved['by_noise'][str(level)]['late_support']['confusion_matrix'],'Late support changed')
        if level>0:late.append(expected)
    require(abs(np.mean([r['balanced_accuracy'] for r in scores])-saved['noisy_balanced_accuracy'])<1e-12 and
        np.allclose(np.mean([r['recall'] for r in scores],axis=0),saved['noisy_recall'],atol=1e-12,rtol=0),'Conditional aggregate changed')
    require(abs(np.mean([r['balanced_accuracy'] for r in late])-saved['late_support_balanced_accuracy'])<1e-12,'Late-support aggregate changed')
    require(abs(e.max()*40*8/scale*.0001-saved['gain8_max_step_probability'])<1e-12,'Actual rate domain changed')


def verify(folder,output):
    folder,output=map(Path,(folder,output))
    if output.exists():raise FileExistsError('Preserve each independent TRAIN review')
    path=folder/'comparison.json';result=read(path);task=result['task'];k=int(task[0]);bank_path=Path(result['bank']);bank=read(bank_path);spec=bank['tasks'][task]
    require(result['schema']=='conditional_causal_train_calibration_v1' and result['status']=='complete' and result['bank_sha256']==sha(bank_path),
        'Complete unchanged conditional study required')
    require(result['code_sha256']==sha(ROOT/'tools/audit_causal_train_evidence.py') and result['model_code_sha256']==sha(ROOT/'bridge/causal_calibration.py'),
        'Normalization code changed')
    require(not any(result[key] for key in ('uses_test_features','uses_test_labels','uses_human_data','snn_training')) and result['new_ridge_fits']==0,'TRAIN-only frozen-weight scope changed')
    targets={c['id']:c for c in result['nominees']};reference=next(c for c in result['candidates'] if c['reference_input']);targets[reference['id']]=reference
    curves={key:{str(n):dict(true=np.zeros(30),other=np.zeros(30),n=0) for n in (.68,.92)} for key in targets}
    checked=0;source_models=[]
    for name,case in spec['cases'].items():
        binding=case['training_binding'];report=read(binding['report_path']);source_folder=Path(binding['report_path']).parent
        require(sha(binding['report_path'])==binding['report_sha256'] and sha(binding['train_proof_path'])==binding['train_proof_sha256'],'Original TRAIN source changed')
        data=load_augmented(binding['train_proof_path'],task,case['threshold']);rows=data['rows'];folds,assignment=source_folds(rows,k)
        candidates=[c for c in result['candidates'] if c['base_case']==name]
        require(len(candidates)==18 and len({c['id'] for c in candidates})==18,'Conditional settings omitted or duplicated')
        for number in range(5):
            weights,rms,old,original=cached_fold(source_folder,report,data,folds,assignment,number,case['lambda_value'],case.get('temporal',False))
            cached=read(folder/name/f'fold{number}_source.json');require(cached['sha256']==original['sha256'] and cached['input_sha256']==original['input_sha256'],'Source-fold model changed')
            raw=raw_sparse(weights,rms,case.get('temporal',False),data,np.arange(len(rows)));train=np.flatnonzero(folds!=number);valid=np.flatnonzero(folds==number)
            tr=[rows[i] for i in train];vr=[rows[i] for i in valid]
            require({r['source_id'] for r in tr}.isdisjoint({r['source_id'] for r in vr}),'Visual source leaked between folds')
            require(sha(cached['raw_valid'])==cached['raw_valid_sha256'],'Derived signed evidence changed')
            with np.load(cached['raw_valid'],allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive['indices'],valid);np.testing.assert_allclose(archive['raw'],raw[valid],rtol=0,atol=1e-12)
            for candidate in candidates:
                require(candidate['status']=='complete' and len(candidate['folds'])==5,'A candidate has incomplete folds')
                part=next(f for f in candidate['folds'] if f['fold']==number)
                gains,class_rms,scale=independent_statistics(raw[train],tr,candidate['mode'],candidate['class_rms_beta'],candidate['time_power'])
                require(np.allclose(gains,part['class_scales'],atol=1e-12,rtol=1e-12) and
                    np.allclose(class_rms,part['class_rms'],atol=1e-12,rtol=1e-12) and abs(scale-part['positive_scale95'])<1e-12,
                    'Class gain or clean95 did not come from the same TRAIN fold')
                e=independent_transform(raw[valid],candidate['mode'],gains,candidate['time_power'])
                check_metrics(e,vr,scale,part['metrics'],k);checked+=1
                if candidate['id'] in targets:
                    hz=e*320/scale;y=np.array([r['label'] for r in vr]);noise=np.array([r['noise_level'] for r in vr])
                    truth=hz[np.arange(len(hz))[:,None],np.arange(30)[None,:],y[:,None]]
                    others=hz.copy();others[np.arange(len(hz))[:,None],np.arange(30)[None,:],y[:,None]]=-np.inf;other=others.max(axis=2)
                    for level in (.68,.92):
                        ids=noise==level;entry=curves[candidate['id']][str(level)];entry['true']+=truth[ids].sum(axis=0);entry['other']+=other[ids].sum(axis=0);entry['n']+=int(ids.sum())
        source_models.append(dict(base_case=name,folds=5,old_weight_hashes_verified=True));del raw,data
    for c in result['candidates']:
        metrics=[f['metrics'] for f in c['folds']]
        require(abs(c['noisy_balanced_accuracy']-np.mean([m['noisy_balanced_accuracy'] for m in metrics]))<1e-12 and
            np.allclose(c['noisy_recall'],np.mean([m['noisy_recall'] for m in metrics],axis=0),rtol=0,atol=1e-12),'Candidate aggregate changed')
        require(all(abs(c[key]-np.mean([m[key] for m in metrics]))<1e-12 for key in ('late_support_balanced_accuracy','clean_balanced_accuracy')) and
            np.allclose(c['late_support_recall'],np.mean([m['late_support_recall'] for m in metrics],axis=0),rtol=0,atol=1e-12) and
            abs(c['gain8_max_step_probability']-max(m['gain8_max_step_probability'] for m in metrics))<1e-12,'Candidate late/clean/domain aggregate changed')
    require([c['id'] for c in choose_nominees(result['candidates'],k)]==[c['id'] for c in result['nominees']],'Nomination differs from TRAIN-only protocol')
    exports=[]
    for saved in result['exports']:
        candidate=targets[saved['id']];case=spec['cases'][candidate['base_case']];p=Path(saved['path'])
        require(sha(p)==saved['sha256'] and sha(p.with_suffix('.json'))==saved['metadata_sha256'],'Selected mapping changed')
        model=CausalCalibratedEvidenceModel.load(p);base_path=bank_path.parent/case['mapping_relative_path']
        base=(TemporalEvidenceModel if case.get('temporal',False) else RobustEvidenceModel).load(base_path)
        require(sha(base_path)==case['mapping_sha256'] and np.array_equal(model.weights,base.weights) and np.array_equal(model.rms,base.rms),'Frozen Ridge weights changed')
        data=load_augmented(case['training_binding']['train_proof_path'],task,case['threshold']);raw=raw_sparse(base.weights,base.rms,base.temporal,data,np.arange(len(data['rows'])))
        gains,rms,scale=independent_statistics(raw,data['rows'],candidate['mode'],candidate['class_rms_beta'],candidate['time_power'])
        require(np.allclose(model.gains,gains,atol=1e-12,rtol=1e-12) and abs(model.positive_scale95-scale)<1e-12,'Full visual TRAIN normalization differs')
        e=independent_transform(raw,candidate['mode'],gains,candidate['time_power']);maxp=float(e.max()*320/scale*.0001)
        exports.append(dict(id=saved['id'],sha256=saved['sha256'],full_train_gain8_max_step_probability=maxp,full_train_gain8_valid=maxp<=1,
            original_ridge_weights_unchanged=True,training_rows=len(data['rows']),checkpoint_sha256=spec['checkpoint_sha256']))
        del raw,data
    output.mkdir(parents=True)
    normalized={key:{level:dict(true=(v['true']/v['n']).tolist(),other=(v['other']/v['n']).tolist(),n=v['n']) for level,v in values.items()} for key,values in curves.items()}
    proof=dict(schema='verified_conditional_causal_train_v1',task=task,status='verified',source=str(path.resolve()),source_sha256=sha(path),code_sha256=sha(__file__),
        fold_configurations_reconstructed=checked,base_cases=source_models,exports=exports,reference=reference,
        nominees=result['nominees'],input_curves=normalized,checkpoint_sha256=spec['checkpoint_sha256'],
        conditional_cv=True,human_data_used=False,test_data_used=False,new_neural_trials=0,new_ridge_fits=0,goal_complete=False)
    write(output/'verification.json',proof)
    with (output/'candidates.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=('id','noisy_balanced_accuracy','late_support_balanced_accuracy','noisy_recall','gain8_max_step_probability')
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for c in result['candidates']:writer.writerow({key:c[key] for key in fields})
    plot(proof,output);return proof


def plot(proof,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none'})
    ids=list(proof['input_curves']);fig,axes=plt.subplots(2,len(ids),figsize=(4.4*len(ids),7),layout='constrained',sharey=True,squeeze=False)
    for col,key in enumerate(ids):
        for row,level in enumerate(('.68','.92')):
            level=str(float(level));record=proof['input_curves'][key][level];ax=axes[row,col];x=np.arange(1,31)
            ax.plot(x,record['true'],color='#1976a3',label='True class');ax.plot(x,record['other'],color='#c35735',label='Strongest alternative')
            ax.set(xlabel='Ordinal Conv3 bin',ylabel='Spike-derived sensory input (Hz; gain8)',title=key.replace('__',' /\n')+f'\nNoise {100*float(level):.0f}%');ax.grid(alpha=.2);ax.set_ylim(bottom=0)
    axes[0,0].legend();fig.suptitle(proof['task']+' | conditional visual-TRAIN evidence | SNN unchanged',fontsize=14)
    fig.supxlabel('Means on source-held-out visual TRAIN; fixed prior regularization. Gain and95th percentile are TRAIN-derived.\nNo per-image/noise normalization, no Wang simulation and no human fitting. Ordinal bins are not milliseconds.',fontsize=9)
    for suffix in ('png','svg'):fig.savefig(output/('input_dynamics.'+suffix),dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','output'):parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();r=verify(args.folder,args.output)
    print(json.dumps(dict(task=r['task'],status=r['status'],reconstructed=r['fold_configurations_reconstructed'],exports=r['exports'])))
