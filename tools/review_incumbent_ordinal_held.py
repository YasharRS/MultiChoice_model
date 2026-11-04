"""Independent frozen one-fold confidence recount; no fit or held selection."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from behavioral.pilot.observation import quadrature
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.case_locked_readout import require_row_policy
from tools.review_population_gain import original_rows
from tools.review_mean_confidence_transfer import valid_C,weights,features
from tools.review_ordinal_confidence import hist,probabilities,raw_means,rps
from tools.review_incumbent_ordinal_transfer import read,sha,bind,bound,close,HEAD
from tools.kaggle_parallel_vision import write_json

TRAIN_SHA='07099b1b5f890268ba9b291952c8f308fed9ac75e2cc5beaf5874a2bacd70e34'


def held_humans(protocol,allowed):
    rows=[]
    with Path(protocol['dataset']['trials_path']).open(encoding='utf-8-sig',newline='') as stream:
        for raw in csv.DictReader(stream):
            if raw['task']!='4class' or raw['source_id'] not in allowed:continue
            row=dict(raw)
            for name in ('noise_level','decision_time_s','reaction_time_s','confidence_0_100'):
                row[name]=float(row[name]) if row[name] else float('nan')
            for name in ('true_label_vision','choice_vision'):row[name]=int(row[name]) if row[name] else -1
            for name in ('valid_choice','valid_DT','valid_RT','valid_C'):
                if row[name] not in ('True','False'):raise ValueError('Original endpoint masks changed')
                row[name]=row[name]=='True'
            rows.append(row)
    if len(rows)!=3200 or len({r['subject_id'] for r in rows})!=20 or {r['source_id'] for r in rows}!=allowed:
        raise ValueError('All3200 original held reports from20people/32sources required')
    return rows


def distribution(values,mass,levels):
    edges=np.linspace(0,100,levels+1)[1:-1]
    if not np.isfinite(values).all() or np.min(values)<0 or np.max(values)>100:raise ValueError('Invalid confidence report')
    bins=np.searchsorted(edges,np.asarray(values).ravel(),side='right')
    result=np.bincount(bins,weights=np.asarray(mass).ravel(),minlength=levels)
    return result/result.sum()


def review(fits,output):
    fits,output=Path(fits).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent held review')
    cpu,tick=time.process_time(),time.monotonic();comparison=read(fits/'comparison.json');reg=bound(comparison['registration'])
    proof=bound(reg['TRAIN_verification']);ledger=bound(reg['TRAIN_ledger']);trainreg=bound(reg['TRAIN_registration'])
    if (reg['TRAIN_verification']['sha256']!=TRAIN_SHA or proof['status']!='verified'
            or proof['producer']!=reg['TRAIN_ledger'] or proof['registration']!=reg['TRAIN_registration']
            or proof['held_scoring_performed'] or proof['original_held_outcomes_read']
            or reg['primary']!='ordinal3' or reg['secondary']!=['ordinal5']
            or comparison['locked_primary']!='ordinal3' or comparison['prespecified_secondary']!='ordinal5'
            or comparison['held_model_selection'] or comparison['new_fits'] or comparison['new_native_paths']
            or comparison['TRAIN_verification']!=reg['TRAIN_verification']
            or datetime.fromisoformat(reg['recorded_at'])<=datetime.fromisoformat(proof['verified_at'])):
        raise ValueError('Locked TRAIN proof/family roles must precede held scoring')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered held scorer source changed: '+name)
    models={name:bound(spec) for name,spec in reg['models'].items()}
    if reg['models']!={name:entry['model'] for name,entry in ledger['models'].items()}:
        raise ValueError('TRAIN model weights were replaced before held scoring')
    original=bound(reg['original_numeric_observer'])
    if reg['original_numeric_observer']!=ledger['original_numeric_observer']:raise ValueError('Original numeric/time observer changed')
    noimage=bound(reg['noimage_TRAIN']);protocol=bound(reg['protocol']);bank=bound(reg['native_bank'])
    if reg['noimage_TRAIN']!=ledger['noimage_model'] or sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:
        raise ValueError('TRAIN control or original human rows changed')
    fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    allowed=set(fold['validation_ids']);trainids=set(fold['train_ids'])
    if len(allowed)!=32 or allowed&trainids:raise ValueError('Original source split changed')
    train=original_rows(protocol,'4class',trainids,fold)
    if training_signature(train)!=proof['original_TRAIN_signature']:raise ValueError('Original TRAIN rows changed')
    human=held_humans(protocol,allowed);groups=sorted({(r['noise_level'],r['true_label_vision']) for r in human})
    if len(groups)!=20:raise ValueError('All20 original held class/noise conditions required')
    manifest_path=ROOT/'dist/kaggle_parallel_vision'/bank['run_id']/'jobs_manifest.json'
    if sha(manifest_path)!=bank['jobs_manifest_sha256'] or bind(reg['endpoint']['path'])!=reg['endpoint']:
        raise ValueError('Exact native R10 source/endpoint changed')
    manifest=read(manifest_path);expected={}
    for job in manifest['jobs']:
        if job['tasks']!=['4class']:continue
        for batch in job['native_plan']['batches']:
            for slot,item in enumerate(batch['items']):
                if item is not None and item.get('split')=='test_noisy' and item.get('source_id') in allowed:
                    expected[job['kernel_slug'],batch['index'],slot]=(item,batch['setting'])
    oldreg=bound(trainreg['old_registration']);native=[];seen=set();physical=set()
    with Path(reg['endpoint']['path']).open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['source_id'] not in allowed:continue
            path=row['physical_native_path'];identity=tuple(path[n] for n in ('ref','version','batch','slot','seed'))
            item,setting=expected[path['ref'],path['batch'],path['slot']]
            require_row_policy(row,oldreg['native_policy'])
            if (row['task']!='4class' or row['repeat'] not in range(10) or (row['index'],row['repeat']) in seen
                    or identity in physical or path['version']!=1 or path['seed']!=2026110201
                    or path['seed']!=row['native_seed'] or path['slot']!=row['slot'] or path['batch']!=row['batch']
                    or row['setting']!=setting or setting['mapping_sha256']!=HEAD
                    or any(row[n]!=item[n] for n in ('index','repeat','source_id','label','noise_level'))):
                raise ValueError('Original held native R10 physical path/input/readout changed')
            seen.add((row['index'],row['repeat']));physical.add(identity);native.append(row)
    images={r['index'] for r in native}
    if len(native)!=1600 or len(images)!=160 or seen!={(i,r) for i in images for r in range(10)}:
        raise ValueError('All160 held images need10 actual native paths')
    ids,x,nw=features(native);theta=np.asarray(original['calibration']['theta'])
    draws=100*expit(theta[4]+theta[5]*x[:,0,None]+theta[6]*quadrature(0)[None,:,2])
    numeric=np.array([np.average(draws[[j for j,i in enumerate(ids) if (native[i]['noise_level'],native[i]['label'])==g]].mean(1),
        weights=nw[[j for j,i in enumerate(ids) if (native[i]['noise_level'],native[i]['label'])==g]]) for g in groups])
    hm=raw_means(valid_C(human),groups)
    raw=dict(original_numeric=numeric,noimage=np.array([noimage['model'][str(g[0])]['C'] for g in groups]))
    categorical={};categorical_scores={};curves=bound(comparison['condition_curves'])
    for levels in (3,5):
        name='ordinal'+str(levels);model=models[name]
        close(reg['bins'][str(levels)],np.linspace(0,100,levels+1)[1:-1])
        h,_=hist(valid_C(human),groups,levels);p=probabilities(native,groups,model,levels);raw[name]=p@model['representatives']
        numeric_cats=[];control=[];crows=valid_C(train);cw=weights(crows,True)
        for g in groups:
            take=[j for j,i in enumerate(ids) if (native[i]['noise_level'],native[i]['label'])==g]
            numeric_cats.append(distribution(draws[take],np.repeat(nw[take]/64,64),levels))
            ti=[i for i,r in enumerate(crows) if r['noise_level']==g[0]]
            control.append(distribution(np.array([crows[i]['confidence_0_100'] for i in ti]),cw[ti],levels))
        probs=dict(human=h,original_numeric=np.asarray(numeric_cats),**{name:p},noimage=np.asarray(control))
        categorical[str(levels)]=probs;categorical_scores[str(levels)]={}
        for family,pred in probs.items():
            close(pred.sum(1),np.ones(20))
            if family!='human':
                score=dict(RPS=rps(h,pred),mean_total_variation=float(np.mean(abs(h-pred).sum(1)/2)))
                for metric,value in score.items():close(value,comparison['categorical_same_resolution_metrics'][str(levels)][family][metric])
                categorical_scores[str(levels)][family]=score
    metrics={}
    for family,pred in raw.items():
        value=float(np.mean(abs(pred-hm)));close(value,comparison['metrics'][family]['raw0_100_C_mean_MAE'])
        close(comparison['metrics'][family]['original_C_margin'],fold['norms']['C'])
        if comparison['metrics'][family]['within_original_C_margin']!=(value<=fold['norms']['C']):raise ValueError('Original human-human margin acceptance changed')
        metrics[family]=value
    close(comparison['original_HH_C_margin'],fold['norms']['C'])
    for i,(g,row) in enumerate(zip(groups,curves)):
        if (row['noise_level'],row['label'])!=g:raise ValueError('Held curve group order changed')
        close(hm[i],row['human_raw_mean'])
        for family,pred in raw.items():close(pred[i],row['raw_means'][family])
        for levels,probs in categorical.items():
            for family,pred in probs.items():close(pred[i],row['categories'][levels][family])
    high=[i for i,g in enumerate(groups) if g[0]==.92]
    residuals=[]
    for i in high:
        residuals.append(dict(class_name=protocol['tasks']['4class']['classes'][groups[i][1]],human_C=hm[i],
            original_numeric_C=numeric[i],ordinal3_C=raw['ordinal3'][i],ordinal5_C=raw['ordinal5'][i],
            ordinal3_minus_human=raw['ordinal3'][i]-hm[i]))
    high_category={}
    for levels,probs in categorical.items():
        high_category[levels]={name:dict(low=float(pred[high,0].mean()),high=float(pred[high,-1].mean())) for name,pred in probs.items()}
        for name,v in high_category[levels].items():
            close(v['low'],comparison['highest_noise_diagnostics'][levels]['pooled_low_probability'][name])
            close(v['high'],comparison['highest_noise_diagnostics'][levels]['pooled_high_probability'][name])
    if (comparison['scope']['held_human_signature']!=training_signature(human)
            or comparison['scope']['human_rows']!=3200 or comparison['scope']['actual_native_paths']!=1600
            or not comparison['choices_DT_RT_unchanged'] or comparison['best_replaced'] or comparison['goal_complete']):
        raise ValueError('Held scope or limited interpretation changed')
    for artifact in comparison['figures']:
        if bind(artifact['path'])!=artifact:raise ValueError('Published held plot changed')
    result=dict(schema='independent_locked_K4_source0_ordinal_held_review_v32',status='verified',
        verified_at=datetime.now(timezone.utc).isoformat(),producer=bind(fits/'comparison.json'),registration=comparison['registration'],
        TRAIN_verification=reg['TRAIN_verification'],locked_primary='ordinal3',secondary_not_selected_on_held='ordinal5',
        held_rows=3200,held_subjects=20,held_sources=32,held_images=160,actual_native_paths=1600,native_R=10,
        raw0_100_C_mean_MAE=metrics,primary_relative_MAE_improvement=float(1-metrics['ordinal3']/metrics['original_numeric']),
        categorical_same_resolution_metrics=categorical_scores,highest_noise_raw_mean_residuals=residuals,
        highest_noise_category_probabilities=high_category,original_human_human_C_margin=fold['norms']['C'],
        noimage_still_better=bool(metrics['noimage']<metrics['ordinal3']),
        exact_model_native_observer_bytes_unchanged=True,no_held_model_selection=True,choices_DT_RT_unchanged=True,
        new_fits=0,new_native_paths=0,prior_costs=comparison['prior_costs'],prior_review_costs=comparison['prior_review_costs'],
        review_source=bind(__file__),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fits',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=review(args.fits,args.output)
    print(json.dumps(dict(status=result['status'],metrics=result['raw0_100_C_mean_MAE'])))
