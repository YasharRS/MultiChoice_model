"""Independently replay stored mean predictions; no calibration or GPU calls."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,json,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit,ndtri,rel_entr
from scipy.stats import qmc
from behavioral.pilot.common import read,sha,write
from behavioral.research.pooled_protocol import read_rows,training_signature


def group(row,human):return float(row['noise_level']),int(row['true_label_vision'] if human else row['label'])


def weights(rows,human):
    design=defaultdict(lambda:defaultdict(Counter))
    for r in rows:design[group(r,human)][r['subject_id'] if human else 'native'][r['source_id']]+=1
    result=[]
    for r in rows:
        subjects=design[group(r,human)];sources=subjects[r['subject_id'] if human else 'native']
        result.append(1./len(design)/len(subjects)/len(sources)/sources[r['source_id']])
    return np.asarray(result)


def path_means(rows,calibration):
    """Only unique native decisions receive behavioral predictions."""
    valid=np.array([i for i,r in enumerate(rows) if r['choice']>=0],int)
    theta=np.asarray(calibration['theta'],float)
    z=ndtri(np.clip(qmc.Sobol(d=3,scramble=True,seed=0).random_base2(6),1e-12,1-1e-12))
    latency=np.array([max(rows[i]['L_s'],.0001) for i in valid]);gap=np.array([rows[i]['gap_hz'] for i in valid])
    dt=latency*np.exp(theta[0])*np.exp(theta[1]*z[:,0]).mean()
    completion=np.exp(theta[2]+theta[3]*z[:,1]).mean()
    c=calibration['confidence']
    confidence=np.interp(np.expm1(np.log1p(gap)),c['x'],c['y']) if c['kind']=='histogram' else (
        100*expit(theta[4]+theta[5]*np.log1p(gap)[:,None]+theta[6]*z[None,:,2])).mean(axis=1)
    if np.any(dt<=0) or not np.isfinite(dt).all() or not np.isfinite(confidence).all() or np.any((confidence<0)|(confidence>100)):
        raise ValueError('Invalid predicted time/confidence')
    return valid,{'DT':dt,'RT':dt+completion,'C':confidence}


def train_histogram(human,native):
    valid=[i for i,r in enumerate(native) if r['choice']>=0]
    scores=np.expm1(np.log1p([native[i]['gap_hz'] for i in valid]));w=weights(native,False)[valid]
    x,inverse=np.unique(scores,return_inverse=True);mass=np.bincount(inverse,weights=w)
    q=(mass.cumsum()-.5*mass)/mass.sum()
    h=[r for r in human if r['valid_C']];hw=weights(h,True);values=np.array([r['confidence_0_100'] for r in h])
    order=np.argsort(values,kind='stable');values=values[order];hw=hw[order]
    return x,np.interp(q,(hw.cumsum()-.5*hw)/hw.sum(),values)


def review(protocol_path,bank_path,fits,summary_path,output):
    if Path(output).exists():raise FileExistsError('Preserve independent reviews')
    protocol,bank,summary=map(read,(protocol_path,bank_path,summary_path))
    if bank['status']!='verified' or bank['schema']!='locked_trained_full_noisy_pilot_bank_v1' or not summary['all_40_fits_converged']:
        raise ValueError('Verified full current R1 native bank and all40converged folds required')
    human=read_rows(protocol['dataset']['trials_path']);checked=[];maxerr=0.
    for entry in bank['jobs']:
        task=entry['task'];k=int(task[0]);native=[json.loads(s) for s in Path(entry['endpoint_path']).read_text().splitlines()]
        if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Native rows changed')
        native=[r for r in native if r['noise_level']>0];rows=[r for r in human if r['task']==task]
        for grouping in ('source','subject'):
            field='source_id' if grouping=='source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                train=[r for r in rows if r[field] in fold['train_ids']]
                held=[r for r in rows if r[field] in fold['validation_ids']]
                if training_signature(train)!=fold['train_signature']:raise ValueError('TRAIN rows differ')
                nf=[r for r in native if r['source_id'] in fold['train_ids']] if grouping=='source' else native
                nv=[r for r in native if r['source_id'] in fold['validation_ids']] if grouping=='source' else native
                for arm in ('histogram','parametric'):
                    p=Path(fits)/f"{task}_{grouping}_{fold['fold']}_{arm}"/'result.json';fit=read(p)
                    if fit['status']!='converged' or fit['binding']['train_signature']!=fold['train_signature']:
                        raise ValueError('Wrong or invalid fit')
                    calibration=fit['calibration'];valid,predictions=path_means(nv,calibration)
                    if arm=='histogram':
                        x,y=train_histogram(train,nf)
                        np.testing.assert_allclose(x,calibration['confidence']['x'],rtol=0,atol=1e-10)
                        np.testing.assert_allclose(y,calibration['confidence']['y'],rtol=0,atol=1e-10)
                    nw=weights(nv,False);ng=[group(r,False) for r in nv];vg=[ng[i] for i in valid]
                    groups=sorted({group(r,True) for r in held});hm=[];nm=[];means={n:[] for n in ('DT','RT','C')}
                    for condition,curve in zip(groups,fit['validation']['curves']):
                        h=[r for r in held if group(r,True)==condition and r['valid_choice']];hw=weights(h,True)
                        ni=np.array([i for i,g in enumerate(ng) if g==condition]);vi=np.array([i for i,g in enumerate(vg) if g==condition])
                        hp=np.bincount([r['choice_vision'] for r in h],weights=hw,minlength=k+2);hp/=hp.sum()
                        cols=[r['choice'] if r['choice']>=0 else k if r['tie'] else k+1 for r in nv]
                        mp=np.bincount(np.array(cols)[ni],weights=nw[ni],minlength=k+2);mp/=mp.sum()
                        hm.append(hp);nm.append(mp)
                        for name,raw in (('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')):
                            hs=[r for r in held if group(r,True)==condition and r['valid_'+name]]
                            hmean=float(np.average([r[raw] for r in hs],weights=weights(hs,True)))
                            nmean=float(np.average(predictions[name][vi],weights=nw[valid][vi]))
                            err=max(abs(hmean-curve['human'][name]),abs(nmean-curve['model'][name]));maxerr=max(maxerr,err)
                            np.testing.assert_allclose([hmean,nmean],[curve['human'][name],curve['model'][name]],rtol=0,atol=1e-9)
                            means[name].append(abs(hmean-nmean))
                    hm,nm=np.array(hm),np.array(nm);mid=.5*(hm+nm)
                    jsd=float(np.mean(np.sum(.5*rel_entr(hm,mid)+.5*rel_entr(nm,mid),axis=1))/np.log(2))
                    labels=np.array([g[1] for g in groups]);acc=float(np.mean(abs(hm[np.arange(len(hm)),labels]-nm[np.arange(len(nm)),labels])))
                    metrics=dict(choice_jsd=jsd,accuracy_mae=acc,DT_mean_mae_s=np.mean(means['DT']),RT_mean_mae_s=np.mean(means['RT']),C_mean_mae=np.mean(means['C']))
                    for name,value in metrics.items():np.testing.assert_allclose(value,fit['validation'][name],rtol=0,atol=1e-9)
                    np.testing.assert_allclose(nm,fit['validation']['native_response_matrix'],rtol=0,atol=1e-12)
                    checked.append(dict(task=task,grouping=grouping,fold=fold['fold'],confidence=arm,path=str(p),sha256=sha(p)))
    if len(checked)!=40:raise ValueError('Incomplete review')
    result=dict(schema='independently_replayed_full_pooled_mean_fit_v1',status='verified',folds_replayed=40,
        max_absolute_mean_replay_error=maxerr,histogram_train_cdfs_rebuilt=20,model_selection_performed=False,
        new_fits=0,new_native_paths=0,goal_complete=False,
        binding={n:dict(path=str(Path(p).resolve()),sha256=sha(p)) for n,p in
                 (('protocol',protocol_path),('bank',bank_path),('comparison',summary_path))},checked=checked,
        reviewer_code_sha256=sha(__file__),note='Independent arithmetic replay is distinct from biological parameter recovery and final R10 confirmation.')
    write(output,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','bank','fits','summary','output'):parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args();r=review(a.protocol,a.bank,a.fits,a.summary,a.output)
    print(json.dumps({n:r[n] for n in ('status','folds_replayed','max_absolute_mean_replay_error','histogram_train_cdfs_rebuilt')}))
