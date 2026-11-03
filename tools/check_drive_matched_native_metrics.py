"""Independent direct aggregation/SciPy JSD check of the completed TRAIN review."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import hashlib,json,sys,time
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]/'Multichoice_model';sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial.distance import jensenshannon
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def bound(x):assert bind(x['path'])==x;return read(x['path'])

def outcomes(rows,ids,samples,k):
    assert len(rows)==len(ids);lookup={r['index']:r for r in rows};assert set(lookup)==set(ids)
    p=np.zeros((len(samples),k+2));physical=set()
    for i,r in lookup.items():
        assert all(r[f]==samples[i][f] for f in ('source_id','label','noise_level'))
        assert r['repeat']==0 and r['native_seed']==2026110201 and r['split']=='test_noisy'
        assert int(r['choice']>=0)+int(r['tie'])+int(r['timeout'])==1
        path=r['physical_native_path'];key=tuple(path[f] for f in ('ref','version','batch','slot','seed'))
        assert key not in physical;physical.add(key)
        p[i,r['choice'] if r['choice']>=0 else k if r['tie'] else k+1]=1.
    return p,lookup

def metrics(counts,p,samples,ids):
    k=counts.shape[1];mass=counts.sum(axis=1);conditions=sorted({(float(samples[i]['noise_level']),int(samples[i]['label'])) for i in ids})
    human=[];model=[];jsd=[];ae=[]
    for noise,label in conditions:
        use=[i for i in ids if samples[i]['noise_level']==noise and samples[i]['label']==label]
        h=np.r_[np.sum(counts[use],axis=0)/np.sum(mass[use]),[0.,0.]]
        m=np.sum(np.asarray([p[i]*mass[i] for i in use]),axis=0)/sum(mass[i] for i in use)
        jsd.append(float(jensenshannon(h,m,base=2)**2));ae.append(float(abs(h[label]-m[label])))
        human.append(h);model.append(m)
    recalls=[]
    for c in range(k):
        use=[i for i in ids if samples[i]['label']==c]
        recalls.append(float(sum((int(np.argmax(p[i]))==c)*mass[i] for i in use)/sum(mass[i] for i in use)))
    return dict(choice_jsd=float(np.mean(jsd)),accuracy_mae=float(np.mean(ae)),balanced_accuracy=float(np.mean(recalls)),
        recall=recalls,groups=[list(g) for g in conditions],human_matrix=np.asarray(human).tolist(),model_matrix=np.asarray(model).tolist(),
        unique_fraction=float(sum(sum(p[i,:k])*mass[i] for i in ids)/sum(mass[i] for i in ids)),
        tie_fraction=float(sum(p[i,k]*mass[i] for i in ids)/sum(mass[i] for i in ids)),
        timeout_fraction=float(sum(p[i,k+1]*mass[i] for i in ids)/sum(mass[i] for i in ids)))

def means(rows,counts,samples,indices):
    groups={};mass=counts.sum(axis=1)
    for r in rows:
        i=r['index']
        if i not in indices or r['choice']<0 or r['tie'] or r['timeout']:continue
        key=(samples[i]['noise_level'],samples[i]['label']);groups.setdefault(key,[]).append(r)
    l=[];g=[];n=0
    for key,items in sorted(groups.items()):
        den=sum(mass[x['index']] for x in items)
        l.append(sum(x['L_s']*mass[x['index']] for x in items)/den)
        g.append(sum(x['gap_hz']*mass[x['index']] for x in items)/den);n+=len(items)
    return n,float(np.mean(l)) if l else None,float(np.mean(g)) if g else None

def main():
    tick,cpu=time.monotonic(),time.process_time();work=ROOT.parent/'work';base=work/'pooled_human_fit_20261101'
    output=base/'drive_matched_native_choice_independent_check_02.json';assert not output.exists()
    rp=base/'drive_matched_native_choice_review_01.json';review=read(rp);reg=bound(review['registration'])
    inputs=bound(reg['inputs']);protocol=bound(reg['protocol']);old=bound(reg['same_head_original_gain_bank']);reference=bound(reg['reference_bank'])
    assert review['status']=='verified' and not review['held_human_outcomes_read'] and not review['observer_fitting_performed']
    oldentries={(r['task'],r['context']):r for r in old['candidates']};refs={};tasks={}
    for task,spec in inputs['tasks'].items():
        tasks[task]=bound(spec)
        e=next(v for v in reference['jobs'] if v['task']==task);assert sha(e['endpoint_path'])==e['endpoint_sha256']
        refs[task]={r['index']:r for r in read_native(e['endpoint_path']) if r['repeat']==0 and r['split']=='test_noisy'}
    views=0;neural_checks=0;records=[];maxerr=0.
    for rec in review['records']:
        task=rec['task'];context=rec['context'];samples=tasks[task]['features']['samples']
        spec=next(v for v in tasks[task]['contexts'] if v['name']==context)
        fold=next(v for v in protocol['tasks'][task]['folds'][spec['grouping']] if v['fold']==spec['fold'])
        assert spec['train_signature']==fold['train_signature']==rec['ownTRAIN_signature']
        assert bind(spec['targets']['path'])==spec['targets']
        with np.load(spec['targets']['path'],allow_pickle=False) as z:counts=z['full'].copy()
        k=counts.shape[1];newrows=read_native(rec['endpoint']['path']);oldrows=read_native(rec['original_gain_endpoint']['path'])
        assert bind(rec['endpoint']['path'])==rec['endpoint'] and bind(rec['original_gain_endpoint']['path'])==rec['original_gain_endpoint']
        ids=sorted(r['index'] for r in newrows);refrows=[refs[task][i] for i in ids]
        assert all(counts[i].sum()>0 for i in ids)
        if context.startswith('source_'):assert all(samples[i]['source_id'] in fold['train_ids'] for i in ids)
        arrays={};raw={'candidate':newrows,'original_gain':oldrows,'reference':refrows}
        for name,rows in raw.items():arrays[name],_=outcomes(rows,ids,samples,k)
        for a,b,c in zip(sorted(newrows,key=lambda x:x['index']),sorted(oldrows,key=lambda x:x['index']),refrows):
            for field in ('index','source_id','label','noise_level','slot','native_seed','threshold_hz','readout_rule','readout_dwell_ms','readout_gate_fraction','readout_margin_hz'):
                assert a[field]==b[field]==c[field]
        mass=counts.sum(axis=1);noimage=np.zeros((len(counts),k+2))
        for noise in sorted({s['noise_level'] for s in samples}):
            use=[i for i,s in enumerate(samples) if s['noise_level']==noise and mass[i]>0]
            pp=np.sum(counts[use],axis=0)/np.sum(mass[use])
            for i,s in enumerate(samples):
                if s['noise_level']==noise:noimage[i,:k]=pp
        arrays['noimage']=noimage
        for name,p in arrays.items():
            v=metrics(counts,p,samples,ids)
            for field in v:
                error=float(np.max(np.abs(np.asarray(v[field])-np.asarray(rec[name][field]))));maxerr=max(maxerr,error);assert error<1e-12,(task,context,name,field,error)
            views+=1
        a,b=rec['candidate'],rec['reference']
        gate=bool(rec['readout_eligible'] and a['choice_jsd']<=b['choice_jsd']+1e-12 and a['accuracy_mae']<=b['accuracy_mae']+1e-12 and a['balanced_accuracy']>1/k and min(a['recall'])>0 and a['unique_fraction']>=.8)
        assert gate==rec['pilot_gate_passed']
        blocks=[set() for _ in range(5)]
        for label in range(k):
            sources=sorted({samples[i]['source_id'] for i in range(len(samples)) if samples[i]['label']==label and mass[i]>0},key=lambda s:hashlib.sha256(('urgency-inner-seed0|'+s).encode()).hexdigest())
            for j,source in enumerate(sources):blocks[j%5].add(source)
        for n,sources in enumerate(blocks):
            expected={i for i,s in enumerate(samples) if s['source_id'] in sources and mass[i]>0};present=expected&set(ids)
            m=rec['original_source_stability']['blocks'][n]
            assert m['expected_images']==len(expected) and m['present_images']==len(present) and m['complete']==bool(expected and expected==present)
        assert not rec['original_source_stability']['original_stability_pass'] and not rec['eligible_for_held_scoring']
        common=set.intersection(*[{r['index'] for r in rows if r['choice']>=0 and not r['tie'] and not r['timeout']} for rows in raw.values()])
        assert sorted(common)==rec['common_unique_images']
        for field,subset in [('neural',set(ids)),('common_unique_neural',common)]:
            for label,name in [('matched_gain','candidate'),('original_gain','original_gain'),('visual_reference','reference')]:
                n,l,g=means(raw[name],counts,samples,subset);saved=rec[field][label]
                assert saved['actual_unique_paths']==n
                for actual,key in [(l,'class_noise_balanced_mean_neural_L_s'),(g,'class_noise_balanced_mean_gap_hz')]:
                    if actual is None:assert saved[key] is None
                    else:assert abs(actual-saved[key])<1e-12
                neural_checks+=1
        records.append(dict(task=task,context=context,all_four_native_choice_views_recomputed=True,common_unique_neural_replayed=True,pilot_gate=gate,held_eligible=False,expected_noimage_response_recall=[float(sum(noimage[i,c]*mass[i] for i in ids if samples[i]['label']==c)/sum(mass[i] for i in ids if samples[i]['label']==c)) for c in range(k)]))
    assert views==76 and neural_checks==114 and len(records)==19
    for task in tasks:
        rows=[r for r in review['records'] if r['task']==task and r['context'].startswith('source_')]
        support=sum(r['pilot_gate_passed'] and r['relative_jsd_gain']>=.05 for r in rows)
        family=reg['family_by_task'][task];reported=next(r for r in review['summary'][task]['families'] if r['family']==family)
        assert support==reported['supporting_source_contexts'] and (support>=3)==reported['eligible_for_larger_TRAIN_check']
    result=dict(schema='independent_gain_control_TRAIN_metrics_check_v1',status='verified',created_at=datetime.now(timezone.utc).isoformat(),source=bind(__file__),review=bind(rp),
        metric_implementation='Direct raw-outcome aggregation plus scipy.spatial.distance.jensenshannon base2 squared; no producer score/gate/neural functions.',
        records=records,score_views=views,neural_diagnostic_views=neural_checks,max_absolute_metric_error=maxerr,
        noimage_recall_contract='Original registered modal argmax diagnostic; expected noimage response recall is separately recorded. Primary JSD/expected accuracyMAE and actual native recall unchanged.',
        prior_failed_checker=bind(base/'drive_matched_choice_check_failure_01.json'),
        TRAIN_targets_and_original_partitions_revalidated=True,held_human_outcomes_read=False,human_raw_table_opened=False,
        new_fits=0,new_native_paths=0,human_fit_accepted=False,goal_complete=False,
        prior_ledger=bind(rp),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,all_prior_costs_retained=True)
    write_json(output,result);print(json.dumps({k:result[k] for k in ['status','score_views','neural_diagnostic_views','max_absolute_metric_error']}))
if __name__=='__main__':main()
