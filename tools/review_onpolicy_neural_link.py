"""Independent full-input and convex native-response calibration review.

Reconstruct physical schedules independently; review fits without optimization.
The probability model is conditional on a genuine recorded unique decision.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from collections import defaultdict
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logsumexp
from behavioral.pilot.common import read,sha
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from bridge.native_link_capsule import NativeLinkEvidenceCapsule
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def review_inputs(inputs,output):
    tick=time.monotonic();cpu=time.process_time();inputs,output=Path(inputs),Path(output)
    if output.exists():raise FileExistsError('Preserve independent input review')
    manifest=read(inputs);require(manifest['registration']);reg=read(manifest['registration']['path']);checks=[]
    for task,spec in manifest['tasks'].items():
        require(spec['arrays']);require(spec['metadata']);a=np.load(spec['arrays']['path']);meta=read(spec['metadata']['path'])
        require(reg['reference_bank']);ref=read(reg['reference_bank']['path']);j=next(x for x in ref['jobs'] if x['task']==task)
        require(dict(path=j['endpoint_path'],sha256=j['endpoint_sha256']));rows=read_native(j['endpoint_path'])
        all_rows=[('reference',r) for r in rows]
        for b in reg['human_banks'][task]:
            require(b)
            for candidate in read(b['path'])['candidates']:
                require(dict(path=candidate['endpoint_path'],sha256=candidate['endpoint_sha256']))
                all_rows.extend((candidate['context'],r) for r in read_native(candidate['endpoint_path']))
        require(reg['origin_jobs'][task]);origin=read(reg['origin_jobs'][task]['path'])['jobs'][0]
        capsule=(HumanBridgeEvidenceCapsule if task=='3class' else NativeLinkEvidenceCapsule)(Path(origin['evidence_origin_manifest']).parent,origin['evidence_origin_manifest_sha256'],task,origin['expected_checkpoint_sha256'][task]);k=int(task[0])
        durations=np.diff(np.rint(np.arange(31)*10000/30).astype(int))*.0001;cache={};seen=set()
        if len(all_rows)!=len(meta) or len(meta)!=reg['expected_paths'][task]:raise ValueError('Every physical source row must be present')
        for i,((context,r),m) in enumerate(zip(all_rows,meta)):
            p=r['physical_native_path'];uid=hashlib.sha256(json.dumps([p['ref'],p['version'],p['batch'],p['slot'],p['seed']],separators=(',',':')).encode()).hexdigest()
            if uid in seen or uid!=m['physical_id']:raise ValueError('Duplicated/misaligned native path')
            seen.add(uid)
            for target,source in [('source_id','source_id'),('noise_level','noise_level'),('image_label','label'),('image_index','index'),('repeat','repeat'),('actual_recorded_choice','choice'),('tie','tie'),('timeout','timeout')]:
                if m[target]!=r[source]:raise ValueError('Native image/noise/outcome alignment differs')
            if context!=m['head_context'] or m['choice_unique']!=(r['choice']>=0) or a['choice'][i]!=r['choice']:raise ValueError('Training head scope/choice differs')
            if m['native_stream']!=f"{p['seed']}:{p['slot']}":raise ValueError('Physical stream grouping differs')
            s=r['setting'];comp=s.get('input_compression',dict(gain_fraction=1.,contrast_fraction=1.))
            profile='reference' if context=='reference' else context+f"_g{comp['gain_fraction']}_c{comp['contrast_fraction']}"
            if profile!=m['profile'] or m['mapping_sha256']!=s['mapping_sha256']:raise ValueError('Physical input profile changed')
            key=(s['mapping_sha256'],s['evidence_case'],comp['gain_fraction'],comp['contrast_fraction'],r['index'])
            if key not in cache:
                e=capsule.evidence(s['evidence_case'],r)
                e=comp['gain_fraction']*(comp['contrast_fraction']*e+(1-comp['contrast_fraction'])*e.mean(axis=1,keepdims=True))*capsule.gain_hz(s['evidence_case'],s['gain'])
                early=np.sum(e[:5]*durations[:5,None],axis=0);full=np.sum(e*durations[:,None],axis=0)
                q=lambda x:(x+1e-9)/(sum(x)+k*1e-9)-1/k
                cache[key]=(q(early),q(full),float(np.log(1+sum(full)/(40*k))),full)
            early,full,amplitude,rates=cache[key]
            np.testing.assert_allclose(a['early'][i],early,rtol=0,atol=1e-12);np.testing.assert_allclose(a['full'][i],full,rtol=0,atol=1e-12)
            np.testing.assert_allclose(a['amplitude'][i],amplitude,rtol=0,atol=1e-12);np.testing.assert_allclose(rates,r['input_mean_hz'],rtol=0,atol=1e-8)
        checks.append(dict(task=task,all_physical_paths=len(meta),conditional_unique_choices=sum(m['choice_unique'] for m in meta),streams=len(spec['streams']),independent_integer_clock_reconstruction=True))
    result=dict(schema='independent_onpolicy_native_input_review_v1',status='verified',inputs=binding(inputs),checks=checks,human_outcomes_used=False,new_fits=0,new_native_paths=0,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,source_sha256=sha(__file__),prior_ledger=binding(inputs),all_prior_costs_retained=True,goal_complete=False)
    write_json(output,result);return result


def _weights(meta,ids):
    # Deliberately separate arithmetic from the producer's nested-mass loop.
    paths=[meta[i] for i in ids];family=lambda m:'ref' if m['head_context']=='reference' else 'human'
    families={family(m) for m in paths};profiles=defaultdict(set);conditions=defaultdict(set);sources=defaultdict(set);n=defaultdict(int)
    for m in paths:
        f,p,c,s=family(m),m['profile'],(m['image_label'],m['noise_level']),m['source_id'];profiles[f].add(p);conditions[f,p].add(c);sources[f,p,c].add(s);n[f,p,c,s]+=1
    return np.array([1/(len(families)*len(profiles[family(m)])*len(conditions[family(m),m['profile']])*len(sources[family(m),m['profile'],(m['image_label'],m['noise_level'])])*n[family(m),m['profile'],(m['image_label'],m['noise_level']),m['source_id']]) for m in paths])


def _features(a,ids,family):
    f,e,t=a['full'][ids],a['early'][ids],a['amplitude'][ids]
    return f[:,None,:] if family=='full' else np.stack([f,e,t[:,None]*e],axis=1)


def _loss_grad(b,x,y,w):
    logit=np.sum(x*b[None,:,None],axis=1);lp=logit-logsumexp(logit,axis=1)[:,None];p=np.exp(lp);p[np.arange(len(y)),y]-=1
    prior=np.zeros(len(b));prior[0]=30.;pen=b-prior
    return float(-np.dot(w,lp[np.arange(len(y)),y])+.01*np.dot(pen,pen)/1024),np.sum(x*p[:,None,:]*w[:,None,None],axis=(0,2))+.02*pen/1024


def review_fits(fits,output):
    tick=time.monotonic();cpu=time.process_time();fits,output=Path(fits),Path(output)
    if output.exists():raise FileExistsError('Preserve native calibration review')
    plan=read(fits/'plan.json');require(plan['registration']);require(plan['inputs']);reg=read(plan['registration']['path']);inp=read(plan['inputs']['path'])
    require(reg['protocol']);protocol=read(reg['protocol']['path']);all_contexts=[];models_checked=0
    for task,spec in inp['tasks'].items():
        require(spec['arrays']);require(spec['metadata']);a=np.load(spec['arrays']['path']);meta=read(spec['metadata']['path']);k=int(task[0])
        for group in ('source','subject'):
          for fold in protocol['tasks'][task]['folds'][group]:
            name=f"{group}_{fold['fold']}";record=read(fits/task/name/'result.json');ids=[i for i,m in enumerate(meta) if m['head_context'] in ('reference',name) and (group!='source' or m['source_id'] in fold['train_ids'])]
            if record['own_human_TRAIN_signature']!=fold['train_signature'] or record['all_scoped_native_paths']!=len(ids):raise ValueError('Original ownTRAIN context differs')
            if len(record['cells'])!=10 or {(x['partition']['axis'],x['partition']['fold']) for x in record['cells']}!={(a,i) for a in ('source','stream') for i in range(5)}:raise ValueError('All ten unique native validation folds required')
            if record['allowed_head_contexts']!=sorted({meta[i]['head_context'] for i in ids}):raise ValueError('Cross-context head contamination')
            score_rows=[]
            def check(spec,train_ids,family):
                nonlocal models_checked
                require(spec);m=read(spec['path'])
                if m['status']!='converged':return m,None
                ti=np.array([i for i in train_ids if meta[i]['choice_unique']],int);w=_weights(meta,ti);x=_features(a,ti,family);b=np.array(m['coefficients']);start=np.array(m['initial_coefficients'])
                v,g=_loss_grad(b,x,a['choice'][ti],w);iv,_=_loss_grad(start,x,a['choice'][ti],w);pg=g.copy();pg[(b<=1e-10)&(g>0)]=0.;pg[(b>=128-1e-10)&(g<0)]=0.
                if not m['solver_success'] or not np.isfinite(b).all() or not np.isfinite(g).all() or not np.isfinite([v,iv]).all() or np.any(b<0) or np.any(b>128) or v>iv+1e-12 or np.max(abs(pg))>1e-4:raise ValueError('Invalid accepted convex fit')
                if family=='full' and m['initial_coefficients']!=[30.]:raise ValueError('Baseline starting rule changed')
                np.testing.assert_allclose([v,iv],[m['objective'],m['initial_objective']],rtol=0,atol=1e-10);np.testing.assert_allclose(g,m['gradient'],rtol=0,atol=1e-10)
                models_checked+=1;return m,b
            for cell in record['cells']:
                part=cell['partition'];axis=part['axis'];field='source_id' if axis=='source' else 'native_stream';all_ids={meta[i][field] for i in ids}
                # Rebuild deterministic five-way groups independently.
                rank=lambda s:hashlib.sha256(('native-link-seed0|'+s).encode()).hexdigest();blocks=[set() for _ in range(5)]
                if axis=='source':
                    for label in range(k):
                        ss=sorted({meta[i]['source_id'] for i in ids if meta[i]['image_label']==label},key=rank)
                        for j,s in enumerate(ss):blocks[j%5].add(s)
                else:
                    for j,s in enumerate(sorted(all_ids,key=rank)):blocks[j%5].add(s)
                held=blocks[part['fold']]
                if part['validation_ids']!=sorted(held) or part['train_ids']!=sorted(all_ids-held):raise ValueError('CV partition differs')
                ti=[i for i in ids if meta[i][field] not in held];vi=np.array([i for i in ids if meta[i][field] in held and meta[i]['choice_unique']],int);scores={}
                models={}
                for family in ('full','drive_time'):
                    m,b=check(cell['models'][family],ti,family);models[family]=m
                    if b is None:sc=None
                    else:
                        x=_features(a,vi,family);logit=np.sum(x*b[None,:,None],axis=1);lp=logit-logsumexp(logit,axis=1)[:,None];sc=float(-np.dot(_weights(meta,vi),lp[np.arange(len(vi)),a['choice'][vi]]))
                    expected=cell['validation'][family]
                    if (sc is None)!=(expected is None) or sc is not None and abs(sc-expected)>1e-10:raise ValueError('Held-native score differs')
                    scores[family]=sc
                if models['drive_time']['status']=='converged' and models['drive_time']['initial_coefficients']!=[models['full']['coefficients'][0],0.,0.]:raise ValueError('Nested warm start differs')
                score_rows.append(dict(axis=axis,**scores))
            gates={}
            for axis in ('source','stream'):
                rows=[x for x in score_rows if x['axis']==axis];valid=len(rows)==5 and all(x['full'] is not None and x['drive_time'] is not None for x in rows)
                b=float(np.mean([x['full'] for x in rows])) if valid else None;e=float(np.mean([x['drive_time'] for x in rows])) if valid else None
                gain=(b-e)/b if valid and b>0 else 0.;wins=sum(x['drive_time']<x['full']-1e-12 for x in rows) if valid else 0
                gates[axis]=bool(valid and gain>=reg['minimum_relative_gain'] and wins>=reg['required_fold_wins'])
                if gates[axis]!=record['gate']['axes'][axis]['qualified']:raise ValueError('Native validation qualification differs')
            full={f:check(record['full_models'][f],ids,f)[0] for f in ('full','drive_time')}
            if full['drive_time']['status']=='converged' and full['drive_time']['initial_coefficients']!=[full['full']['coefficients'][0],0.,0.]:raise ValueError('Full TRAIN nested warm start differs')
            selected='drive_time' if all(gates.values()) and full['drive_time']['status']=='converged' else 'full' if full['full']['status']=='converged' else None
            if selected!=record['selected'] or all(gates.values())!=record['gate']['qualified']:raise ValueError('Final native-model selection differs')
            all_contexts.append(dict(task=task,context=name,selected=selected,gate=record['gate'],result=binding(fits/task/name/'result.json')))
    summary={t:dict(source_contexts=5,qualified_source_contexts=sum(x['selected']=='drive_time' for x in all_contexts if x['task']==t and x['context'].startswith('source_'))) for t in ('3class','4class')}
    for s in summary.values():s['eligible_for_proposals']=s['qualified_source_contexts']>=3
    result=dict(schema='independent_convex_native_transfer_TRAIN_review_v1',status='verified',fits_plan=binding(fits/'plan.json'),contexts=all_contexts,summary=summary,accepted_models_replayed=models_checked,
        human_outcomes_used=False,human_fit_accepted=False,new_native_paths=0,goal_complete=False,source_sha256=sha(__file__),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_ledger=binding(fits/'outer_ledger.json'),all_prior_costs_retained=True)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path);p.add_argument('--fits',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=review_inputs(a.inputs,a.output) if a.inputs else review_fits(a.fits,a.output);print(json.dumps(dict(status=r['status'],summary=r.get('summary'),checks=r.get('checks'))))
