"""Independent direct counting/SciPy audit of the frozen R3 TRAIN review.

No producer probability/gate/score functions, fitting, held targets or new
neural paths. The old independent SciPy scorer is reused without modification.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,sys,time
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.check_drive_matched_native_metrics import metrics
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def bound(ref):
    if bind(ref['path'])!=ref:raise ValueError('Immutable source bytes changed')
    return read(ref['path'])
def need(value,message):
    if not value:raise ValueError(message)


def frequencies(rows,ids,samples,k,policy):
    """Count integer outcomes before dividing, independently of producer code."""
    need(len(rows)==3*len(ids) and ids==sorted(set(ids)),'Exact complete R3 expected')
    counts=np.zeros((len(samples),k+2),dtype=np.int64);lookup={};paths=set();streams={i:set() for i in ids};setting=None
    for row in rows:
        key=row['index'],row['repeat'];i,r=key
        need(type(i) is int and i in ids and type(r) is int and r in (0,1,2) and key not in lookup,'Unexpected/duplicate native repetition')
        need(row['split']=='test_noisy' and row['native_seed']==2026110201
            and all(row[n]==samples[i][n] for n in ('source_id','label','noise_level')),'Source/noise/class/native seed mismatch')
        expected=dict(threshold_hz=policy['threshold_hz'],readout_gate_fraction=policy['gate_fraction'],
            readout_rule=policy['rule'],readout_dwell_ms=policy['dwell_ms'],readout_margin_hz=policy['margin_hz'])
        need(all(row[n]==v for n,v in expected.items()),'Readout policy changed')
        p=row['physical_native_path'];physical=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
        need(p['version']==1 and p['seed']==row['native_seed'] and p['slot']==row['slot'] and p['batch']==row['batch']
            and physical not in paths,'Physical path missing/duplicated/misaligned')
        paths.add(physical);streams[i].add((p['seed'],p['slot']))
        current={n:v for n,v in row['setting'].items() if n!='id'}
        if setting is None:setting=current
        need(current==setting and row['candidate']==row['setting']['id'],'A model parameter changed between repetitions')
        choice,tie,timeout=row['choice'],row['tie'],row['timeout']
        need(type(choice) is int and -1<=choice<k and type(tie) is bool and type(timeout) is bool
            and int(choice>=0)+int(tie)+int(timeout)==1,'Actual outcomes must be complete/disjoint')
        counts[i,choice if choice>=0 else k if tie else k+1]+=1;lookup[key]=row
    need(set(lookup)=={(i,r) for i in ids for r in (0,1,2)} and np.all(counts[ids].sum(axis=1)==3)
        and all(len(s)==3 for s in streams.values()),'Three distinct physical streams/image required')
    return counts.astype(float)/3,lookup,paths


def native_metrics(counts,p,samples,ids):
    result=metrics(counts,p,samples,ids);mass=counts.sum(axis=1);k=counts.shape[1];recall=[]
    for c in range(k):
        use=[i for i in ids if samples[i]['label']==c]
        recall.append(float(sum(p[i,c]*mass[i] for i in use)/sum(mass[i] for i in use)))
    result.update(native_expected_recall=recall,native_expected_balanced_accuracy=float(np.mean(recall)))
    return result


def check(review_path,output):
    tick,cpu=time.monotonic(),time.process_time();review_path,output=map(Path,(review_path,output))
    if output.exists():raise FileExistsError('Preserve every independent audit')
    review=read(review_path);reg=bound(review['registration']);design=bound(reg['design']);jobs=bound(reg['native_jobs'])
    need(review['status']=='verified' and review['schema']=='independent_fixed_parameter_source_TRAIN_R3_choice_review_v1'
        and not review['held_human_outcomes_read'] and not review['observer_fitting_performed'],'Completed registered TRAIN-only review required')
    for n,d in reg['source_sha256'].items():need(sha(ROOT/n)==d,'Registered prospective source changed')
    need(bound(review['prospective_preflight'])['registration']==review['registration'],'Prospective preflight missing')
    bank=bound(review['native_extensions_bank']);need(bank['status']=='verified' and bank['native_data_paths']==1500
        and bank['jobs_manifest_sha256']==reg['native_jobs']['sha256'] and len(bank['jobs'])==6
        and all(j['status']=='verified' for j in bank['jobs']),'Full preserved independently verified native bank required')
    inputs=bound(reg['inputs']);protocol=bound(reg['protocol']);tasks={t:bound(s) for t,s in inputs['tasks'].items()}
    old={rule:{(e['task'],e['context']):e for e in bound(design[rule+'_gain_bank'])['candidates']} for rule in ('original','matched')}
    extensions={(e['task'],e['gain_rule'],e['context'],e['reference_repeat']):e for e in bank['candidates']}
    expected={(a['task'],a['gain_rule'],'source_'+str(f)+'__'+design['family_by_task'][a['task']],a['repeat']) for a in design['allocation'] for f in range(5)}
    need(len(extensions)==len(bank['candidates'])==30 and set(extensions)==expected,'Registered new extension scope changed')
    refs={};frozen=bound(design['reference_bank'])
    for task in tasks:
        e=next(j for j in frozen['jobs'] if j['task']==task)
        need(e['readout_eligible'] and bind(e['endpoint_path'])==review['actual_reference_R3_sources'][task],'Actual reference provenance changed')
        rows=[r for r in read_native(e['endpoint_path']) if r['split']=='test_noisy' and r['repeat'] in (0,1,2)]
        need(len(rows)==3*len(tasks[task]['features']['samples']),'Reference R3 incomplete')
        refs[task]=rows
    records=[];seen=set();physical=set();views=0;maxerr=0.;blockchecks=0
    for rec in review['records']:
        task,rule,context=rec['task'],rec['gain_rule'],rec['context'];family=design['family_by_task'][task];name=context+'__'+family
        key=task,rule,name;need(key not in seen,'Repeated review context');seen.add(key)
        task_plan=tasks[task];samples=task_plan['features']['samples'];spec=next(c for c in task_plan['contexts'] if c['name']==context)
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==spec['fold'])
        need(context.startswith('source_') and spec['train_signature']==fold['train_signature']==rec['ownTRAIN_signature'],'Original ownTRAIN partition differs')
        need(bind(spec['targets']['path'])==spec['targets'],'TRAIN targets changed')
        with np.load(spec['targets']['path'],allow_pickle=False) as z:counts=z['full'].copy()
        mass=counts.sum(axis=1);k=counts.shape[1];original=old['original' if rule=='original' else 'matched'][task,name];ids=original['image_indices']
        need(bind(original['endpoint_path'])==rec['cached_R1'] and all(mass[i]>0 and samples[i]['source_id'] in fold['train_ids'] for i in ids),'Original TRAIN image scope differs')
        need(all(mass[i]==0 for i,s in enumerate(samples) if s['source_id'] not in fold['train_ids']),'Held source entered TRAIN targets')
        rows=read_native(original['endpoint_path']);need(all(r['repeat']==0 and r['setting']==original['candidate'] for r in rows),'Cached R1 model differs')
        control=original['readout_eligible'];policy=next(j['decision_readout'] for j in jobs['jobs'] if j['tasks']==[task])
        for r in (1,2):
            e=extensions[*key,r];need(bind(e['endpoint_path'])==rec['extensions'][r-1],'Extension bytes changed')
            values=read_native(e['endpoint_path']);need(all(x['repeat']==r and x['setting']==e['candidate'] for x in values),'Extension model/repeat differs')
            rows+=values;control=control and e['readout_eligible']
        p,lookup,paths=frequencies(rows,ids,samples,k,policy)
        need(not physical&paths,'A physical path was reused across model contexts');physical|=paths
        ref=[r for r in refs[task] if r['index'] in ids];q,paired,_=frequencies(ref,ids,samples,k,policy)
        for item,row in lookup.items():
            need(all(row[n]==paired[item][n] for n in ('index','repeat','source_id','label','noise_level','split','slot','native_seed')),'Unpaired actual reference')
        noimage=np.zeros_like(p)
        for noise in sorted({s['noise_level'] for s in samples}):
            use=[i for i,s in enumerate(samples) if s['noise_level']==noise and mass[i]>0]
            value=counts[use].sum(axis=0)/mass[use].sum()
            for i,s in enumerate(samples):
                if s['noise_level']==noise:noimage[i,:k]=value
        computed={label:native_metrics(counts,prob,samples,ids) for label,prob in [('candidate',p),('reference',q)]}
        computed['noimage']=metrics(counts,noimage,samples,ids)
        for label,value in computed.items():
            for field,v in value.items():
                error=float(np.max(np.abs(np.asarray(v)-np.asarray(rec[label][field]))));maxerr=max(maxerr,error)
                need(error<1e-12,'Direct SciPy metric differs: '+field)
            views+=1
        a,b=computed['candidate'],computed['reference']
        gate=bool(control and a['choice_jsd']<=b['choice_jsd']+1e-12 and a['accuracy_mae']<=b['accuracy_mae']+1e-12
            and a['balanced_accuracy']>1/k and min(a['recall'])>0 and a['unique_fraction']>=.8
            and a['native_expected_balanced_accuracy']>1/k and min(a['native_expected_recall'])>0)
        gain=1-a['choice_jsd']/b['choice_jsd'] if b['choice_jsd']>0 else 0.
        need(gate==rec['pilot_gate_passed'] and abs(gain-rec['relative_jsd_gain'])<1e-12
            and bool(gate and gain>=.05)==rec['supporting_larger_TRAIN_question'],'Original gate/support differs')
        blocks=[set() for _ in range(5)]
        for label in range(k):
            sources=sorted({s['source_id'] for i,s in enumerate(samples) if s['label']==label and mass[i]>0},
                key=lambda s:hashlib.sha256(('urgency-inner-seed0|'+s).encode()).hexdigest())
            for i,source in enumerate(sources):blocks[i%5].add(source)
        complete,wins=0,0
        for n,sources in enumerate(blocks):
            allids={i for i,s in enumerate(samples) if s['source_id'] in sources and mass[i]>0};present=allids&set(ids);meta=rec['original_source_stability']['blocks'][n]
            done=bool(allids and present==allids);need(meta['expected_images']==len(allids) and meta['present_images']==len(present) and meta['complete']==done,'Original full source block coverage differs')
            if done:
                left,right=metrics(counts,p,samples,sorted(allids)),metrics(counts,q,samples,sorted(allids))
                improved=left['choice_jsd']<=.95*right['choice_jsd'] and left['accuracy_mae']<=right['accuracy_mae']+1e-12
                need(meta['improved']==improved,'Original source block decision differs');wins+=int(improved);complete+=1
            else:need(meta['improved'] is None,'Partial block cannot count as a win/loss')
            blockchecks+=1
        full=complete==5 and wins>=3
        need(rec['original_source_stability']['original_stability_pass']==full and rec['eligible_for_held_scoring']==bool(gate and full),'Incomplete source coverage was promoted')
        records.append(dict(task=task,gain_rule=rule,context=context,choice_jsd=a['choice_jsd'],accuracy_mae=a['accuracy_mae'],
            relative_jsd_gain=float(gain),pilot_gate=gate,supporting_larger_TRAIN_question=bool(gate and gain>=.05),source_blocks_complete=complete))
    need(len(seen)==15 and len(physical)==2250 and views==45 and blockchecks==75,'Exact scope audit incomplete')
    for task in tasks:
        choices=[]
        for rule in sorted({r['gain_rule'] for r in records if r['task']==task}):
            subset=[r for r in records if r['task']==task and r['gain_rule']==rule];need(len(subset)==5,'Negative source context dropped')
            support=sum(r['supporting_larger_TRAIN_question'] for r in subset)
            saved=next(r for r in review['summary'][task]['rules'] if r['gain_rule']==rule)
            mean=float(np.mean([r['choice_jsd'] for r in subset]));need(saved['supporting_source_contexts']==support
                and saved['eligible_for_larger_TRAIN_question']==(support>=3) and abs(saved['mean_choice_jsd']-mean)<1e-12,'Followup support differs')
            if support>=3:choices.append((rule,mean))
        selected=None
        if choices:
            tied=[rule for rule,value in choices if value<=min(v for _,v in choices)+.001]
            selected='original' if 'original' in tied else tied[0]
        need(selected==review['summary'][task]['next_larger_TRAIN_rule'],'Prospective tie/selection rule differs')
    result=dict(schema='independent_direct_R3_TRAIN_metric_audit_v1',status='verified',created_at=datetime.now(timezone.utc).isoformat(),
        source=bind(__file__),independent_SciPy_scorer=bind(ROOT/'tools/check_drive_matched_native_metrics.py'),review=bind(review_path),
        records=records,score_views=views,original_source_block_checks=blockchecks,actual_model_paths_checked=len(physical),
        max_absolute_metric_error=maxerr,TRAIN_partitions_and_targets_verified=True,held_human_outcomes_read=False,human_raw_table_read=False,
        new_fits=0,new_native_paths=0,human_fit_accepted=False,goal_complete=False,prior_ledger=bind(review_path),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,all_prior_costs_retained=True)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=check(a.review,a.output);print({k:r[k] for k in ('status','score_views','actual_model_paths_checked','max_absolute_metric_error')})
