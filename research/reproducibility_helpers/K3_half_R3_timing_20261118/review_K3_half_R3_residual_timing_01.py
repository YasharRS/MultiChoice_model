"""Independent read-only replay of the registered half-head timing diagnostic.

Rebuilds human counts and transfer masses, integrates the physical schedule by
its antiderivative (rather than producer overlap weights), and checks every
private path witness. No producer implementation, fitting or native execution.
"""
import argparse, collections, csv, hashlib, json, math, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
import numpy as np

R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
EDGES=np.array([(j*5000+15)//30 for j in range(31)],dtype=np.int64)
OLD_EDGES=np.array([(j*10000+15)//30 for j in range(31)],dtype=np.int64)
NAMES=['cow','dog','horse']

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def checked(p):
    assert pin(p['path'])['sha256']==p['sha256'],p['path']
    return read(p['path'])
def save(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)

def antiderivative(schedule,tick):
    t=min(5000.,max(0.,float(tick)))
    cumulative=np.concatenate((np.zeros((1,3)),np.cumsum(schedule*np.diff(EDGES)[:,None],axis=0)))
    if t==5000:return cumulative[-1]
    b=int(np.searchsorted(EDGES,t,side='right')-1)
    return cumulative[b]+(t-EDGES[b])*schedule[b]

def average(schedule,stop,start=0.):
    stop=min(5000.,max(0.,float(stop)))
    if stop<=start:return np.zeros(3),0.
    return (antiderivative(schedule,stop)-antiderivative(schedule,start))/(stop-start),stop-start

def response_flow(h,m):
    excess=np.maximum(m-h,0);need=np.maximum(h-m,0)
    return np.outer(excess,need)/need.sum() if need.sum()>1e-12 else np.zeros((3,3))

def close(a,b,where='root'):
    if isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys(),(where,'keys')
        for k in a:close(a[k],b[k],where+'.'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),(where,'length')
        for i,(x,y) in enumerate(zip(a,b,strict=True)):close(x,y,where+f'[{i}]')
    elif isinstance(a,(float,np.floating)):
        assert isinstance(b,(int,float)) and math.isfinite(b) and abs(a-b)<=2e-10,(where,a,b)
    else:assert a==b,(where,a,b)

def summarize(rows):
    if not rows:return dict(paths=0,images=0,weighted_probability_mass=0.)
    w=np.array([x['weight'] for x in rows]);total=float(w.sum())
    def mean(k):return float(np.dot(w,np.array([x[k] for x in rows]))/total)
    available=[x for x in rows if x['prefix_available']]
    aw=np.array([x['weight'] for x in available])
    pre_ahead=float(np.dot(aw,[x['prefix_margin_Hz']>1e-10 for x in available])/aw.sum()) if len(aw) else None
    return dict(paths=len({(x['repeat'],x['index']) for x in rows}),images=len({x['index'] for x in rows}),
        transfer_edges=len(rows),weighted_probability_mass=total/3,prefix_available_edges=len(available),
        prefix_unavailable_edges=len(rows)-len(available),human_recipient_already_ahead_prefix_fraction=pre_ahead,
        recipient_emerges_after_choice_fraction=mean('recipient_emerges_later'),
        recipient_weak_prefix_full_and_late_fraction=mean('weak_prefix_full_late'),
        recipient_ahead_full_fraction=mean('recipient_ahead_full'),recipient_ahead_late_fraction=mean('recipient_ahead_late'),
        weighted_prefix_margin_Hz=mean('prefix_margin_Hz'),weighted_full_margin_Hz=mean('full_margin_Hz'),
        weighted_late_margin_Hz=mean('late_margin_Hz'),weighted_neural_latency_ms=1000*mean('L_s'))

def run(registration):
    reg=read(registration)
    assert reg['local_readonly_diagnostic_only'] and pin(__file__)['sha256']==reg['source']['sha256']
    producer=checked(reg['producer_report']);prodreg=checked(producer['registration'])
    assert producer['no_new_fits'] and producer['no_new_native_run'] and producer['no_API'] and not producer['accepted']
    for p in prodreg['pins']:checked(p)
    reviewed=checked(producer['independent_review']);assert reviewed['status']=='passed'
    bank=checked(reviewed['verified_bank']);manifest=checked(producer['input_manifest'])
    prepared=checked(manifest['pins']['prepared']);target=checked(prepared['tasks']['3class']['target'])
    witnesses=checked(producer['private_image_path_witnesses'])
    assert manifest['candidate_stage']=='after_relu_and_frozen_contrast_BEFORE_working_class_scaling'
    assert not manifest['working_class_scaling_already_applied'] and manifest['future_DATA_scaling_application_count_required']==1
    assert manifest['identity']['class_gain_spec']['class_log_gains']==[0.,.05,-.05]
    dataset=target['input_pins']['dataset'];assert pin(dataset['path'])['sha256']==dataset['sha256']
    cpu,wall=time.process_time(),time.monotonic();deadline=wall+reg['worker_watchdog_seconds']
    destination=Path(reg['output']);assert not destination.exists();destination.mkdir()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,R.parent/'work/native_intrinsic_observer_coordination'):
        counts=np.zeros((540,3),dtype=np.int64);pairs=set();trials=set();people=set()
        with Path(dataset['path']).open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                i,c=int(row['vision_sample_index']),int(row['choice_vision']);person=row['subject_id']
                assert row['valid_choice']==row['valid_DT']=='True' and 0<=i<540 and 0<=c<3
                assert row['trial_id'] not in trials and (person,i) not in pairs
                assert target['image_metadata'][str(i)]==[row['source_id'],float(row['noise_level']),int(row['true_label_vision'])]
                counts[i,c]+=1;pairs.add((person,i));trials.add(row['trial_id']);people.add(person)
        assert counts.sum()==10785 and (counts.sum(axis=1)>0).all() and len(people)==20
        h=counts/counts.sum(axis=1)[:,None]
        p=manifest['payloads']['original_technical_evidence'];assert pin(p['path'])['sha256']==p['sha256']
        with np.load(p['path'],allow_pickle=False) as a:
            original=np.array(a['input_evidence']);gain=float(a['gain_hz']);assert np.array_equal(a['index'],np.arange(540))
        p=manifest['payloads']['candidate_DATA_evidence'];assert pin(p['path'])['sha256']==p['sha256']
        candidate=np.load(p['path'],allow_pickle=False)
        assert original.shape==candidate.shape==(540,30,3) and gain==manifest['identity']['gain_hz']
        role_results=[];verified_edges=0
        for n,(record,raw) in enumerate(zip(bank['records'],(original,candidate),strict=True)):
            assert time.monotonic()<deadline
            role=record['role'];assert producer['roles'][n]['role']==witnesses[n]['role']==role
            rows=checked(record['endpoints']);score=checked(record['score'])
            assert len(rows)==1620 and {(r['repeat'],r['index']) for r in rows}=={(r,i) for r in range(3) for i in range(540)}
            assert raw.dtype==np.float64 and np.isfinite(raw).all() and np.min(raw)>=0
            # Independent integer-bin construction, physical Hz dose, fixed u once.
            schedule=raw*(gain*np.exp([0.,.05,-.05]))[None,None,:]
            schedule*=((OLD_EDGES[1:]-OLD_EDGES[:-1])/(EDGES[1:]-EDGES[:-1]))[None,:,None]
            assert float(schedule.max())*.0001<1
            m=np.zeros((540,3));undefined=np.zeros(540,dtype=int)
            for row in rows:
                i,c=row['index'],row['choice']
                if c>=0:m[i,c]+=1/3
                else:undefined[i]+=1
                assert target['image_metadata'][str(i)]==[row['source_id'],row['noise_level'],row['label']]
            assert np.max(abs(m.sum(axis=1)+undefined/3-1))<1e-12
            flows=np.array([response_flow(h[i],m[i]) for i in range(540)])
            edges=[];observations=[]
            for row in rows:
                i,c=row['index'],row['choice'];base=dict(index=i,repeat=row['repeat'],label=row['label'],noise_level=row['noise_level'])
                if c<0:
                    observations.append(dict(base,undefined=True));continue
                L=float(row['L_s']);assert 0<=L<=3
                pre,available=average(schedule[i],L*10000)
                full,_=average(schedule[i],5000);late,_=average(schedule[i],5000,int(EDGES[20]))
                observations.append(dict(base,undefined=False,choice=c,L_s=L,human_modal=bool(h[i,c]==h[i].max()),
                    input_prefix_argmax=np.flatnonzero(pre==pre.max()).tolist() if available else [],native_correct=c==row['label']))
                if m[i,c]-h[i,c]<=1e-12:continue
                for j in range(3):
                    if j==c or h[i,j]-m[i,j]<=1e-12:continue
                    w=float(flows[i,c,j]/m[i,c]);a,b,d=map(float,(pre[j]-pre[c],full[j]-full[c],late[j]-late[c]))
                    edges.append(dict(base,role=role,donor=NAMES[c],recipient=NAMES[j],weight=w,L_s=L,prefix_available=available>0,
                        prefix_margin_Hz=a,full_margin_Hz=b,late_margin_Hz=d,
                        recipient_emerges_later=bool(available and a<=1e-10 and b>1e-10),
                        weak_prefix_full_late=bool(available and a<=1e-10 and b<=1e-10 and d<=1e-10),
                        recipient_ahead_full=b>1e-10,recipient_ahead_late=d>1e-10))
            close(edges,witnesses[n]['needed_response_transfer_edges'],role+'.all_edges')
            close(observations,witnesses[n]['native_observations'],role+'.all_observations')
            verified_edges+=len(edges)
            mass=sum(e['weight'] for e in edges)/3
            assert math.isclose(mass,float(np.maximum(m-h,0).sum()),abs_tol=1e-10,rel_tol=0)
            computed_subsets={name:summarize([e for e in edges if condition(e)]) for name,condition in (
                ('all',lambda e:True),('horse68_74_80',lambda e:e['label']==2 and e['noise_level']<=.8),
                ('dog68_74_80',lambda e:e['label']==1 and e['noise_level']<=.8),
                ('human_wants_horse_from_cow',lambda e:e['donor']=='cow' and e['recipient']=='horse'),
                ('human_wants_dog_from_horse',lambda e:e['donor']=='horse' and e['recipient']=='dog'))}
            close(computed_subsets,producer['roles'][n]['subsets'],role+'.subsets')
            acc_errors=[];dt_errors=[]
            for cell,claim in zip(target['cells'],producer['roles'][n]['cells'],strict=True):
                part=[r for r in rows if r['label']==cell['label'] and r['noise_level']==cell['noise_level']]
                accuracy=sum(r['choice']==cell['label'] for r in part)/len(part)
                dt=float(np.mean([r['L_s']+reviewed['DT_offset_s'] for r in part if r['choice']>=0]))
                close(accuracy,claim['native_accuracy']);close(dt,claim['mean_DT_s'])
                group=[e for e in edges if e['label']==cell['label'] and e['noise_level']==cell['noise_level']]
                close(summarize(group),claim['needed_unique_response_transfer'],role+'.cell')
                for a in NAMES:
                    for b in NAMES:
                        if a!=b:close(summarize([e for e in group if e['donor']==a and e['recipient']==b]),claim['pairs'][a+'->'+b])
                acc_errors.append(abs(accuracy-cell['choice'][cell['label']]));dt_errors.append(abs(dt-cell['DT']))
            close(float(np.mean(acc_errors)),score['metrics']['accuracy_mae'])
            close(float(np.mean(dt_errors)),score['metrics']['DT_mean_mae_s'])
            close(int(undefined.sum()),producer['roles'][n]['undefined_paths'])
            close(float(schedule.max()),producer['roles'][n]['maximum_scheduled_Hz'])
            role_results.append(dict(role=role,verified_edges=len(edges),subsets=computed_subsets,
                undefined_paths=int(undefined.sum()),original_accuracy_MAE=float(np.mean(acc_errors)),original_DT_MAE_s=float(np.mean(dt_errors))))
    result=dict(schema='independent_K3_half_R3_residual_timing_review_v1',status='passed',reviewed_at=datetime.now(timezone.utc).isoformat(),
        source=pin(__file__),registration=pin(registration),producer_report=reg['producer_report'],
        original_native_independent_review=producer['independent_review'],images=540,human_rows=10785,native_paths=3240,
        verified_transfer_edges=verified_edges,roles=role_results,all_private_witnesses_replayed=True,
        physical_schedule_antiderivative_verified=True,fixed_u_applied_once=True,all_class_noise_cells_and_pairs_verified=True,
        original_native_scores_unchanged=True,undefined_outcomes_not_reassigned=True,
        inference='Descriptive timing localization; not evidence that a parameter change will improve native choice. Future input was used only to classify late evidence, never in the recorded prefix or decision.',
        no_new_fits=True,no_new_native_run=True,no_API=True,accepted=False,
        cost=dict(process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,threads=1),
        prior_diagnostic_cost=producer['cost'])
    receipt=save(destination/'report.json',result)
    print(json.dumps(dict(status='passed',report=receipt,verified_transfer_edges=verified_edges,cost=result['cost'])))

if __name__=='__main__':
    def guard(event,args):
        if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):raise RuntimeError('Independent timing review forbids network')
    sys.addaudithook(guard);sys.path.insert(0,str(R))
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--registration',type=Path,required=True)
    run(parser.parse_args().registration)
