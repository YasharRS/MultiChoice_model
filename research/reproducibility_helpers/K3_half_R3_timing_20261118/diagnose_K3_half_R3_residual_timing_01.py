"""One read-only localization on the newly reviewed half-head, all images.

Human fractional residuals identify overused and needed responses, including
nonmodal responses on overaccurate images. They never alter native choices,
weights, targets, clocks, or the registered native cost.
"""
import argparse, collections, csv, hashlib, io, json, math, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=Path(__file__).resolve().parent
METHOD=dict(schema='reviewed_K3_half_R3_residual_timing_method_v1',images=540,human_rows=10785,
    roles=['reference','candidate'],actual_paths_per_role=1620,repeat_ids=[0,1,2],
    input_onset_ms=50.,input_end_ms=550.,simulation_ms=3000.,dt_ms=.1,rate_dose='preserve_expected_events',
    L_clock='Stored L_s is relative to sensory onset; input prefixes use relative0..5000 ticks.',
    frozen_class_log_gains=[0.,.05,-.05],class_scaling_count=1,
    input_stage='manifest arrays are already after ReLU/frozencontrast, before fixed class scaling',
    primary_cost_and_targets_unchanged=True,all_images_and_native_undefined_outcomes_retained=True,
    human_image_summary='available selected subject rows per image; descriptive image-level pool, not a replacement for the subject-balanced cost',
    transfer_rule='for actual unique response c with modelP[c]>humanP[c], weight(c->j)=(modelP[c]-humanP[c])/modelP[c] * max(humanP[j]-modelP[j],0)/sum(positive needs)',
    flow_mass_units='probability mass summed across images; each three-path total divided by3, not a probability bounded by1 for the full cohort',
    undefined_rule='ties/timeouts remain in model probabilities and original cost; their deficits are reported separately, never assigned a winner',
    windows='prefix at each actual decision, first6, full30 and last10 bins fixed; no window/parameter fit or grid',
    inference='Prefix/full/late leads are observational witnesses, not causal sensitivities, native counterfactual scores, or a promised repair',
    new_fits=0,new_native_runs=0,API_calls=0)

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def checked(p):
    assert pin(p['path'])['sha256']==p['sha256'],('Changed pin',p['path'])
    return read(p['path'])
def save(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)

SHORT=np.rint(np.linspace(0,5000,31)).astype(int)
OLD=np.rint(np.linspace(0,10000,31)).astype(int)
WIDTH=np.diff(SHORT);DOSE=np.diff(OLD)/WIDTH

def time_average(schedule,ticks,*,start=0):
    """Actual scheduled Hz averaged over available sensory-input ticks only."""
    stop=min(max(float(ticks),0.),5000.)
    duration=np.clip(np.minimum(SHORT[1:],stop)-np.maximum(SHORT[:-1],start),0,None)
    available=float(duration.sum())
    return ((schedule*duration[:,None]).sum(axis=0)/available if available else np.zeros(3)),available

def desired_edges(human,model,choice):
    assert len(human)==len(model)==3 and choice in range(3)
    need=np.maximum(np.asarray(human)-np.asarray(model),0.)
    excess=float(model[choice]-human[choice]);mass=float(need.sum())
    if excess<=1e-12 or mass<=1e-12:return []
    assert model[choice]>0
    return [(j,excess/float(model[choice])*float(need[j])/mass) for j in range(3)
            if j!=choice and need[j]>1e-12]

def summary(rows):
    total=math.fsum(x['weight'] for x in rows)
    if not rows:return dict(paths=0,images=0,weighted_probability_mass=0.)
    def weighted(key):return math.fsum(x['weight']*x[key] for x in rows)/total
    available=[x for x in rows if x['prefix_available']]
    valid_mass=math.fsum(x['weight'] for x in available)
    return dict(paths=len({(x['repeat'],x['index']) for x in rows}),images=len({x['index'] for x in rows}),
        transfer_edges=len(rows),weighted_probability_mass=total/3,
        prefix_available_edges=len(available),prefix_unavailable_edges=len(rows)-len(available),
        human_recipient_already_ahead_prefix_fraction=math.fsum(x['weight']*(x['prefix_margin_Hz']>1e-10) for x in available)/valid_mass if valid_mass else None,
        recipient_emerges_after_choice_fraction=weighted('recipient_emerges_later'),
        recipient_weak_prefix_full_and_late_fraction=weighted('weak_prefix_full_late'),
        recipient_ahead_full_fraction=weighted('recipient_ahead_full'),recipient_ahead_late_fraction=weighted('recipient_ahead_late'),
        weighted_prefix_margin_Hz=weighted('prefix_margin_Hz'),weighted_full_margin_Hz=weighted('full_margin_Hz'),
        weighted_late_margin_Hz=weighted('late_margin_Hz'),weighted_neural_latency_ms=1000*weighted('L_s'))

def run(registration):
    reg=read(registration);assert reg['method']==METHOD and pin(__file__)['sha256']==reg['source']['sha256']
    assert reg['local_readonly_diagnostic_only'] is True
    report=checked(reg['independent_review']);assert report['status']=='passed' and report['no_new_fit']
    bank=checked(report['verified_bank']);manifest=checked(reg['input_manifest'])
    assert manifest['candidate_stage']=='after_relu_and_frozen_contrast_BEFORE_working_class_scaling'
    assert manifest['working_class_scaling_already_applied'] is False and manifest['future_DATA_scaling_application_count_required']==1
    identity=manifest['identity'];assert identity['class_gain_spec']['class_log_gains']==[0.,.05,-.05]
    assert manifest['pins']['paired_plan']['sha256']==report['plan_provenance']['paired_plan']['sha256']
    prepared=checked(manifest['pins']['prepared']);target=checked(prepared['tasks']['3class']['target'])
    assert target['images']==540 and target['observations']==10785 and target['classes']==['cow','dog','horse']
    H=collections.defaultdict(collections.Counter);people=set();trialids=set();pairs=set()
    dataset=target['input_pins']['dataset'];assert pin(dataset['path'])['sha256']==dataset['sha256']
    with Path(dataset['path']).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            i,c=int(row['vision_sample_index']),int(row['choice_vision']);person=row['subject_id']
            assert row['valid_choice']==row['valid_DT']=='True' and row['trial_id'] not in trialids and (person,i) not in pairs
            assert target['image_metadata'][str(i)]==[row['source_id'],float(row['noise_level']),int(row['true_label_vision'])]
            H[i][c]+=1;people.add(person);trialids.add(row['trial_id']);pairs.add((person,i))
    assert len(H)==540 and sum(sum(v.values()) for v in H.values())==10785 and len(people)==20
    human={i:np.array([H[i][c]/sum(H[i].values()) for c in range(3)]) for i in range(540)}
    original=manifest['payloads']['original_technical_evidence'];assert pin(original['path'])['sha256']==original['sha256']
    with np.load(original['path'],allow_pickle=False) as a:
        reference=np.array(a['input_evidence']);gain=float(a['gain_hz']);assert np.array_equal(a['index'],np.arange(540))
    candidate_pin=manifest['payloads']['candidate_DATA_evidence'];assert pin(candidate_pin['path'])['sha256']==candidate_pin['sha256']
    candidate=np.load(candidate_pin['path'],allow_pickle=False);assert candidate.shape==reference.shape==(540,30,3)
    assert gain==identity['gain_hz'] and gain>0
    start,cpu=time.monotonic(),time.process_time();deadline=start+reg['worker_watchdog_seconds']
    destination=Path(reg['output']);assert not destination.exists();destination.mkdir()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    all_details=[];role_reports=[];class_names=target['classes']
    with numerical_slot(state_lock,R.parent/'work/native_intrinsic_observer_coordination'):
        for record,evidence in zip(bank['records'],(reference,candidate),strict=True):
            assert time.monotonic()<deadline,'Read-only diagnostic watchdog expired'
            role=record['role'];rows=checked(record['endpoints']);assert len(rows)==1620 and {r['repeat'] for r in rows}=={0,1,2}
            assert evidence.dtype==np.float64 and np.isfinite(evidence).all() and np.min(evidence)>=0
            scheduled=evidence*np.exp(np.array([0.,.05,-.05]))[None,None,:]*gain*DOSE[None,:,None]
            assert np.isfinite(scheduled).all() and scheduled.min()>=0 and scheduled.max()*.0001<1
            M=np.zeros((540,3));undefined=np.zeros(540)
            for row in rows:
                if row['choice']>=0:M[row['index'],row['choice']]+=1/3
                else:undefined[row['index']]+=1/3
            assert np.allclose(M.sum(axis=1)+undefined,1.,atol=1e-12,rtol=0)
            edges=[];observations=[]
            for row in rows:
                i=row['index'];label=row['label'];noise=row['noise_level'];c=row['choice']
                assert target['image_metadata'][str(i)]==[row['source_id'],noise,label]
                h=human[i]
                if c<0:
                    observations.append(dict(index=i,repeat=row['repeat'],label=label,noise_level=noise,undefined=True))
                    continue
                L=float(row['L_s']);assert 0<=L<=3.
                prefix,available=time_average(scheduled[i],L*10000)
                full,_=time_average(scheduled[i],5000);late,_=time_average(scheduled[i],5000,start=int(SHORT[20]))
                observations.append(dict(index=i,repeat=row['repeat'],label=label,noise_level=noise,undefined=False,
                    choice=c,L_s=L,human_modal=bool(h[c]==h.max()),input_prefix_argmax=np.flatnonzero(prefix==prefix.max()).tolist() if available else [],
                    native_correct=c==label))
                for j,weight in desired_edges(h,M[i],c):
                    pre,whole,tail=map(float,(prefix[j]-prefix[c],full[j]-full[c],late[j]-late[c]))
                    edges.append(dict(role=role,index=i,repeat=row['repeat'],label=label,noise_level=noise,
                        donor=class_names[c],recipient=class_names[j],weight=weight,L_s=L,prefix_available=available>0,
                        prefix_margin_Hz=pre,full_margin_Hz=whole,late_margin_Hz=tail,
                        recipient_emerges_later=bool(available and pre<=1e-10 and whole>1e-10),
                        weak_prefix_full_late=bool(available and pre<=1e-10 and whole<=1e-10 and tail<=1e-10),
                        recipient_ahead_full=whole>1e-10,recipient_ahead_late=tail>1e-10))
            # Flow weights account for all overused UNIQUE-response probability;
            # undefined-response excess remains explicit and unassigned.
            expected=sum(float(np.maximum(M[i]-human[i],0).sum()) for i in range(540))
            actual=math.fsum(e['weight'] for e in edges)/3
            assert math.isclose(expected,actual,rel_tol=0,abs_tol=1e-10)
            summaries=[]
            for cell in target['cells']:
                group=[e for e in edges if e['label']==cell['label'] and e['noise_level']==cell['noise_level']]
                part=[r for r in rows if r['label']==cell['label'] and r['noise_level']==cell['noise_level']]
                response=[sum(r['choice']==c for r in part)/len(part) for c in range(3)]
                accuracy=response[cell['label']];summaries.append(dict(label=class_names[cell['label']],noise_level=cell['noise_level'],
                    human_accuracy=cell['choice'][cell['label']],native_accuracy=accuracy,accuracy_signed_residual=accuracy-cell['choice'][cell['label']],
                    mean_DT_s=math.fsum(r['L_s']+report['DT_offset_s'] for r in part if r['choice']>=0)/sum(r['choice']>=0 for r in part),
                    human_DT_s=cell['DT'],undefined_paths=sum(r['choice']<0 for r in part),needed_unique_response_transfer=summary(group),
                    pairs={a+'->'+b:summary([e for e in group if e['donor']==a and e['recipient']==b]) for a in class_names for b in class_names if a!=b}))
            subsets={name:summary([e for e in edges if condition(e)]) for name,condition in (
                ('all',lambda e:True),('horse68_74_80',lambda e:e['label']==2 and e['noise_level']<=.8),
                ('dog68_74_80',lambda e:e['label']==1 and e['noise_level']<=.8),
                ('human_wants_horse_from_cow',lambda e:e['donor']=='cow' and e['recipient']=='horse'),
                ('human_wants_dog_from_horse',lambda e:e['donor']=='horse' and e['recipient']=='dog'))}
            score=checked(record['score']);computed_acc=math.fsum(abs(c['accuracy_signed_residual']) for c in summaries)/15
            computed_DT=math.fsum(abs(c['mean_DT_s']-c['human_DT_s']) for c in summaries)/15
            assert math.isclose(computed_acc,score['metrics']['accuracy_mae'],abs_tol=1e-12,rel_tol=0)
            assert math.isclose(computed_DT,score['metrics']['DT_mean_mae_s'],abs_tol=1e-12,rel_tol=0)
            role_reports.append(dict(role=role,native_score=record['score'],subsets=subsets,cells=summaries,
                unique_response_probability_excess_mass=actual,undefined_response_probability_mass=float(undefined.sum()),
                undefined_paths=sum(x['undefined'] for x in observations),human_modal_mismatch_paths=sum(not x['undefined'] and not x['human_modal'] for x in observations),
                maximum_scheduled_Hz=float(scheduled.max())))
            all_details.append(dict(role=role,needed_response_transfer_edges=edges,native_observations=observations))
        private=save(destination/'private_image_path_witnesses.json',all_details)
    result=dict(schema='newly_reviewed_K3_half_R3_residual_timing_diagnostic_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
        registration=pin(registration),method=METHOD,source=pin(__file__),independent_review=reg['independent_review'],input_manifest=reg['input_manifest'],
        human_rows=10785,images=540,native_paths=3240,roles=role_reports,private_image_path_witnesses=private,
        original_native_cost_reproduced_without_refit=True,all_native_undefined_outcomes_kept=True,
        accepted=False,no_new_fits=True,no_new_native_run=True,no_API=True,
        cost=dict(process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,threads=1))
    receipt=save(destination/'report.json',result)
    print(json.dumps(dict(report=receipt,candidate_subsets=role_reports[1]['subsets'],cost=result['cost']),allow_nan=False))

if __name__=='__main__':
    def no_network(event,values):
        if event in ('socket.connect','socket.connect_ex','socket.getaddrinfo','socket.bind'):
            raise RuntimeError('This local timing diagnostic forbids network access')
    sys.addaudithook(no_network)
    sys.path.insert(0,str(R));p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True)
    args=p.parse_args();run(args.registration)
