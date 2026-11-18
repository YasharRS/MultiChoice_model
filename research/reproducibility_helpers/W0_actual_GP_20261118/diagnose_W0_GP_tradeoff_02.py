"""Read-only native GP tradeoff localization; no hypothetical fit is scored."""
import collections,csv,hashlib,io,json,math,os,statistics,sys,time,zipfile
from datetime import datetime,timezone
from pathlib import Path
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=BASE/'output/filtered_wang_fit_20261118_01';IND=Path(__file__).resolve().parent
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
sys.path.insert(0,str(REPO))
import numpy as np
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def checked(r):assert pin(r['path'])['sha256']==r['sha256'];return read(r['path'])
def stats(values):
    return dict(n=len(values),mean=statistics.fmean(values),median=statistics.median(values),minimum=min(values),maximum=max(values)) if values else None

def main():
    destination=OUT/'W0_GP_tradeoff_diagnostic_02';assert not destination.exists();destination.mkdir()
    reviewpath=IND/'actual_W0_post_R3_GP_R1_review_01.json';assert pin(reviewpath)['sha256']=='4bb9813d8489ea2f9d9acb72ac069af660b87628125fba2408690a48edd5d9dd'
    review=read(reviewpath);bank=checked(review['verified_bank']);lock=checked(bank['bridge_lock']);target=checked(lock['target'])
    H=collections.defaultdict(collections.Counter)
    with Path(target['input_pins']['dataset']['path']).open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            assert r['valid_choice']=='True' and r['valid_DT']=='True'
            H[int(r['vision_sample_index'])][int(r['choice_vision'])]+=1
    assert len(H)==720 and sum(sum(c.values()) for c in H.values())==14324
    probabilities={i:[H[i][c]/sum(H[i].values()) for c in range(4)] for i in range(720)}
    history=checked(review['history']);baseline=next(r for r in history['records'] if r['repeat_ids']==[0] and not any(r['coordinates']));candidate=history['records'][-1]
    records=[baseline,candidate];rows=[checked(r['endpoints']) for r in records];scores=[checked(r['score']) for r in records]
    assert all(len(part)==720 for part in rows)
    indexed=[{r['index']:r for r in part} for part in rows];classes=target['classes']
    changes=[]
    for i,left in indexed[0].items():
        right=indexed[1][i];assert (left['native_seed'],left['slot'])==(right['native_seed'],right['slot'])
        if (left['choice'],left['tie'],left['timeout'])==(right['choice'],right['tie'],right['timeout']):continue
        a,b=left['choice'],right['choice'];h=probabilities[i]
        changes.append(dict(index=i,source_id=right['source_id'],noise_level=right['noise_level'],label=right['label'],old_choice=a,new_choice=b,human_probability_new_minus_old=(h[b] if b>=0 else 0)-(h[a] if a>=0 else 0),old_L_s=left['L_s'],new_L_s=right['L_s']))
    flows=[]
    grouped=collections.defaultdict(list)
    for r in changes:grouped[r['old_choice'],r['new_choice']].append(r)
    for (a,b),part in grouped.items():flows.append(dict(old_choice=classes[a] if a>=0 else 'undefined',new_choice=classes[b] if b>=0 else 'undefined',paths=len(part),mean_human_probability_new_minus_old=statistics.fmean(r['human_probability_new_minus_old'] for r in part),true_class_counts=dict(collections.Counter(classes[r['label']] for r in part))))
    cells=[];bias=[]
    for score in scores:
        bias.append([statistics.fmean(c['model_response'][j]-c['human_response'][j] for c in score['conditions']) for j in range(4)])
    for left,right in zip(scores[0]['conditions'],scores[1]['conditions'],strict=True):
        before=left['model_accuracy']-left['human_accuracy'];after=right['model_accuracy']-right['human_accuracy']
        cells.append(dict(noise_level=right['noise_level'],true_class=classes[right['label']],reference_accuracy_residual=before,GP_accuracy_residual=after,contribution_to_MAE_gain=(abs(before)-abs(after))/20,human_response=right['human_response'][:4],reference_response=left['model_response'][:4],GP_response=right['model_response'][:4]))
    capsule=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/continuous_wang_20261116_v50/independent_Kaggle_notebooks_02/W0_wang_fit_v50_input.bin')
    assert pin(capsule)['sha256']=='4cb272f465253c6ecc6d3bb7f6c6d269cb7aa165aa72f16ab895daff664892f3'
    start,cpu=time.monotonic(),time.process_time()
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):
        with zipfile.ZipFile(capsule) as z:
            with np.load(io.BytesIO(z.read('final_wang_frozen_inputs/evidence.npz')),allow_pickle=False) as a:evidence=np.array(a['input_evidence']);indices=np.array(a['index']);gain=float(a['gain_hz'])
        assert np.array_equal(indices,np.arange(720)) and evidence.shape==(720,30,4) and np.isfinite(evidence).all() and np.all(evidence>=0)
        short=np.rint(np.linspace(0,5000,31)).astype(int);legacy=np.rint(np.linspace(0,10000,31)).astype(int);widths=np.diff(short);dose=np.diff(legacy)/widths
        full=(evidence*np.diff(legacy)[None,:,None]).sum(axis=1)/10000
        details=[]
        for role,part in zip(('reference','GP_candidate'),rows):
            for r in part:
                if r['choice']<0:continue
                i=r['index'];ticks=int(round(r['L_s']*10000));weights=np.clip(ticks-short[:-1],0,widths)*dose;available=float(weights.sum())
                prefix=(evidence[i]*weights[:,None]).sum(axis=0)/available if available>0 else np.zeros(4)
                h=probabilities[i];top=max(h);preferred=[j for j,p in enumerate(h) if p==top]
                rivals={classes[j]:dict(human_probability=h[j],prefix_leads=bool(available>0 and prefix[j]>prefix[r['choice']]),full_dose_leads=bool(full[i,j]>full[i,r['choice']]),late10bin_leads=bool(evidence[i,20:,j].mean()>evidence[i,20:,r['choice']].mean())) for j in range(4) if j!=r['choice']}
                details.append(dict(role=role,index=i,label=r['label'],choice=r['choice'],noise_level=r['noise_level'],L_s=r['L_s'],bins_started=int(np.sum(short[:-1]<ticks)),input_available_before_choice=available>0,human_preferred=preferred,rivals=rivals))
        summary={}
        for role in ('reference','GP_candidate'):
            allrows=[r for r in details if r['role']==role];subsets={'all':allrows,'Car_to_Cow':[r for r in allrows if r['label']==0 and r['choice']==1],'Cup92_correct':[r for r in allrows if r['label']==2 and r['noise_level']==.92 and r['choice']==2],'Pear92_correct':[r for r in allrows if r['label']==3 and r['noise_level']==.92 and r['choice']==3]}
            summary[role]={name:dict(n=len(part),native_latency_s=stats([r['L_s'] for r in part]),bins_started=stats([r['bins_started'] for r in part]),rival_input_witnesses={classes[j]:dict(prefix_leads=sum(classes[j] in r['rivals'] and r['rivals'][classes[j]]['prefix_leads'] for r in part),full_dose_leads=sum(classes[j] in r['rivals'] and r['rivals'][classes[j]]['full_dose_leads'] for r in part),late10bin_leads=sum(classes[j] in r['rivals'] and r['rivals'][classes[j]]['late10bin_leads'] for r in part)) for j in range(4)},human_prefers_Car_over_Cow=sum(0 in r['human_preferred'] and r['choice']==1 for r in part)) for name,part in subsets.items()}
        private=dict(changes=changes,input_timing_witnesses=details,human_targets_local_only=True)
        privatepath=destination/'private_changed_images_and_input_witnesses.json';privatepath.write_text(json.dumps(private,indent=2)+'\n',encoding='utf8')
    report=dict(schema='actual_W0_GP_tradeoff_bottleneck_review_v1',recorded_at=datetime.now(timezone.utc).isoformat(),independent_native_review=pin(reviewpath),source=pin(__file__),private_details=pin(privatepath),changed_images=len(changes),improved_human_image_agreement=sum(r['human_probability_new_minus_old']>0 for r in changes),worse_human_image_agreement=sum(r['human_probability_new_minus_old']<0 for r in changes),flows=sorted(flows,key=lambda r:r['paths'],reverse=True),global_response_bias_by_class=[dict(role=role,values=dict(zip(classes,value))) for role,value in zip(('reference','GP_candidate'),bias)],cells=sorted(cells,key=lambda r:r['contribution_to_MAE_gain'],reverse=True),timing_and_frozen_input_witnesses=summary,input_gain_Hz=gain,input_capsule=pin(capsule),dataset=target['input_pins']['dataset'],plateau_rounds=2,required_bottleneck_review=True,new_fit=False,new_neural_run=False,new_parameter_setting=False,accepted=False,interpretation='Compare changed raw native choices to the actual human image distributions. Prefix/full/late evidence leads are observational witnesses, not counterfactual native scores or proof a new rule will work. No uniform class boost, class/noise normalization or held selection was applied.',verification_CPU_seconds=time.process_time()-cpu,verification_wall_seconds=time.monotonic()-start)
    path=destination/'report.json';path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(report=pin(path),changed_images=len(changes),flows=report['flows'][:5],bias=report['global_response_bias_by_class'],timing=summary)))
if __name__=='__main__':main()
