"""Localize the measured paired intervention; no parameter fit or new model."""
import argparse,collections,csv,hashlib,json,math,os,statistics,sys,time
from pathlib import Path
from datetime import datetime,timezone
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def read(p):return json.loads(Path(p).read_bytes())
def checked(p):assert pin(p['path'])['sha256']==p['sha256'];return read(p['path'])
def state(row):return 'tie' if row['tie'] else 'timeout' if row['timeout'] else str(row['choice'])
def main(regpath):
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    for p in reg['pins']:assert pin(p['path'])['sha256']==p['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        review=checked(reg['native_review']);assert review['status']=='passed'
        bank=checked(review['verified_bank']);assert bank['schema']=='shared_K3_cowhorse_pair_verified_native_bank_v1'
        target=checked(bank['target']);assert target['classes']==['cow','dog','horse']
        records={r['role']:r for r in bank['records']};rows={role:checked(record['endpoints']) for role,record in records.items()}
        indexed={role:{r['index']:r for r in values} for role,values in rows.items()};assert all(set(d)==set(range(540)) for d in indexed.values())
        human=collections.defaultdict(lambda:[0,0,0]);counts=collections.Counter();people=set();pairs=set()
        dataset=target['input_pins']['dataset'];assert pin(dataset['path'])['sha256']==dataset['sha256']
        with Path(dataset['path']).open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                i=int(row['vision_sample_index']);p=row['subject_id'];c=int(row['choice_vision'])
                assert row['valid_choice']==row['valid_DT']=='True' and (i,p) not in pairs and c in range(3)
                pairs.add((i,p));people.add(p);human[i][c]+=1;counts[i]+=1
        assert len(pairs)==10785 and len(people)==20 and set(counts)==set(range(540))
        cells=[];bias={role:[0.,0.,0.] for role in rows};flows=collections.Counter();changed=[];newties=[];newtimeouts=[];latencies=[]
        for i in range(540):
            old,new=indexed['reference'][i],indexed['candidate'][i]
            assert (old['native_seed'],old['slot'],old['label'],old['noise_level'])==(new['native_seed'],new['slot'],new['label'],new['noise_level'])
            if state(old)!=state(new):
                flow=(state(old),state(new));flows[flow]+=1
                delta=(human[i][new['choice']]/counts[i] if new['choice']>=0 else 0.)-(human[i][old['choice']]/counts[i] if old['choice']>=0 else 0.)
                changed.append(dict(index=i,label=old['label'],noise=old['noise_level'],before=state(old),after=state(new),human_agreement_probability_delta=delta,
                    old_L_s=old['L_s'],new_L_s=new['L_s']))
            if new['tie'] and not old['tie']:newties.append(i)
            if new['timeout'] and not old['timeout']:newtimeouts.append(i)
            if old['choice']>=0 and new['choice']>=0:latencies.append(new['L_s']-old['L_s'])
        for cell in target['cells']:
            key=(cell['noise_level'],cell['label']);images=[i for i in range(540) if (indexed['reference'][i]['noise_level'],indexed['reference'][i]['label'])==key]
            assert len(images)==36
            probabilities={role:[sum(d[i]['choice']==c for i in images)/36 for c in range(3)] for role,d in indexed.items()}
            for role,p in probabilities.items():
                for c in range(3):bias[role][c]+=(p[c]-cell['choice'][c])/15
            olderror=abs(probabilities['reference'][cell['label']]-cell['choice'][cell['label']]);newerror=abs(probabilities['candidate'][cell['label']]-cell['choice'][cell['label']])
            cells.append(dict(label=cell['label'],noise=cell['noise_level'],human_choice=cell['choice'][:3],native_choice=probabilities,
                old_accuracy_error=olderror,new_accuracy_error=newerror,contribution_delta=(newerror-olderror)/15,
                changed_outcomes=sum(x['index'] in images for x in changed),new_ties=sum(i in images for i in newties),new_timeouts=sum(i in images for i in newtimeouts)))
        actual_delta=sum(c['contribution_delta'] for c in cells)
        expected=review['candidate']['metrics']['accuracy_mae']-review['reference']['metrics']['accuracy_mae']
        assert math.isclose(actual_delta,expected,rel_tol=0,abs_tol=1e-12)
        for role in bias:assert math.isclose(max(map(abs,bias[role])),review[role]['metrics']['max_response_bias'],rel_tol=0,abs_tol=1e-12)
        direction=[-b+statistics.fmean(bias['candidate']) for b in bias['candidate']]
        assert abs(sum(direction))<1e-12
        result=dict(schema='actual_K3_CowHorse_feature_R1_change_localization_v1',status='completed',created_at=datetime.now(timezone.utc).isoformat(),registration=pin(regpath),
            independent_native_review=reg['native_review'],coverage=dict(images=540,paths=1080,human_rows=10785,people=20,cells=15),
            changed_outcomes=len(changed),transitions=[dict(before=a,after=b,count=n) for (a,b),n in sorted(flows.items())],
            human_image_agreement=dict(improved=sum(x['human_agreement_probability_delta']>1e-12 for x in changed),worse=sum(x['human_agreement_probability_delta']< -1e-12 for x in changed),unchanged=sum(abs(x['human_agreement_probability_delta'])<=1e-12 for x in changed),
                note='Descriptive image-matched response-pool agreement only; undefined native responses receive no agreement credit, no response is imputed.'),
            signed_class_response_bias=bias,centered_negative_marginal_bias_not_a_cost_descent_direction=direction,
            descent_direction_is_not_native_gradient_or_optimized_weight=True,no_new_strength_or_parameter_selected=True,
            new_ties=len(newties),new_timeouts=len(newtimeouts),new_timeouts_by_true_class=dict(collections.Counter(str(indexed['reference'][i]['label']) for i in newtimeouts)),
            unique_in_both_latency_shift=dict(images=len(latencies),mean_s=statistics.fmean(latencies),minimum_s=min(latencies),maximum_s=max(latencies),median_s=statistics.median(latencies),slower_images=sum(v>1e-12 for v in latencies),faster_images=sum(v< -1e-12 for v in latencies)),
            cell_contributions=cells,accuracy_error_delta_verified=actual_delta,
            interpretation='Only one bounded shared feature-dependent Cow-Horse head correction changed, at the same relative class strengths/globalDATAgain1/tauE24. Earlier conditional residual MSE improvement did not establish native improvement. Use these actual within-image choice/latency changes to localize the failed native transfer; this is not a new cost gradient or optimized parameter proposal.',
            no_API=True,no_new_fits=True,no_new_native_run=True,accepted=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
        out=Path(reg['output']);out.mkdir()
        with (out/'private_changed_images.json').open('x',encoding='utf8',newline='\n') as f:json.dump(changed,f,indent=2,allow_nan=False);f.write('\n')
        result['private_changed_images']=pin(out/'private_changed_images.json')
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),changed_outcomes=len(changed),bias=bias,CPU_seconds=result['process_CPU_seconds'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);main(p.parse_args().registration)
