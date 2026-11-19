"""Independent target, grouped association and normal-equation replay; no refit."""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,time

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def checked(v):
    assert pin(v['path'])['sha256']==v['sha256'];return read(v['path'])

def run(registration):
    reg=read(registration)
    for v in reg['pins']:assert pin(v['path'])['sha256']==v['sha256']
    assert reg['source']==pin(__file__)
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        import numpy as np
        report=checked(reg['producer_report']);fitreg=checked(report['registration']);inputs=fitreg['inputs']
        assert pin(fitreg['source']['path'])==fitreg['source']
        replay=checked(inputs['replay']);record=next(x for x in replay['tasks'] if x['task']=='4class')
        phi=np.load(record['feature_array']['path'],allow_pickle=False)
        assert pin(record['feature_array']['path'])['sha256']==record['feature_array']['sha256']
        assert pin(record['head']['path'])['sha256']==record['head']['sha256']
        with np.load(record['head']['path'],allow_pickle=False) as z:w=np.array(z['weights'],dtype=np.float64)
        bank=checked(inputs['native_bank']);lock=checked(bank['bridge_lock']);target=checked(lock['target']);samples=checked(record['feature_plan'])['features']['samples']
        chosen=bank['records'][0];rows=checked(chosen['endpoints']);assert chosen['repeat_ids']==[0,1,2]
        assert target['observations']==14324 and len(samples)==720 and target['classes']==['car','cow','cup','pear']
        meta={i:[s['source_id'],s['noise_level'],s['label']] for i,s in enumerate(samples)}
        assert all(meta[i]==target['image_metadata'][str(i)] for i in range(720))
        human=np.zeros((720,4));native=np.zeros((720,4));counts=np.zeros(720,dtype=int);people=set();seen=set();ids=set()
        dataset=inputs['human_dataset'];assert pin(dataset['path'])['sha256']==dataset['sha256']==target['input_pins']['dataset']['sha256']
        with Path(dataset['path']).open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                i=int(row['vision_sample_index']);person=row['subject_id'];choice=int(row['choice_vision'])
                assert i in range(720) and choice in range(4) and row['task']=='4class' and row['valid_choice']==row['valid_DT']=='True'
                assert [row['source_id'],float(row['noise_level']),int(row['true_label_vision'])]==meta[i]
                assert (i,person) not in seen and row['trial_id'] not in ids
                seen.add((i,person));ids.add(row['trial_id']);people.add(person);counts[i]+=1;human[i,choice]+=1
        assert len(seen)==14324 and len(people)==20 and counts.min()>=18 and counts.max()<=20
        human/=counts[:,None];seen_native=set();undefined=0
        for row in rows:
            i,rep,c=row['index'],row['repeat'],row['choice'];assert i in range(720) and rep in range(3) and (i,rep) not in seen_native
            assert [row['source_id'],row['noise_level'],row['label']]==meta[i]
            if c in range(4):assert not row['tie'] and not row['timeout'];native[i,c]+=1/3
            else:assert c==-1 and row['tie']!=row['timeout'];undefined+=1
            seen_native.add((i,rep))
        assert len(seen_native)==2160
        b=np.array([-1.,3.,-1.,-1.]);y=(human-native)@b/12.
        private=report['private_fit'];assert pin(private['path'])==private
        with np.load(private['path'],allow_pickle=False) as z:arrays={k:np.array(z[k]) for k in z.files}
        for name,actual in [('y',y),('human',human),('native',native),('original_head',w)]:assert np.array_equal(arrays[name],actual),name
        protocol=checked(inputs['protocol']);sources=np.array([s['source_id'] for s in samples]);unique=set(sources)
        mapping={}
        for fold in protocol['tasks']['4class']['folds']['source']:
            held=set(fold['validation_ids']);assert held<=unique and not held&set(mapping) and set(fold['train_ids'])==unique-held
            mapping.update({s:int(fold['fold']) for s in held})
        assert set(mapping)==unique and len(unique)==144
        folds=np.array([mapping[s] for s in sources]);assert np.array_equal(folds,arrays['folds']) and all(sum(sources==s)==5 for s in unique)
        u,s,_=np.linalg.svd(w,full_matrices=False);rank=int(sum(s>np.finfo(float).eps*max(w.shape)*s[0]));q=u[:,:rank]
        early=np.mean(phi[:,:6],axis=1);x=early-(early@q)@q.T
        prediction=np.full(720,np.nan);meanpred=np.full(720,np.nan);passes=[];normal_errors=[]
        for slot,f in enumerate(sorted(set(folds))):
            train,held=folds!=f,folds==f;gram=x[train].T@x[train];strength=np.trace(gram)/256.;rhs=x[train].T@y[train];a=arrays['fold_coefficients'][slot]
            err=float(np.max(np.abs((gram+strength*np.eye(256))@a-rhs)));assert err<=1e-8*max(1.,np.max(np.abs(rhs)))
            normal_errors.append(err);prediction[held]=x[held]@a;meanpred[held]=np.mean(y[train])
            losses=[float(np.mean((y[held]-p)**2)) for p in [prediction[held],np.zeros(held.sum()),meanpred[held]]]
            passes.append(losses[0]+1e-12<min(losses[1:]));r=report['folds'][slot]
            assert r['fold']==f and r['qualified']==passes[-1] and abs(r['lambda_ridge']-strength)<1e-12
            for key,value in zip(['direction','zero','trainmean'],losses):assert abs(r['scores'][key]['MSE']-value)<1e-14
        assert np.array_equal(prediction,arrays['prediction']) and np.array_equal(meanpred,arrays['trainmean_prediction'])
        losses=[float(np.mean((y-p)**2)) for p in [prediction,np.zeros(720),meanpred]]
        for key,value in zip(['direction','zero','trainmean'],losses):assert abs(report['scores'][key]['MSE']-value)<1e-14
        qualified=bool(losses[0]+1e-12<min(losses[1:]) and sum(passes)>=4);assert qualified==report['qualified']
        if qualified:
            headpin=report['candidate_head'];evpin=report['candidate_evidence'];assert pin(headpin['path'])==headpin and pin(evpin['path'])==evpin
            head=np.load(headpin['path'],allow_pickle=False);ev=np.load(evpin['path'],allow_pickle=False);a=arrays['final_direction'];bounds=report['bounds'];scale=bounds['scale']
            assert np.array_equal(w+a[:,None]*b,head) and np.array_equal(np.maximum(phi@head,0.),ev)
            strength=report['final_fit']['lambda_ridge'];rhs=x.T@y;err=float(np.max(np.abs((x.T@x+strength*np.eye(256))@(a/scale)-rhs)))
            assert err<=1e-8*max(1.,np.max(np.abs(rhs))) and np.linalg.norm(w.T@a)<1e-10
            normal_errors.append(err);pre=phi@w;action=phi@(head-w)
            assert np.max(np.abs(action[:,:6]))<=.05*np.max(np.abs(pre[:,:6]))*(1+1e-9)
            assert np.max(np.abs(action))<=.05*np.max(np.abs(pre))*(1+1e-9) and np.linalg.norm(head-w)<=.05*np.linalg.norm(w)*(1+1e-9)
            assert np.array_equal(np.zeros((1,256))@head,np.zeros((1,4)))
            width=np.diff(np.rint(np.linspace(500,10500,31)))/np.diff(np.rint(np.linspace(500,5500,31)))
            maxprob=float(np.max(ev*record['gain_hz']*width[None,:,None])*.0001);assert maxprob<1 and abs(maxprob-bounds['max_scheduled_step_probability'])<1e-12
        else:assert report['candidate_head'] is report['candidate_evidence'] is None and 'final_direction' not in arrays
        result=dict(schema='independent_W0_CowRest_shared_native_residual_replay_v1',status='passed',reviewed_at=datetime.now(timezone.utc).isoformat(),
            source=pin(__file__),registration=pin(registration),producer_report=reg['producer_report'],
            human_rows=14324,people=20,images=720,original_native_R3_paths=2160,undefined_native_paths_kept=undefined,
            independently_rebuilt_unmasked_full_residual=True,normal_equations_replayed=5+int(qualified),maximum_normal_error=max(normal_errors),
            qualified=qualified,qualified_folds=sum(passes),MSE_direction=losses[0],MSE_zero=losses[1],MSE_trainmean=losses[2],
            raw_Wang_J_or_guard_improvement_measured=False,no_independent_population_validation_claim=True,
            candidate_head=report['candidate_head'],candidate_evidence=report['candidate_evidence'],
            CPU_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False)
    out=Path(reg['output']);out.mkdir(exist_ok=False)
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status='passed',qualified=qualified,qualified_folds=sum(passes),report=pin(out/'report.json'))))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);run(p.parse_args().registration)
