"""Verify a native-feedback proposal and LP dual certificates without refitting it."""
import argparse
from datetime import datetime,timezone
import hashlib,json,os
from pathlib import Path
import sys,time
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode=True
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R))
import numpy as np
from scipy.optimize import nnls

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def checked(r):
    assert pin(r['path'])['sha256']==r['sha256'],r['path']
    return read(r['path'])

def summarize(score):
    cells=score['conditions'];assert len(cells)==20
    return np.concatenate((
        [c['model_accuracy'] for c in cells],[c['model']['DT'] for c in cells],
        np.sum([[c['model_response'][k]-c['human_response'][k] for k in range(4)] for c in cells],axis=0)/20,
        [score['metrics'][k] for k in ['choice_jsd','tie_fraction','timeout_fraction']]))

def independent_matrix(base,D,hacc,hdt,margins,guard,offset,radius):
    rows=[];rhs=[]
    unit=np.eye(47)
    def store(row,b):rows.append(row);rhs.append(float(b))
    def padded(a):return np.r_[a,np.zeros(44)]
    for j in range(3):
        store(-unit[j]-unit[44+j],0.);store(unit[j]-unit[44+j],0.)
    store(padded([-1.,-1.,-1.]),radius);store(padded([1.,1.,1.]),radius)
    for i in range(20):
        da,dt=padded(D[i]),padded(D[20+i])
        ra,rt=base[i]-hacc[i],base[20+i]-hdt[i]
        store(-da-unit[4+i],ra);store(-dt-unit[24+i],rt)
        store(da-unit[4+i],-ra);store(dt-unit[24+i],-rt)
        store(da,1-base[i]);store(-da,base[i])
        store(dt,offset+3-base[20+i]);store(-dt,base[20+i]-offset)
    store(np.r_[np.zeros(3),-1.,np.ones(20)/(20*margins[0]),np.zeros(23)],0.)
    store(np.r_[np.zeros(3),-1.,np.zeros(20),np.ones(20)/(20*margins[1]),np.zeros(3)],0.)
    for i in range(40,44):
        store(-padded(D[i]),guard[1]+base[i]);store(padded(D[i]),guard[1]-base[i])
    for i,g in [(44,guard[0]),(45,guard[2]),(46,guard[3])]:
        store(padded(D[i]),g-base[i]);store(-padded(D[i]),base[i])
    return np.asarray(rows),np.asarray(rhs)

def certificate(A,b,x,c,radius,*,cap=None):
    if cap is not None:
        row=np.zeros(47);row[3]=1.;A=np.vstack([A,row]);b=np.r_[b,cap]
    lower=np.r_[np.full(3,-radius),np.zeros(44)]
    A=np.vstack([A,-np.eye(47),np.eye(47)[:3]])
    b=np.r_[b,-lower,np.full(3,radius)]
    slack=b-A@x
    assert np.min(slack)>=-1e-8
    active=slack<=1e-7
    multipliers,residual=nnls(A[active].T,-c,maxiter=10000)
    stationarity=float(np.max(np.abs(A[active].T@multipliers+c)))
    dual=float(-b[active]@multipliers);primal=float(c@x)
    complementarity=float(np.max(np.abs(multipliers*slack[active])))
    assert stationarity<=1e-8 and abs(primal-dual)<=1e-8 and complementarity<=1e-8
    return dict(primal=primal,dual=dual,gap=primal-dual,stationarity_inf=stationarity,
                complementarity_inf=complementarity,active_constraints=int(np.sum(active)),
                multiplier_min=float(np.min(multipliers)))

def main(regpath):
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    for p in reg['pins']:assert pin(p['path'])['sha256']==p['sha256']
    producer=checked(reg['producer_registration']);report=checked(reg['producer_report'])
    assert report['registration']==reg['producer_registration']
    cpu,wall=time.process_time(),time.monotonic()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        history=checked(producer['history']);previous=checked(producer['history_review'])
        archive=checked(producer['nominal_archive']);assert previous['status']=='passed'
        assert len(history['records'])==5 and len(history['rounds'])==2
        scores={tuple(r['class_gain_spec']['coordinates']):checked(r['score']) for r in history['records']}
        ref=scores[(0.,0.,0.)];nom=archive['score'];base=summarize(nom)
        D=np.empty((47,3));center=summarize(ref)
        D[:,0]=(summarize(scores[(.05,0.,0.)])-center)/.05
        D[:,1]=(summarize(scores[(0.,.05,0.)])-summarize(scores[(0.,-.05,0.)]))/.1
        D[:,2]=(summarize(scores[(0.,0.,.05)])-center)/.05
        for s in [*scores.values(),nom]:
            assert s['actual_native_objective'] and s['complete_coverage'] and s['paired_reference_verified']
            assert s['repeats']==[0] and s['native_paths']==720 and s['target_sha256']==history['target_sha256']
            assert s['DT_offset_s']==ref['DT_offset_s']==.40484409904298024
            assert [(c['noise_level'],c['label'],c['human_accuracy'],c['human']) for c in s['conditions']]==[(c['noise_level'],c['label'],c['human_accuracy'],c['human']) for c in ref['conditions']]
        hacc=np.array([c['human_accuracy'] for c in ref['conditions']]);hdt=np.array([c['human']['DT'] for c in ref['conditions']])
        margins=np.array(producer['human_human_margins']);guard=[ref['metrics'][k] for k in ['choice_jsd','max_response_bias','tie_fraction','timeout_fraction']]
        A,b=independent_matrix(base,D,hacc,hdt,margins,guard,ref['DT_offset_s'],producer['log_gain_radius'])
        arrays=report['private_sensitivity_arrays'];assert pin(arrays['path'])['sha256']==arrays['sha256']
        with np.load(arrays['path'],allow_pickle=False) as saved:
            assert np.max(np.abs(saved['base']-base))<1e-12 and np.max(np.abs(saved['jacobian']-D))<1e-12
            assert saved['A'].shape==A.shape==(184,47) and saved['b'].shape==b.shape==(184,)
            assert np.max(np.abs(saved['A']-A))<1e-12 and np.max(np.abs(saved['b']-b))<1e-12
            x0,x=saved['primary_solution'],saved['solution']
        c0=np.zeros(47);c0[3]=1.;c1=np.zeros(47);c1[44:]=1.
        primary=certificate(A,b,x0,c0,producer['log_gain_radius'])
        secondary=certificate(A,b,x,c1,producer['log_gain_radius'],cap=primary['primal']+1e-10)
        prediction=base+D@x[:3]
        J=max(float(np.mean(np.abs(prediction[:20]-hacc))/margins[0]),float(np.mean(np.abs(prediction[20:40]-hdt))/margins[1]))
        result=report['result'];assert np.max(np.abs(np.array(result['coordinates'])-x[:3]))<1e-14
        assert abs(J-result['predicted_J'])<1e-12 and abs(J-primary['primal'])<1e-8
        assert report['proposed_intrinsic_parameters']==archive['actual_parameters']
        assert report['duplicate_measured_points']==[] and report['proposal_screen_passed'] is True
        assert 1-J/ref['objective']['J']>=producer['minimum_predicted_relative_J_gain']
        out=Path(reg['output']);out.mkdir(exist_ok=False)
        value=dict(schema='W0_native_feedback_independent_proposal_review_v1',status='passed',
            created_at=datetime.now(timezone.utc).isoformat(),registration=pin(regpath),
            producer_registration=reg['producer_registration'],producer_report=reg['producer_report'],
            all184_constraints_independently_rebuilt=True,all47_by3_actual_sensitivity_entries_replayed=True,
            primary_dual_certificate=primary,secondary_dual_certificate=secondary,
            coordinates=result['coordinates'],class_log_gains=result['class_log_gains'],
            proposed_intrinsic_parameters=archive['actual_parameters'],
            predicted_J_not_actual=J,predicted_gain_not_actual=1-J/ref['objective']['J'],
            native_interaction_and_improvement_unverified=True,
            full_circuit_720_image_R1_required_before_qualification=True,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),status='passed',CPU_seconds=value['process_CPU_seconds'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    main(p.parse_args().registration)
