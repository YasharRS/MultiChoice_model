"""One bounded local proposal from measured native finite differences.

The linear response approximation is only a proposal engine. It never replaces
the circuit, its decisions, its behavioral clock, or its eventual measured cost.
"""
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
from scipy.optimize import linprog

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();b=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def checked(r):
    assert pin(r['path'])['sha256']==r['sha256'],r['path']
    return read(r['path'])

def observable(score):
    cells=score['conditions']
    assert len(cells)==20 and score['repeats']==[0] and score['native_paths']==720
    assert score['actual_native_objective'] and score['complete_coverage'] and score['paired_reference_verified']
    acc=np.array([c['model_accuracy'] for c in cells])
    dt=np.array([c['model']['DT'] for c in cells])
    response=np.array([c['model_response'] for c in cells])
    human=np.array([c['human_response'] for c in cells])
    return np.r_[acc,dt,np.mean(response[:,:4]-human[:,:4],axis=0),
                 score['metrics']['choice_jsd'],score['metrics']['tie_fraction'],score['metrics']['timeout_fraction']]

def response_jacobian(reference,plus,minus_cow,step):
    result=np.column_stack([(p-reference)/step for p in plus])
    result[:,1]=(plus[1]-minus_cow)/(2*step)
    return result

def optimize(base,jac,hacc,hdt,margins,guard_limits,offset,radius):
    assert base.shape==(47,) and jac.shape==(47,3) and hacc.shape==hdt.shape==(20,)
    assert np.isfinite(base).all() and np.isfinite(jac).all() and np.isfinite(margins).all()
    assert np.min(margins)>0 and 0<radius<=.25
    # Variables: three relative gains, t, 20 accuracy and 20 DT absolutes,
    # followed by three step absolutes for a lexicographic minimum-step tie.
    n=47;rows=[];limits=[]
    def add(u,b):
        assert len(u)==n;rows.append(u);limits.append(b)
    for j in range(3):
        for sign in (-1.,1.):
            z=np.zeros(n);z[j]=sign;z[44+j]=-1.;add(z,0.)
    for sign in (-1.,1.):
        z=np.zeros(n);z[:3]=sign;add(z,radius)
    for i in range(20):
        for sign in (-1.,1.):
            z=np.zeros(n);z[:3]=sign*jac[i];z[4+i]=-1.;add(z,-sign*(base[i]-hacc[i]))
            z=np.zeros(n);z[:3]=sign*jac[20+i];z[24+i]=-1.;add(z,-sign*(base[20+i]-hdt[i]))
        # Model mean accuracy and time predictions stay in their physical ranges.
        z=np.zeros(n);z[:3]=jac[i];add(z,1.-base[i]);add(-z,base[i])
        z=np.zeros(n);z[:3]=jac[20+i];add(z,offset+3.-base[20+i]);add(-z,base[20+i]-offset)
    z=np.zeros(n);z[4:24]=1/(20*margins[0]);z[3]=-1.;add(z,0.)
    z=np.zeros(n);z[24:44]=1/(20*margins[1]);z[3]=-1.;add(z,0.)
    for i in range(4):
        for sign in (-1.,1.):
            z=np.zeros(n);z[:3]=sign*jac[40+i];add(z,guard_limits[1]-sign*base[40+i])
    for index,upper in [(44,guard_limits[0]),(45,guard_limits[2]),(46,guard_limits[3])]:
        z=np.zeros(n);z[:3]=jac[index];add(z,upper-base[index]);add(-z,base[index])
    A,b=np.asarray(rows),np.asarray(limits)
    bounds=[(-radius,radius)]*3+[(0.,None)]*44
    objective=np.zeros(n);objective[3]=1.
    options=dict(time_limit=10.,presolve=True,threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    first=linprog(objective,A_ub=A,b_ub=b,bounds=bounds,method='highs',options=options)
    if not first.success:
        return dict(status='infeasible_or_failed_primary_local_proposal',solver_status=int(first.status),
                    message=first.message,LP_solves=1),dict(A=A,b=b,base=base,jacobian=jac)
    cap=np.zeros(n);cap[3]=1.
    objective[:]=0.;objective[44:]=1.
    second=linprog(objective,A_ub=np.vstack([A,cap]),b_ub=np.r_[b,first.fun+1e-10],
                   bounds=bounds,method='highs',options=options)
    assert second.success and np.isfinite(second.x).all(),second.message
    violation=float(np.max(A@second.x-b))
    assert violation<=1e-8 and second.x[3]<=first.fun+1e-8
    u=second.x[:3];prediction=base+jac@u
    J=max(float(np.mean(np.abs(prediction[:20]-hacc))/margins[0]),
          float(np.mean(np.abs(prediction[20:40]-hdt))/margins[1]))
    assert abs(J-first.fun)<=1e-8
    return dict(status='bounded_local_proposal_solved_not_native_measured',LP_solves=2,
                coordinates=u.tolist(),class_log_gains=np.r_[u,-u.sum()].tolist(),
                predicted_J=J,predicted_accuracy_MAE=float(np.mean(np.abs(prediction[:20]-hacc))),
                predicted_DT_MAE_s=float(np.mean(np.abs(prediction[20:40]-hdt))),
                predicted_bias=prediction[40:44].tolist(),predicted_choice_JSD=float(prediction[44]),
                predicted_tie_fraction=float(prediction[45]),predicted_timeout_fraction=float(prediction[46]),
                maximum_LP_constraint_violation=violation,primary_optimum=float(first.fun),
                secondary_step_L1=float(np.sum(np.abs(u)))),dict(A=A,b=b,base=base,jacobian=jac,
                    solution=second.x,primary_solution=first.x,human_accuracy=hacc,human_DT=hdt)

def main(registration):
    reg=read(registration);assert pin(__file__)['sha256']==reg['source']['sha256']
    for r in reg['pins']:assert pin(r['path'])['sha256']==r['sha256']
    out=Path(reg['output']);assert not out.exists()
    cpu,wall=time.process_time(),time.monotonic()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        history=checked(reg['history']);review=checked(reg['history_review'])
        assert history['task']=='4class' and len(history['records'])==5 and review['status']=='passed'
        records={tuple(r['class_gain_spec']['coordinates']):r for r in history['records']}
        expected={(0.,0.,0.),(.05,0.,0.),(0.,.05,0.),(0.,0.,.05),(0.,-.05,0.)}
        assert set(records)==expected
        scores={x:checked(r['score']) for x,r in records.items()}
        ref=scores[(0.,0.,0.)];archived=checked(reg['nominal_archive']);nominal=archived['score']
        assert nominal['target_sha256']==ref['target_sha256']==history['target_sha256']
        assert nominal['DT_offset_s']==ref['DT_offset_s']==.40484409904298024
        for score in scores.values():
            assert score['target_sha256']==ref['target_sha256'] and score['DT_offset_s']==ref['DT_offset_s']
            assert [(c['noise_level'],c['label'],c['human_accuracy'],c['human']) for c in score['conditions']]==[(c['noise_level'],c['label'],c['human_accuracy'],c['human']) for c in ref['conditions']]
        assert [(c['noise_level'],c['label'],c['human_accuracy'],c['human']) for c in nominal['conditions']]==[(c['noise_level'],c['label'],c['human_accuracy'],c['human']) for c in ref['conditions']]
        base=observable(ref);nom=observable(nominal)
        plus=[observable(scores[x]) for x in [(.05,0.,0.),(0.,.05,0.),(0.,0.,.05)]]
        minus=observable(scores[(0.,-.05,0.)])
        jac=response_jacobian(base,plus,minus,.05)
        hacc=np.array([c['human_accuracy'] for c in ref['conditions']]);hdt=np.array([c['human']['DT'] for c in ref['conditions']])
        limits=[ref['metrics']['choice_jsd'],ref['metrics']['max_response_bias'],ref['metrics']['tie_fraction'],ref['metrics']['timeout_fraction']]
        result,arrays=optimize(nom,jac,hacc,hdt,np.array(reg['human_human_margins']),limits,ref['DT_offset_s'],reg['log_gain_radius'])
        gain=1-result['predicted_J']/ref['objective']['J'] if 'predicted_J' in result else None
        screen=result['status']=='bounded_local_proposal_solved_not_native_measured' and gain>=reg['minimum_predicted_relative_J_gain']
        duplicate=[]
        if 'class_log_gains' in result:
            for receipt in reg['existing_banks']:
                bank=checked(receipt)
                for record in bank.get('records',[]):
                    if (record.get('task')=='4class' and record.get('filtered_target_sha256')==history['target_sha256']
                        and record.get('intrinsic_parameters')==archived['actual_parameters']
                        and np.max(np.abs(np.array(record['class_gain_spec']['class_log_gains'])-result['class_log_gains']))<=1e-14):
                        duplicate.append(dict(bank=receipt,id=record['id']))
            if np.max(np.abs(result['class_log_gains']))<=1e-14:
                duplicate.append(dict(bank=reg['nominal_archive'],id='already_measured_nominal_zero_gain'))
        screen=bool(screen and not duplicate)
        # This is only a prospective candidate. No linear prediction is added to
        # the actual native history, five-guard bank or acceptance computation.
        out.mkdir();np.savez_compressed(out/'private_local_sensitivity_and_LP.npz',**arrays)
        report=dict(schema='W0_one_bounded_actual_feedback_proposal_v1',status='proposal_requires_independent_review_and_full_native' if screen else 'closed_local_proposal_not_promoted',
            registration=pin(registration),created_at=datetime.now(timezone.utc).isoformat(),
            method=reg['method'],actual_history=reg['history'],nominal_archive=reg['nominal_archive'],
            source_points=5,full_images_per_point=720,full_cohort_human_rows=14324,
            result=result,predicted_relative_J_gain=gain,proposal_screen_passed=bool(screen),
            duplicate_measured_points=duplicate,existing_bank_files_checked=len(reg['existing_banks']),
            current_reference_J=ref['objective']['J'],archived_nominal_actual_J=nominal['objective']['J'],
            proposed_intrinsic_parameters=archived['actual_parameters'] if screen else None,
            private_sensitivity_arrays=pin(out/'private_local_sensitivity_and_LP.npz'),
            Cow_axis_nonlinearity=float(np.linalg.norm(plus[1]+minus-2*base)),
            sensitivity_transport_from_different_NMDA_parameters_is_unverified=True,
            no_new_fits=True,no_new_head_or_observer_fit=True,no_API=True,no_new_native_run=True,
            accepted=False,actual_native_objective=False,actual_history_modified=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),screen=bool(screen),result=result,CPU_seconds=report['process_CPU_seconds'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    main(p.parse_args().registration)
