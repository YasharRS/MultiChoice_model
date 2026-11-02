"""Cold-worker integration on invented observations only, never the cohort."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
from behavioral.research.pooled_observation import make_target
from behavioral.research.background_drive_fit import target_summary


def test_cold_worker_locks_all_ten_contexts_without_fitting_or_held_data(tmp_path):
    root=Path(__file__).resolve().parents[1]
    human=[];rows=[]
    for label in range(3):
        for source in range(8):
            for noise in (.68,.74,.8,.86,.92):
                sid=f'{label}/s{source}';index=len(rows)
                for subject in range(3):
                    human.append(dict(subject_id=str(subject),source_id=sid,noise_level=noise,true_label_vision=label,
                        choice_vision=label,decision_time_s=.6,reaction_time_s=1.4,confidence_0_100=70.))
                rows.append(dict(index=index,source_id=sid,label=label,noise_level=noise,choice=label,tie=False,timeout=False,L_s=.4,gap_hz=20.))
    summary=target_summary(make_target(human,3,norms=dict(choice_jsd=.02,DT=.1,RT=.2,C=10.)))
    sources=sorted({r['source_id'] for r in rows})
    calib=dict(status='converged',theta=[0.,.4,-.2,.3,0.,.8,.5],confidence={'kind':'parametric'})
    hist=dict(calib,confidence={'kind':'histogram','x':[0,100],'y':[20,90]})
    context=dict(sources=sources,target=summary,inner_blocks=[dict(sources=sources,target=summary) for _ in range(5)],
        reference_calibrations={'parametric':calib,'histogram':hist},reference_case={'synthetic_only':True},train_signature='synthetic_only')
    data=dict(task='3class',held_outcomes_included=False,contexts=[dict(context,grouping=g,fold=f) for g in ('source','subject') for f in range(5)])
    def file(name,value):
        p=tmp_path/name;p.write_text(json.dumps(value));return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    targets=file('targets.json',data);native=file('native.json',{n:dict(rows=rows,readout_eligible=True) for n in ('unchanged','bg0975','bg1025')})
    registration=file('registration.json',{'synthetic_only':True})
    plan=file('plan.json',dict(output=str(tmp_path),worker_seconds=8.,source_sha256={
        'tools/fit_background_drive.py':hashlib.sha256((root/'tools/fit_background_drive.py').read_bytes()).hexdigest()},
        target_cache={'3class':targets},native_cache={'3class':native},registration=registration))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    process=subprocess.run([sys.executable,'-X','utf8',str(root/'tools/fit_background_drive.py'),'--worker',plan['path'],'--task','3class'],
        cwd=root,capture_output=True,text=True,env=env,timeout=8.)
    assert process.returncode==0,process.stdout+process.stderr
    result=json.loads((tmp_path/'3class/result.json').read_text())
    assert result['status']=='ownTRAIN_native_parameter_selection_locked' and len(result['contexts'])==10
    assert result['new_observer_fits']==0 and not result['held_outcomes_evaluated']
    assert {c['selection']['selected'] for c in result['contexts']}=={'unchanged'}
