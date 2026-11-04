"""Retain full-neuron technical fixtures while testing six-variable interactions."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.protected_kinetic_api import read,bind,sha,BASE
from tools.kaggle_parallel_vision import write_json
from behavioral.research.joint_intrinsic_domain import joint_corner_points,ORDER,BOUNDS
import tools.prepare_protected_kinetic_fixtures as retained
import tools.review_protected_kinetic_fixtures as reviewer

REG=ROOT/'research/JOINT_INTRINSIC_CPU_DESIGN_20261105_v32.json'


def register(registration=REG):
    from datetime import datetime,timezone
    registration=Path(registration).resolve()
    if registration.exists():raise FileExistsError('Preserve prospective joint-parameter registration')
    value=dict(schema='prospective_six_intrinsic_joint_CPU_physics_v32',
        status='registered_before_new_sixdimensional_fits',recorded_at=datetime.now(timezone.utc).isoformat(),
        user_scope=bind(ROOT/'research/HUMAN_FIT_GOAL_20261104_v32.json'),
        full_stimuli=bind(BASE/'classical_Wang_full_stimuli_01/preparation.json'),
        protected_best=bind(ROOT/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json'),
        parameter_order=list(ORDER),bounds=BOUNDS.tolist(),reference_unit=[.5]*6,points=joint_corner_points(),
        fixture_scope='Full2000neurons/replica,two isolated replicas. Low/high jointcorners inbothslotorders,originaldefault anddense/parity/isolation. Allsixindividualimplementations already validated; jointcorner checks cover interactions,not every futureparametercombination.',
        numerical_method='Physical gate only. Downstream GP proposals use actualownTRAIN native J or explicit infeasibility; Powell is optional under Goal32, not a mandatory separate comparison. No proxy/fantasy score enters results.',
        initial_native_scope='Full540/720noisystimuli perpoint,originalrepeat0/seed2026110201/rotatedslots. Source0 humanTRAINmask onlyfor optimization; all20subjects andallnoiseversions retained. R1screening isnot finalR10.',
        stopping='Per-round finite operational function/iteration watchdog; all costs retained. Invalidattempts/constraints are explicit. No bestpromotion withoutoriginalseparateendpoints/heldvalidation.',
        source_sha256={p:sha(ROOT/p) for p in ('tools/prepare_joint_intrinsic_fixtures.py',
            'tools/prepare_protected_kinetic_fixtures.py','tools/review_protected_kinetic_fixtures.py',
            'behavioral/research/joint_intrinsic_domain.py')},
        raw_human_upload=False,new_native_jobs=0,new_human_fits=0,human_fit_accepted=False,goal_complete=False)
    write_json(registration,value);return value


def run(output,registration=REG):
    # This frozen legacy generator already verifies dense/default/isolation with
    # actual runtime vectors. The prospective registry replaces its old points.
    registration=Path(registration).resolve();reg=read(registration)
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Joint fixture source changed')
    retained.REG=registration
    return retained.run(output)


def review(fixtures,output,registration=REG):
    # Additional original-key to vector-name translation is made explicit here;
    # the retained independent reviewer expects direct names for its four old
    # one-factor points, so a separate generic review is used below.
    import numpy as np,time
    from decision.config import WangConfig
    from decision.validation import compare_snapshots,_trial_snapshot
    from decision.synaptic_precision_validation import source_hashes
    fixtures,output=Path(fixtures).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent joint review')
    registration=Path(registration).resolve()
    cpu,tick=time.process_time(),time.monotonic();saved=read(fixtures/'report.json');reg=read(registration)
    if saved['registration']!=bind(registration) or saved['source_hashes']!=source_hashes():raise ValueError('Original physical code or prospective parameters differ')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered fixture/reviewer source changed')
    from decision.synaptic_precision import SynapticCircuit
    expected={p['id']+'_'+order for p in reg['points'] for order in ('ab','ba')}
    if len(saved['cases'])!=8 or {c['id'] for c in saved['cases']}!=expected:raise ValueError('Bothjointcorners/tasks/slotorders required')
    tasks={};checks=[]
    for task,spec in saved['tasks'].items():
        cfg=WangConfig(**spec['config']);default=reviewer.arrays(spec['default'])
        if (cfg.n_e,cfg.n_i,cfg.batch_size,cfg.dt_ms)!=(1600,400,2,.1) or not compare_snapshots(reviewer.arrays(spec['original']),default)['passed']:raise ValueError('Original full reference parity differs')
        tasks[task]=(cfg,default)
    for c in saved['cases']:
        cfg,default=tasks[c['task']];actual=reviewer.arrays(c['snapshot']);slot=1 if c['id'].endswith('_ab') else 0
        point=next(p for p in reg['points'] if c['id']==p['id']+('_ab' if slot==1 else '_ba'))
        changed=SynapticCircuit(**point['changed']).to_dict();default_parameters=SynapticCircuit().to_dict()
        expected_parameters=[default_parameters,changed] if slot==1 else [changed,default_parameters]
        if c['task']!=point['task'] or c['point']!=point or c['parameters']!=expected_parameters:
            raise ValueError('Registered joint corner or physical slot order changed')
        for i in (0,1):
            if not compare_snapshots(reviewer.arrays(c['isolated'][str(i)]),_trial_snapshot(actual,i,cfg))['passed']:raise ValueError('Joint parameter replica isolation failed')
        if c['dense'] and not compare_snapshots(reviewer.arrays(c['dense']),_trial_snapshot(actual,slot,cfg))['passed']:raise ValueError('Jointdense/parity failed')
        if slot==1 and c['dense'] is None:raise ValueError('Independent dense joint corner replay missing')
        if np.allclose(_trial_snapshot(actual,slot,cfg)[c['sensitivity_field']],_trial_snapshot(default,slot,cfg)[c['sensitivity_field']],rtol=1e-9,atol=1e-12):
            raise ValueError('Joint parameters failed to enter the physical state')
        vectors=reviewer.arrays(c['parameter_vectors']);params=c['parameters']
        direct={'tau_nmda_ms':cfg.n_e,'excitatory_tau_ms':cfg.n_e,'inhibitory_tau_ms':cfg.n_i}
        for key,n in direct.items():np.testing.assert_array_equal(vectors[key],np.repeat([p[key] for p in params],n))
        for suffix,n in [('e',cfg.n_e),('i',cfg.n_i)]:
            np.testing.assert_array_equal(vectors['nmda_'+suffix],np.repeat([p['nmda_conductance_scale'] for p in params],n))
            np.testing.assert_array_equal(vectors['gaba_decay_ms_'+suffix],np.repeat([p['gaba_decay_ms'] for p in params],n))
        expected_e=np.concatenate([np.where(np.arange(cfg.n_e)<cfg.n_choices*cfg.pool_size,2392.,2400.)*p['background_scale'] for p in params])
        np.testing.assert_array_equal(vectors['background_e_hz'],expected_e)
        np.testing.assert_array_equal(vectors['background_i_hz'],np.repeat([2400*p['background_scale'] for p in params],cfg.n_i))
        checks.append(dict(case=c['id'],joint_runtime_vectors=True,replica_isolation=True,dense_parity=c['dense'] is not None))
    result=dict(schema='independent_six_intrinsic_corner_CPU_review_v30',status='verified_CPU_only_CUDA_pending',
        fixture=bind(fixtures/'report.json'),registration=bind(registration),checked=checks,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_native_paths=0,new_human_fits=0,goal_complete=False)
    write_json(output,result);return result


def portable_fixtures(destination,fixtures,review_path,registration=REG):
    """Relocate the verified byte-exact evidence for the retained CUDA gate."""
    import shutil
    destination,fixtures,review_path=map(lambda p:Path(p).resolve(),(destination,fixtures,review_path))
    cpu_path=fixtures/'report.json';saved=read(cpu_path);checked=read(review_path)
    if (checked['status']!='verified_CPU_only_CUDA_pending' or checked['fixture']!=bind(cpu_path)
            or saved['registration']!=bind(registration) or checked['registration']!=bind(registration)):
        raise ValueError('Independently reviewed fresh joint CPU fixture bank required')
    if destination.exists():raise FileExistsError('Preserve every portable fixture capsule')
    destination.mkdir(parents=True)
    def copy(spec):
        source=Path(spec['path']).resolve()
        if bind(source)!=spec or not source.is_relative_to(fixtures):raise ValueError('Only original bound fixture bytes may relocate')
        relative=source.relative_to(fixtures);target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        return dict(relative_path=relative.as_posix(),sha256=spec['sha256'])
    from decision.synaptic_precision import SynapticCircuit
    original=copy(bind(cpu_path));index=dict(schema='relocated_six_intrinsic_CPU_fixture_index_v32',
        original_report=original,source_hashes=saved['source_hashes'],tasks={})
    for task,spec in saved['tasks'].items():
        cases={'default':dict(parameters=[SynapticCircuit().to_dict()]*2,snapshot=copy(spec['default']))}
        for case in saved['cases']:
            if case['task']==task:cases[case['id']]=dict(parameters=case['parameters'],snapshot=copy(case['snapshot']))
        index['tasks'][task[0]]=dict(config=spec['config'],fixture=copy(spec['fixture']),cases=cases)
        copy(spec['original'])
    write_json(destination/'index.json',index)
    return cpu_path,review_path,destination/'index.json'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','run','review']);p.add_argument('--output',type=Path);p.add_argument('--fixtures',type=Path)
    p.add_argument('--registration',type=Path,default=REG);a=p.parse_args()
    r=register(a.registration) if a.action=='register' else run(a.output,a.registration) if a.action=='run' else review(a.fixtures,a.output,a.registration)
    print(json.dumps(dict(status=r['status'])))
