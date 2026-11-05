"""Full720 cached-R10/R1 native-reference correspondence, before confirmation.

Float tolerance is fixed prospectively at absolute1e-8 (rtol0) for native
latency in seconds and gap in Hz. Raw input evidence/gain/clock and discrete
outcomes require exact equality. No human observations or fitting are used.
"""
from pathlib import Path
import argparse,hashlib,json,math,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research.goal32_native_objective import read,bind,bound,sha
from behavioral.research.joint_intrinsic_domain import key
from behavioral.research.case_locked_readout import require_row_policy
from decision.synaptic_precision import SynapticCircuit
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.kaggle_parallel_vision import write_json
FLOAT_ABS_TOL=1e-8


def require(value,message):
    if not value:raise ValueError(message)


def semantic_setting(setting):
    require(set(setting)=={'id','gain','contrast','window_ms','evidence_case','mapping_sha256','circuit'},
        'Foreign input/physical setting fields')
    result={n:v for n,v in setting.items() if n!='id'}
    result['circuit']=SynapticCircuit.from_dict(setting['circuit']).to_dict()
    return result


def selected_outcomes(left,right):
    require(all(left[n]==right[n] for n in ('choice','tie','timeout')),'Native discrete outcome differs')
    maxima={}
    for n in ('L_s','gap_hz'):
        a,b=left[n],right[n]
        if a is None or b is None:
            require(a is None and b is None,'Missing native endpoint differs');maxima[n]=0.
        else:
            require(math.isfinite(a) and math.isfinite(b) and a>=0 and b>=0,'Invalid native scalar')
            delta=abs(a-b);require(delta<=FLOAT_ABS_TOL,'Native '+n+' differs beyond fixed1e-8 tolerance')
            maxima[n]=delta
    return maxima


def endpoints(entry):
    require(sha(entry['endpoint_path'])==entry['endpoint_sha256'],'Native endpoint bytes changed')
    return [json.loads(line) for line in Path(entry['endpoint_path']).read_text(encoding='utf-8').splitlines()]


class Inputs:
    def __init__(self,jobs,run,inventories,capsule):
        self.jobs={j['kernel_slug']:j for j in jobs};self.run=Path(run);self.specs=inventories;self.cap=capsule
        self.inventories={};self.cache={};self.bindings={}

    def __call__(self,row):
        p=row['physical_native_path'];job=self.jobs[p['ref']];name=job['job']
        if name not in self.inventories:
            spec=self.specs[name];inv=bound(spec)
            require(inv['backup_complete'] is True and inv['ref']==p['ref'] and inv['version_number']==p['version']==1
                and inv['job']==name and inv['account']==job['account']
                and all(f['backup_status'] in ('downloaded','verified') for f in inv['files']),
                'Complete exact-v1 preserved native inventory required')
            self.inventories[name]={f['name']:f for f in inv['files']}
        cachekey=name,p['batch']
        if cachekey not in self.cache:
            values={};prefix=f"human_outputs/batches/batch_{p['batch']:04d}/"
            for filename in ('activity.npz','selected_readout.npz'):
                f=self.inventories[name][prefix+filename];require(sha(f['local_path'])==f['sha256'],'Preserved actual native artifact changed')
                self.bindings[p['ref']+':'+str(p['batch'])+':'+filename]=bind(f['local_path'])
                with np.load(f['local_path'],allow_pickle=False) as z:
                    if filename=='activity.npz':
                        values.update(evidence=z['input_evidence'].copy(),gain=float(z['gain_hz']),clock=z['time_ms'].copy())
                    else:values['selected']={n:z[n].copy() for n in z.files}
            require(values['evidence'].shape==(20,30,4) and values['clock'].shape==(30000,)
                and np.isfinite(values['clock']).all()
                and values['gain']==self.cap.gain_hz('causal-kernel',8.),'Actual physical input gain/clock differs')
            self.cache[cachekey]=values
        v=self.cache[cachekey];s=p['slot'];require(s==row['slot']==row['expected_slot'] and p['batch']==row['batch'],
            'Actual native slot/batch differs')
        for n in ('choice','tie','timeout'):require(v['selected'][n][s].item()==row[n],'Selected archive versus endpoint outcome differs')
        if row['choice']>=0:
            require(abs(float(v['selected']['neural_latency_ms'][s])/1000-row['L_s'])<=FLOAT_ABS_TOL
                and abs(float(v['selected']['confidence_rate_gap_hz'][s])-row['gap_hz'])<=FLOAT_ABS_TOL,
                'Selected archive versus endpoint latency/gap differs')
        e=v['evidence'][s];expected=self.cap.arrays['causal-kernel']['test_noisy'][row['index']]
        require(np.array_equal(e,expected),'Actual native evidence differs from frozen full noisy source')
        return e,v['gain'],v['clock']


def verify_reference(r10_binding,shared_binding):
    cpu,tick=time.process_time(),time.monotonic();shared=bound(shared_binding);r10=bound(r10_binding)
    require(shared['schema']=='goal33_class_shared_native_objective_registration_v33', 'Original shared objective required')
    current=bound(shared['reference_bank']);center=key('4class','source_0',[.5]*6)
    matches=[e for e in current['candidates'] if e['task']=='4class' and e['parameter_key']==center]
    require(current['schema']=='verified_six_intrinsic_full_noisy_R1_v30' and current['status']=='verified'
        and len(matches)==1,'Actual original six-intrinsic R1 center required, not an R10 alias')
    cur=matches[0];manifest=bound(current['jobs_manifest']);terminal=bound(current['terminal_state'])
    job=next(j for j in manifest['jobs'] if j['job']==cur['job']);proof=next(p for p in current['jobs'] if p['job']==job['job'])
    saved=terminal['jobs'][job['job']]
    require(proof['status']=='verified' and proof['parallel']['status']=='verified' and saved['status']=='COMPLETE'
        and saved['ref']==job['kernel_slug'] and saved['version_number']==1,'Independently verified complete R1 required')
    registration=read(ROOT/'research/CURRENT_REFERENCE_R10_REGISTRATION_20261101.json')
    oldmanifest=bound(registration['jobs']);oldrun=Path(registration['jobs']['path']).parent
    # The native run lives beside its frozen verified bank, not inside dist.
    oldrun=Path(r10_binding['path']).parent.parent
    require(r10['schema']=='current_trained_full_noisy_R10_bank_v1' and r10['status']=='verified'
        and r10['jobs_manifest_sha256']==registration['jobs']['sha256']
        and r10['collector_sha256']==sha(ROOT/'tools/collect_current_noisy_r10.py')
        and r10['parallel_verifier_sha256']==sha(ROOT/'behavioral/research/current_repeat_validation.py'),
        'Independently collected original current R10 required')
    old=next(e for e in r10['jobs'] if e['task']=='4class');oldjobs=[j for j in oldmanifest['jobs'] if j['tasks']==['4class']]
    coverage=old['full_repeated_coverage'];policy=shared['readout_policies']['4class']
    require(old['status']=='verified' and coverage['status']=='verified' and coverage['noisy_images']==720
        and coverage['native_repeats_per_image']==10 and coverage['final_R10_confirmation'] is True
        and old['decision_readout']==job['decision_readout']==policy,'Reference R10 coverage/readout changed')
    require(semantic_setting(old['locked_candidate'])==semantic_setting(cur['candidate']),
        'Original R10 and current R1 input/head/circuit identities differ')
    capspec=job['evidence_capsule'];caproot=Path(job['evidence_origin_manifest']).parent
    cap=FrozenCaseEvidenceCapsule(caproot,capspec['manifest_sha256'],'4class',job['expected_checkpoint_sha256']['4class'])
    require(old['snn_case_identity']==job['snn_case_identity']==cap.manifest['identity'], 'SNN/activation identity differs')
    prefix=capspec['relative_directory'].rstrip('/')+'/'
    def capsule_members(j):
        require(j['evidence_capsule']==capspec and j['snn_case_identity']==cap.manifest['identity'],
            'Native source capsule/SNN identity differs')
        require(sha(j['bundle_path'])==j['bundle_sha256'],'Canonical native source bytes changed')
        with zipfile.ZipFile(j['bundle_path']) as z:
            sm=json.loads(z.read('source_manifest.json'));files={n:h for n,h in sm['files'].items() if n.startswith(prefix)}
            require(files and files[prefix+'manifest.json']==capspec['manifest_sha256'],'Actual submitted sensory source missing')
            for n,h in files.items():
                with z.open(n) as stream:require(hashlib.file_digest(stream,'sha256').hexdigest()==h,'Submitted sensory member changed')
        return files
    expected=capsule_members(job)
    for j in oldjobs:require(capsule_members(j)==expected,'Full frozen input payload differs across original R10/R1 sources')
    allold=endpoints(old);now=endpoints(cur)
    require(len(allold)==7200 and {(r['index'],r['repeat']) for r in allold}=={(i,r) for i in range(720) for r in range(10)},
        'Complete original referenceR10 paths required')
    old0={r['index']:r for r in allold if r['repeat']==0};current0={r['index']:r for r in now}
    require(len(now)==len(old0)==len(current0)==720 and set(old0)==set(current0)==set(range(720)),
        'All720 distinct matching R0 paths required')
    oldinventories={}
    for j in oldjobs:
        shard=next(s for s in r10['shards'] if s['ref']==j['kernel_slug'])
        path=oldrun/'artifact_inventory'/(j['job']+'.json')
        require(shard['status']=='verified' and sha(path)==shard['inventory_sha256'],'Original verified R10 inventory changed')
        oldinventories[j['job']]=bind(path)
    left=Inputs(oldjobs,oldrun,oldinventories,cap)
    right=Inputs([job],Path(current['terminal_state']['path']).parent,{job['job']:proof['inventory']},cap)
    maxima=dict(L_s=0.,gap_hz=0.);inputchecks=0
    for i in range(720):
        a,b=old0[i],current0[i]
        require(semantic_setting(a['setting'])==semantic_setting(b['setting'])==semantic_setting(cur['candidate'])
            and all(a[n]==b[n] for n in ('source_id','label','noise_level','index','repeat','slot','expected_slot','native_seed'))
            and a['repeat']==0 and a['native_seed']==2026110201,'Reference model/image/random stream differs')
        require_row_policy(a,policy);require_row_policy(b,policy)
        delta=selected_outcomes(a,b)
        for n,v in delta.items():maxima[n]=max(maxima[n],v)
        e,g,t=left(a);e2,g2,t2=right(b)
        require(np.array_equal(e,e2) and g==g2 and np.array_equal(t,t2),'Actual archived R10/R1 input evidence/gain/clock differs')
        inputchecks+=1
    return dict(schema='independent_K4_full720_R10_R1_reference_equivalence_v34',status='verified',
        reference_R10_bank=r10_binding,original_R1_reference_bank=shared['reference_bank'],shared_objective=shared_binding,
        full_R10_rows=7200,compared_R0_paths=720,selected_discrete_outcomes_exact=True,
        fixed_neural_float_absolute_tolerance=FLOAT_ABS_TOL,relative_tolerance=0.,maximum_native_scalar_difference=maxima,
        actual_archived_input_paths_exact=inputchecks,input_evidence_gain_clock_exact=True,
        frozen_input_manifest=capspec,frozen_input_payload_members=len(expected),SNN_identity=cap.manifest['identity'],
        normalized_circuit_input_setting=semantic_setting(cur['candidate']),readout_policy=policy,
        archived_native_artifacts={**left.bindings,**right.bindings},new_fits=0,new_native_paths=0,
        raw_human_rows_read=False,held_human_outcomes_read=False,actual_process_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-tick,goal_complete=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('reference-R10-bank','shared-objective','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),'Preserve each independent correspondence review')
    try:
        result=verify_reference(bind(a.reference_R10_bank),bind(a.shared_objective))
    except Exception as exc:
        result=dict(status='failed_preserved',error=type(exc).__name__+': '+str(exc),source=bind(__file__),
            fixed_neural_float_absolute_tolerance=FLOAT_ABS_TOL,new_fits=0,new_native_paths=0,raw_human_rows_read=False)
        write_json(a.output,result);raise
    write_json(a.output,result);print(json.dumps({n:result[n] for n in ('status','compared_R0_paths','maximum_native_scalar_difference','actual_process_seconds')}))
