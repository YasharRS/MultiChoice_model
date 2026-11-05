"""Independently reuse the measured a1.5 nominal controls, never add repeats."""
from pathlib import Path
import argparse,hashlib,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research.goal32_native_objective import read,bind,bound,sha
from behavioral.research.incumbent_precision_contract import SOURCE_CONTRACT
from behavioral.research.incumbent_precision_plan import load_capsule,reconstruct_plan
from behavioral.research.incumbent_precision_input import batch_input
from behavioral.research.incumbent_precision_gpu import validate_counts
from behavioral.research.case_locked_readout import apply_policy
from behavioral.research.control_eligibility import preferred_response
from decision.config import WangConfig
from decision.readout import causal_rates
from tools.windows_artifact_inventory import WindowsArtifactInventory
from tools.collect_connected_wang_results import verify_rasters
from tools.review_synaptic_precision_readback import verify_receipt
from tools.kaggle_parallel_vision import write_json
SCHEMA='goal34_registered_K4_t5_paired_precision_R3_confirmation'


def require(value,message):
    if not value:raise ValueError(message)


def verify_prior_nominal(reg,expected_setting=None,policy=None):
    cpu,tick=time.process_time(),time.monotonic()
    require(reg['schema']==SCHEMA and reg['task']=='4class' and reg['context']=='source_0'
        and reg['repeats']==[1,2] and reg['amplitudes']==[1.,1.5]
        and reg['observer_fitting'] is False and reg['held_human_outcomes_used'] is False,
        'Prospectively registered choice-only locked a1/a1.5 confirmation required')
    score=bound(reg['variance_parent_measurement']);bank=bound(reg['variance_native_bank']);review=bound(reg['independent_variance_review'])
    require(score['schema']=='goal34_incumbent_precision_actual_native_ownTRAIN_objective_v1'
        and review['schema']=='independent_incumbent_precision_actual_TRAIN_review_v34'
        and score['status']=='valid' and score['task']=='4class' and score['context']=='source_0'
        and score['parameters']=={'sensory_event_scale':1.5} and score['native_bank']==reg['variance_native_bank']
        and score['held_human_outcomes_read'] is False and review['status']=='verified'
        and review['native_bank']==reg['variance_native_bank'],'Independently qualified actual a1.5 parent required')
    reviewed=[r for r in review['records'] if r['result']==reg['variance_parent_measurement']]
    require(len(reviewed)==1 and reviewed[0]['status']=='valid' and reviewed[0]['choice_feasible'] is True,
        'The exact a1.5 point must have an independent valid choice review')
    require(bank['schema']=='verified_incumbent_precision_full_noisy_R1_v34' and bank['status']=='verified'
        and bank['collector_source_sha256']=={n:sha(ROOT/n) for n in SOURCE_CONTRACT},
        'Verified retained physical source contract differs')
    entries=[e for e in bank['candidates'] if e['task']=='4class' and e['parameter_key']==score['parameter_key']]
    require(len(entries)==1,'Unique measured a1.5 native point required');entry=entries[0]
    require(entry['parameters']=={'sensory_event_scale':1.5} and entry['readout_eligible'] is True
        and entry['native_paths']==720 and entry['native_repeats_per_image']==1,'Full eligible old a1.5 bank required')
    manifest=bound(bank['jobs_manifest']);terminal=bound(bank['terminal_state']);design=bound(bank['design'])
    job=next(j for j in manifest['jobs'] if j['job']==entry['job']);saved=terminal['jobs'][job['job']]
    proof=next(p for p in bank['jobs'] if p['job']==job['job'])
    require(saved['status']=='COMPLETE' and saved['version_number']==1 and saved['ref']==job['kernel_slug']
        and proof['status']=='verified' and proof['parallel']['status']=='verified'
        and job['incumbent_precision_design']==design['jobs'][job['job']],
        'Exact complete independently preserved variance job required')
    if expected_setting is not None:require(entry['candidate']==expected_setting,'Reused control physical/head setting differs from new condition')
    if policy is not None:require(job['decision_readout']==policy,'Reused nominal readout differs from new locked readout')
    require(sha(job['bundle_path'])==job['bundle_sha256'],'Preserved source capsule differs')
    with zipfile.ZipFile(job['bundle_path']) as z:
        sm=json.loads(z.read('source_manifest.json'))
        for n in SOURCE_CONTRACT:
            require(sm['files'][n]==sha(ROOT/n),'Prior actual numerical/interpretation source drift')
            with z.open(n) as stream:require(hashlib.file_digest(stream,'sha256').hexdigest()==sm['files'][n],
                'Actual submitted prior source differs')
    inv=WindowsArtifactInventory(proof['inventory']['path'],job,saved,Path(bank['terminal_state']['path']).parent)
    require(bind(inv.path)==proof['inventory'] and inv.value['backup_complete'] and not inv.unavailable,
        'Every prior published output must remain preserved')
    capsule=load_capsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],
        '4class',job['expected_checkpoint_sha256']['4class']);plan=reconstruct_plan(job,capsule)
    require(plan['candidates']==[entry['candidate']],'Prior nominal setting is a different condition')
    cfg=WangConfig(4,batch_size=20,seed=job['native_seed'],stim_on_ms=50,stim_off_ms=1050)
    records={};controls={}
    for b in plan['batches']:
        if b['phase'] not in ('background_control','rotating_control') or b['setting']!=entry['candidate']:continue
        prefix=f"human_outputs/batches/batch_{b['index']:04d}/";meta=inv.json(prefix+'batch.json')
        require(all(meta[n]==b[n] for n in ('index','phase','items','setting')),'Actual prior nominal stimulus/slot plan differs')
        e,g,slots,physical,schedule,audit=batch_input(capsule,b,cfg)
        require(meta['circuit_parameters']==physical.to_dict() and physical.to_dict()==entry['candidate']['circuit']
            and meta['valid_slots']==slots and len(slots)==20 and inv.json(prefix+'human_bridge.json')==audit
            and meta['decision_readout_policy']==job['decision_readout'],'Prior actual sensory conversion/readout differs')
        receipt=meta['runtime_argument_receipt'];receipt_path='human_outputs/'+receipt['relative_path']
        require(sha(inv.get(receipt_path))==receipt['sha256'],'Compiled argument receipt differs')
        verify_receipt(inv,receipt_path,[physical.to_dict()]*20,schedule)
        for name,spec in meta['artifacts'].items():inv.bound(prefix+name,spec)
        path=inv.get(prefix+'activity.npz')
        with np.load(path,allow_pickle=False) as z:raw={n:z[n] for n in z.files}
        validate_counts(raw,4);verify_rasters(raw,raw['pool_counts'],4)
        require(np.array_equal(raw['input_evidence'],e) and float(raw['gain_hz'])==g,'Actual prior nominal input differs')
        rates=causal_rates(raw['pool_counts'],dt_ms=.1,pool_size=240,window_ms=50.)
        decoded=apply_policy(rates,raw['time_ms'],job['decision_readout'],window_ms=1000.)
        with np.load(inv.get(prefix+'selected_readout.npz'),allow_pickle=False) as z:
            require(set(z.files)==set(decoded) and all(np.allclose(z[n],v,rtol=1e-10,atol=1e-8,equal_nan=True)
                for n,v in decoded.items()),'Prior native locked readout replay differs')
        if b['phase']=='background_control':controls['background_crossings']=int(np.count_nonzero(~decoded['timeout']))
        else:controls['preferred']=preferred_response(b['items'],decoded['choice'],4)
        records[b['phase']]=dict(batch=b['index'],paths=20,metadata=bind(inv.get(prefix+'batch.json')),
            activity=bind(path),selected_readout=bind(inv.get(prefix+'selected_readout.npz')),
            argument_receipt=bind(inv.get(receipt_path)))
    require(set(records)=={'background_control','rotating_control'} and controls['background_crossings']==entry['background_crossings']
        and controls['preferred']==entry['preferred_control'] and controls['background_crossings']<=1
        and controls['preferred']['eligible'] is True,'Matching a1.5 nominal controls do not qualify')
    return dict(schema='independent_reused_a1p5_nominal_control_proof_v34',status='verified',
        variance_parent_measurement=reg['variance_parent_measurement'],source_bank=reg['variance_native_bank'],
        independent_variance_review=reg['independent_variance_review'],source_job=job['job'],source_ref=job['kernel_slug'],
        source_version=1,inventory=proof['inventory'],candidate=entry['candidate'],decision_readout=job['decision_readout'],
        background_crossings=controls['background_crossings'],preferred_control=controls['preferred'],controls=records,
        reused_control_paths=40,new_native_paths=0,new_independent_controls=0,new_fits=0,
        controls_are_reused_prior_measurements=True,raw_human_rows_read=False,held_human_outcomes_read=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('registration','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),'Preserve each nominal reuse review')
    r=verify_prior_nominal(read(a.registration));write_json(a.output,r)
    print(json.dumps({n:r[n] for n in ('status','reused_control_paths','new_independent_controls','actual_process_seconds')}))
