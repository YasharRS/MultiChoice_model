"""Use a responsive measured Wang circuit with the unchanged reference input.

This local preparation isolates circuit changes from simultaneous sensory
changes. It consumes one of the round's 24 configurations, not an extra trial
budget, and never submits a notebook or invents a neural outcome.
"""
from __future__ import annotations
import argparse,copy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.research.joint_search import features,rate_constraint
from bridge.evidence_capsule import EvidenceCapsule
from decision.extended import ExtendedCircuit


def prepare(proposals,jobs,state,gated_proof,bank,output,part='joint-s2c'):
    proposals,jobs,state,gated_proof,bank,output=map(Path,(proposals,jobs,state,gated_proof,bank,output))
    if output.exists():raise FileExistsError('Preserve immutable counterfactual proposals')
    value=read(proposals);manifest=read(jobs);proof=read(gated_proof)
    native=state.parent/'verified/comparison.json';raw=read(native);origin=read(bank/'manifest.json')
    if (value['schema']!='joint_wang_candidates_v1' or value['round_id']!=manifest['round_id'] or
            raw['status']!='verified' or raw['jobs_manifest_sha256']!=sha(jobs) or proof['status']!='verified' or
            proof['native_source_proof_sha256']!=sha(native) or not proof['require_preferred_control'] or
            value['evidence_manifest_sha256']!=sha(bank/'manifest.json')):
        raise ValueError('Verified native controls and the unchanged joint sensory bank required')
    result=copy.deepcopy(value);result['part']=part;result['targeted_input_controls']={}
    for task,rows in result['candidates_by_task'].items():
        if {r['id'] for r in rows}!={f'joint-{i:02d}' for i in range(4,8)}:
            raise ValueError('Retain all four remaining registered Sobol points')
        job=next(j for j in manifest['jobs'] if j['tasks']==[task]);entry=next(j for j in proof['jobs'] if j['task']==task)
        capsule=EvidenceCapsule(bank,sha(bank/'manifest.json'),task,job['expected_checkpoint_sha256'][task])
        responsive=[]
        for candidate in job['native_plan']['candidates']:
            identity=candidate['id']
            if identity=='original-circuit':continue
            nominal=entry['preferred_controls'][identity]['25.0']
            background=entry['background_crossings'][identity]['25.0']
            if (background<=1 and nominal['eligible'] and nominal['unique_fraction']>=.8 and
                    nominal['preferred_accuracy']>=.8 and min(nominal['recall'])>0):
                responsive.append((nominal['preferred_accuracy'],identity,candidate,nominal,background))
        if not responsive:raise ValueError('No measured responsive nonreference circuit for '+task)
        _,identity,source,control,background=max(responsive,key=lambda r:(r[0],r[1]))
        reference=value['reference_by_task'][task]
        setting=dict(id='joint-08',circuit=ExtendedCircuit.from_dict(source['circuit']).to_dict(),
            **{key:reference[key] for key in ('gain','contrast','window_ms','evidence_case')},
            proposal='measured_responsive_circuit_with_identical_reference_sensory_input')
        features(setting,sorted(capsule.cases));domain=rate_constraint(capsule,setting)
        if not domain['valid']:raise ValueError('Counterfactual input exceeds native generator domain')
        setting['rate_constraint']=domain;rows.append(setting)
        result['targeted_input_controls'][task]=dict(source_physical_candidate=identity,
            source_native_jobs_sha256=sha(jobs),source_raw_proof_sha256=sha(native),source_gated_proof_sha256=sha(gated_proof),
            nominal_threshold_hz=25.,nominal_preferred_control=control,background_crossings=background,
            reference_mapping_sha256=capsule.cases[reference['evidence_case']]['mapping_sha256'],
            selected_using_human_responses=False,future_comparison_requires_matched_input_readout_and_native_streams=True)
    result['staged_optimization_limit']=dict(initial_sobol=8,targeted_same_input_control=1,bayesian_remaining=15,nonreference_total=24)
    result['counterfactual_not_a_measured_outcome']=True
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('proposals','jobs','state','gated-proof','bank','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--part',default='joint-s2c');a=p.parse_args()
    result=prepare(a.proposals,a.jobs,a.state,a.gated_proof,a.bank,a.output,a.part)
    print({task:[r['id'] for r in rows] for task,rows in result['candidates_by_task'].items()})
