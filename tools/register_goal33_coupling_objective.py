"""Freeze unchanged behavioral loss for a distinct connection-family identity."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime,timezone
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.class_shared_coupling_objective import SCHEMA,REQUIRED_SOURCES,registration_inputs
from behavioral.research.class_shared_coupling_plan import ORDER
from behavioral.research.goal32_native_objective import POLICIES
from behavioral.pilot.common import fingerprint
from tools.score_goal33_native_point import bind,read,bound
from tools.kaggle_parallel_vision import write_json


def register(prior_analysis,plan_preparation,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve each immutable objective contract')
    prior=read(prior_analysis);plans=read(plan_preparation)
    input_review=bound(plans['input_review']);capsules=bound(input_review['preparation'])
    if (prior['schema']!='goal33_ax_native_objective_registration_v1'
            or plans['status']!='identity_plans_validated_not_execution_ready'
            or input_review['status']!='verified_identity_and_sensory_domain_not_native_fit'):
        raise ValueError('Original Ax policy and independently verified identity plans required')
    families={}
    for task,spec in plans['tasks'].items():
        template=capsules['tasks'][task]['manifest'];m=bound(template);design=bound(spec['design'])
        if m['parameters']!=dict(mix=0.,gain=1.,temporal_tilt=0.):raise ValueError('Exact identity template required')
        direction_reg=bound(capsules['registration']);directions=bound(bound(direction_reg['direction_review'])['manifest'])
        proposal=bound(directions['tasks'][task]);parent=bound(proposal['parent_measurement'])
        if parent['status']!='valid':raise ValueError('Verified valid parent required before any new search')
        families[task]=dict(template_manifest=template,parent_measurement=proposal['parent_measurement'],
            parent_fixture=spec['actual_parent_fixture'],parent_anchor=design['parent_anchor'],
            TRAIN_signature=m['TRAIN_signature'],parent_intrinsic_circuit=m['parent']['circuit'],
            learned_direction_weights=m['weights'],new_supervision_scope=m['training_scope'],
            fixed_static_clean_visual_TRAIN_q95=m['parent']['positive_scale95'],
            identity_input_review=bind(plans['input_review']['path']))
    keep=('protocol','stimulus_preparation','confidence_families','objective_formula','choice_guards',
          'nonworse_tolerance','attempt_watchdogs_seconds','max_nfev','worker_watchdog_seconds',
          'max_fit_processes','threads_per_process','context','held_outcomes_used')
    reg={n:deepcopy(prior[n]) for n in keep}
    reg.update(schema=SCHEMA,recorded_at=datetime.now(timezone.utc).isoformat(),status='registered_before_new_native_measurements',
        prior_Ax_objective=bind(prior_analysis),families=families,
        reference_bank=bound(families['4class']['parent_measurement'])['reference_bank'],
        readout_policies=POLICIES,parameter_order=list(ORDER),parameter_bounds=[[0.,1.],[.5,1.25],[-.5,.5]],
        source_sha256={n:bind(ROOT/n)['sha256'] for n in sorted(set(REQUIRED_SOURCES)|set(prior['source_sha256']))},
        loss_and_observer_freedom_changed=False,new_numeric_SNN_training=False,
        no_old_history_mixing=True,human_supervised_connector_both_tasks=True,
        baseline_reuse='Only the exact identity mix0/gain1/tilt0 may reuse its actually executed fixed-parent R1 measurement after full byte-exact input/circuit/readout/seed/slot and unchanged numerical-executor proof. This is not a new simulation or repetition.',
        unknown_R1_variance='unresolved_not_zero',native_control_failure_has_no_J=True,
        selection='Actual new native J plus all original separate human/native guards; lower J must also improve the fixed parent to replace it. No held scoring or proxy objective is an observation.',
        human_fit_accepted=False,goal_complete=False)
    reg['objective_signature_sha256']=fingerprint({n:reg[n] for n in ('objective_formula','protocol','confidence_families',
        'choice_guards','nonworse_tolerance','families','parameter_order','parameter_bounds')})
    write_json(output,reg)
    # Metadata/source-only contract check; never load the human trial CSV here.
    for task in families:registration_inputs(output,task)
    return reg


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prior-analysis',type=Path,required=True);p.add_argument('--plan-preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=register(a.prior_analysis,a.plan_preparation,a.output)
    print(json.dumps(dict(status=r['status'],objective_signature_sha256=r['objective_signature_sha256'],new_fits=0)))
