"""Collect and score one complete W0 feedback pair with the original fixed clock."""
import argparse,hashlib,json,os
from pathlib import Path
import time
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from tools import w0_sensory_variance_fixed_gpu as packet
from tools import w0_sensory_variance_contract as native
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock
from behavioral.research.filtered_wang_target import score_native

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def checked(r):assert pin(r['path'])['sha256']==r['sha256'];return read(r['path'])
def put(p,v):
    with Path(p).open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)

def main():
    p=argparse.ArgumentParser()
    for name in ('base-repo','deployment','inventory','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--coordination-root',type=Path,default=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/native_intrinsic_observer_coordination'))
    a=p.parse_args();cpu,wall=time.process_time(),time.monotonic()
    with numerical_slot(state_lock,a.coordination_root):
        bank=packet.collect(a.base_repo,a.deployment,a.inventory,a.output)
        assert bank['schema']==native.BANK_SCHEMA and bank['baseline_selected_replay_passed'] is True
        bridge=checked(bank['bridge_lock']);target=checked(bridge['target'])
        assert bridge['DT_slope']==1. and bridge['DT_offset_s']==.40484409904298024
        assert len(bank['records'])==2 and all(r['repeat_ids']==[0] and r['native_controls_eligible'] for r in bank['records'])
        reference,candidate=bank['records'];rr,cr=checked(reference['endpoints']),checked(candidate['endpoints'])
        assert len(rr)==len(cr)==720 and rr==checked(bridge['selected_R0_endpoints'])
        scores=[score_native(target,rows,bridge['DT_offset_s'],rr) for rows in (rr,cr)]
        scorepins=[put(a.output/(name+'_score.json'),score) for name,score in zip(('reference','candidate'),scores)]
        metrics=('accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction')
        delta={name:scores[1]['metrics'][name]-scores[0]['metrics'][name] for name in metrics}
        guards={name:value<=1e-12 for name,value in delta.items()}
        preparation=read(a.deployment.with_name('local_preparation.json'))
        study=checked(preparation['sensory_variance_registration'])
        scope=dict(schema='W0_sensory_variance_collector_scope_v1',status='full_native_bank_scored_pending_independent_review',
            native_bank=pin(a.output/'verified_bank.json'),registration=preparation['sensory_variance_registration'],
            proposal_review=study['proposal_review'],scores=dict(reference=scorepins[0],candidate=scorepins[1]),
            J_reference=scores[0]['objective']['J'],J_candidate=scores[1]['objective']['J'],
            five_guard_deltas=delta,five_guards=guards,
            all_five_guards_noninferior=all(guards.values()),
            full_images_per_arm=720,actual_repeats=1,DT_offset_s=bridge['DT_offset_s'],DT_slope=1.,
            no_fitted_choice_readout=True,no_fitted_DT_regression=True,confidence_not_scored=True,
            only_mean_matched_sensory_event_variance_changed=True,
            current_run_cost_ledger=bank['cost_ledger'],additional_prior_cost_ledger=study['additional_prior_cost_ledger'],
            cost_ledgers_form_ancestry_not_duplicate_additional_charges=True,
            original_historical_costs_preserved=True,process_CPU_seconds=time.process_time()-cpu,
            wall_seconds=time.monotonic()-wall,accepted=False,automatic_next_submission=False)
        scopepin=put(a.output/'sensory_variance_collection_scope.json',scope)
    print(json.dumps(dict(bank=pin(a.output/'verified_bank.json'),scope=scopepin,status=scope['status'],accepted=False)))
if __name__=='__main__':main()
