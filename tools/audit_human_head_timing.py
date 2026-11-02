"""OwnTRAIN-only timing/strength audit of the newly trained K4 sensory heads.

The CPU training link integrates all30bins; actual Wang can commit earlier.
Quantify this mismatch without fitting or changing any sensory/circuit model.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.native_link_capsule import NativeLinkEvidenceCapsule
from tools.fit_native_link_observers import check_native,binding
from tools.kaggle_parallel_vision import write_json


def integrals(e,latency_s):
    e=np.asarray(e,float)
    if e.shape!=(30,4) or not np.isfinite(e).all() or np.any(e<0):raise ValueError('Exact ordered K4 evidence required')
    edges=np.rint(np.linspace(50.,1050.,31)/.1)*.1/1000.-.05
    durations=np.diff(edges)
    partial=np.maximum(0.,np.minimum(edges[1:],latency_s)-edges[:-1])
    return durations@e,partial@e


def audit(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every timing audit')
    reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered timing interpretation changed')
    for key in ('protocol','observer_registration','native_bank','prior_ledger','native_jobs','native_human_review'):
        if binding(reg[key]['path'])!=reg[key]:raise ValueError('Registered source changed: '+key)
    tick=time.monotonic();cpu=time.process_time();protocol=read(reg['protocol']['path']);obs=read(reg['observer_registration']['path'])
    reference,heads=check_native(reg['native_bank']['path'],obs);job=read(reg['native_jobs']['path'])['jobs'][0]
    cap=NativeLinkEvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_origin_manifest_sha256'],'4class',job['expected_checkpoint_sha256']['4class'])
    summaries=[]
    for grouping in ('source','subject'):
        for fold in protocol['tasks']['4class']['folds'][grouping]:
            context=grouping+'_'+str(fold['fold'])
            for arm,name,rows in (('reference','causal-kernel',reference),('human_head',context,heads[context])):
                own=[r for r in rows if r['source_id'] in fold['train_ids']] if grouping=='source' else rows
                consumed=[];latencies=[];totals=[];early_matches=[];full_matches=[];rank_changes=0;zeros=0;missing=0;mean_errors=[]
                for r in own:
                    e=cap.evidence(name,r);gain=cap.gain_hz(name,8.);full,partial=integrals(e,1.)
                    mean_errors.append(float(np.abs(full*gain-np.array(r['input_mean_hz'])).max()))
                    if mean_errors[-1]>1e-8:raise ValueError('Reconstructed totalphysicalHz differs from recorded native input')
                    totals.append(float(full.sum()*gain))
                    if r['choice']<0 or r['L_s'] is None:missing+=1;continue
                    latency=float(r['L_s']);latencies.append(latency);full,partial=integrals(e,latency)
                    if full.sum()==0:zeros+=1;continue
                    consumed.append(float(partial.sum()/full.sum()))
                    def winner(x):
                        ids=np.flatnonzero(x==x.max());return int(ids[0]) if x.sum()>0 and len(ids)==1 else None
                    before,after=winner(partial),winner(full)
                    early_matches.append(before==r['choice']);full_matches.append(after==r['choice']);rank_changes+=before!=after
                summaries.append(dict(context=context,arm=arm,ownTRAIN_native_paths=len(own),human_TRAIN_signature=fold['train_signature'],
                    actual_unique_paths=len(latencies),omissions=missing,zero_evidence_unique_paths=zeros,
                    median_neural_latency_s=float(np.median(latencies)),fraction_unique_decisions_before_input_end=float(np.mean(np.array(latencies)<1.)),
                    mean_fraction_input_after_decision=float(1.-np.mean(consumed)),median_fraction_input_after_decision=float(1.-np.median(consumed)),
                    class_evidence_argmax_changes_after_decision=rank_changes,nonzero_unique_paths=len(consumed),
                    input_prefix_argmax_agreement_with_native_choice=float(np.mean(early_matches)),all30bins_argmax_agreement_with_native_choice=float(np.mean(full_matches)),
                    total_input_Hz_quantiles=np.quantile(totals,[0,.1,.5,.9,1.]).tolist(),maximum_recorded_Hz_reconstruction_error=max(mean_errors),
                    native_L_measured_relative_to_physical_sensory_onset=True,partial_integral_is_input_exposure_not_a_neural_state=True))
    result=dict(schema='new_K4_human_head_ownTRAIN_timing_audit_v1',status='verified_diagnostic_only',registration=binding(registration),contexts=summaries,
        human_responses_read=False,outer_held_source_rows_used=False,subject_grouping_contains_its_shared_presented_images=True,
        latency_specific_prefix_not_available_to_a_predictor=True,connector_or_circuit_parameters_selected=False,
        source_scope='CurrentnewK4humanheads; not a rerun of the closedoldvisualhead temporal/delayedgapstudies.',
        new_observer_or_connector_fits=0,new_native_paths=0,new_process_seconds={'3class':0.,'4class':time.process_time()-cpu},
        wall_seconds=time.monotonic()-tick,prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],contexts=len(r['contexts']),new_fits=0,new_native_paths=0)))
