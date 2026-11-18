"""Preserve the completed read-only study and its next falsifiable hypothesis.

Writes only declared research records/helpers. No numerical fit, native package,
API access, submission, cleanup, or changes to any live execution source.
"""
import hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
I=B/'output/filtered_wang_fit_20261118_01_independent'
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def new(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
    return pin(p)
def update(p,v):
    temporary=p.with_name(p.name+'.timing-stage.pending')
    new(temporary,v);temporary.replace(p)

def main():
    now=datetime.now(timezone.utc).isoformat()
    producer=O/'K3_half_R3_residual_timing_01/report.json'
    review=O/'K3_half_R3_residual_timing_independent_review_01/report.json'
    p,q=read(producer),read(review)
    assert pin(producer)==q['producer_report'] and q['status']=='passed'
    assert q['all_private_witnesses_replayed'] and q['original_native_scores_unchanged']
    assert all(q[k] for k in ('no_new_fits','no_new_native_run','no_API')) and not q['accepted']
    helpers=R/'research/reproducibility_helpers/K3_half_R3_timing_20261118'
    results=R/'research/reviews/K3_half_R3_timing_20261118'
    helpers.mkdir();results.mkdir()
    files=[I/'diagnose_K3_half_R3_residual_timing_01.py',I/'test_K3_half_R3_residual_timing_01.py',
        I/'K3_half_R3_residual_timing_registration_01.json',I/'review_K3_half_R3_residual_timing_01.py',
        I/'K3_half_R3_residual_timing_review_registration_01.json',I/'run_registered_readonly_diagnostic_01.py',
        I/'record_reviewed_K3_timing_stage_01.py']
    saved=[]
    for source in files:
        dest=helpers/source.name;shutil.copyfile(source,dest)
        assert pin(source)['sha256']==pin(dest)['sha256'];saved.append(dict(original=pin(source),repository=pin(dest)))
    for source,name in ((producer,'diagnostic_report.json'),(review,'independent_review.json'),
        (O/'K3_half_R3_residual_timing_01_operational_01/runtime.json','diagnostic_runtime.json'),
        (O/'K3_half_R3_residual_timing_independent_review_01_operational_01/runtime.json','review_runtime.json')):
        dest=results/name;shutil.copyfile(source,dest)
        assert pin(source)['sha256']==pin(dest)['sha256'];saved.append(dict(original=pin(source),repository=pin(dest)))
    # Private image/path witnesses, subject rows and learned payloads stay in place.
    study=dict(schema='reviewed_K3_half_R3_timing_localization_v1',recorded_at=now,status='independently_verified_readonly_localization',
        producer_report=pin(producer),independent_review=pin(review),saved_provenance=saved,
        images=540,human_rows=10785,native_paths=3240,verified_transfer_edges=q['verified_transfer_edges'],
        scope='All existing actual R3 paths for both original and half connector. Descriptive full-cohort fitting; no new neural data or observational replication.',
        private_witnesses_preserved_local=p['private_image_path_witnesses'],raw_subject_rows_or_private_witnesses_committed=False,
        candidate_findings=q['roles'][1]['subsets'],all_cells_pairs_and_physical_prefixes_verified=True,
        unchanged_native_accuracy_MAE=q['roles'][1]['original_accuracy_MAE'],unchanged_native_DT_MAE_s=q['roles'][1]['original_DT_MAE_s'],
        limitations=['Transfer weights summarize overused unique native choices relative to per-image human response pools; they do not replace the subject-balanced objective.',
            'Future-input averages classify later evidence only. They were not used to construct the causal prefix or change the recorded decision.',
            'Late evidence is an association. A longer membrane time constant can change closed-loop dynamics and is not guaranteed to correct choices.',
            'Other transfer edges remain weak throughout the input and may require a genuinely different shared connector; do not infer that timing alone repairs all errors.'],
        cost=dict(diagnostic_process_CPU_seconds=p['cost']['process_CPU_seconds'],independent_review_process_CPU_seconds=q['cost']['process_CPU_seconds'],
            total_new_process_CPU_seconds=p['cost']['process_CPU_seconds']+q['cost']['process_CPU_seconds'],threads=1,new_fits=0,new_native_paths=0,new_API_calls=0),
        past_costs_retained=True,head_dual_reference_qualified=False,head_promoted=False,accepted=False,final_identity_locked=False)
    study_pin=new(R/'research/K3_HALF_R3_TIMING_REVIEW_20261118.json',study)
    physics=[R/'decision/synaptic_precision_graph.py',R/'decision/extended.py',R/'decision/synaptic_precision.py']
    hypothesis=dict(schema='fixed_half_head_one_parameter_native_hypothesis_v1',recorded_at=now,
        status='registered_pending_separate_implementation_and_preflight',authority='Existing active filtered-native Goal and FILTERED_NATIVE_MODEL_SCOPE_AUTHORIZATION_20261118.json',
        rationale_review=study_pin,independent_timing_review=pin(review),
        question='Does increasing the excitatory membrane integration time from20 to24ms on the SAME frozen half-head reduce premature low-noise Dog/Horse choice errors?',
        exact_proposed_difference=dict(parameter='excitatory_tau_ms',reference=20.,candidate=24.,units='ms'),
        native_equation='dV/dt = (-gAMPA*(V-VE)-gNMDA*(V-VE)/(1+exp(-V/mV*0.062)/3.57)-gGABA*(V-VI)-(V-Vl))/tau',
        direction_interpretation='At an identical voltage/conductance state, tau20->24 scales the E voltage derivative by5/6. All leak and synaptic terms are scaled together. This does not guarantee slower decisions or improved choices in the recurrent stochastic circuit.',
        physics_source_pins=[pin(x) for x in physics],
        compared_DATA_inputs='The reviewed half-head evidence array in BOTH arms, before exactly one frozen exp([0,.05,-.05]) scaling. Do not use the original-head reference array for one DATA arm.',
        half_head_input_manifest=p['input_manifest'],research_head_status='R3 improves working-reference guards but neutral-reference tie SEM is unresolved; exploratory research head only, not a qualified/final identity.',
        unchanged='All other theta0 values, 3000 total neurons, SNN/RFF/weights/q95/gain/contrast, all540stimuli, fixed500ms preserved-event schedule, first strict25Hz readout, DT slope1/offset.59814051609296 remain unchanged.',
        first_measurement='One fresh paired R1 with all540 images per arm, repeat0 seed2026110201 and exact original physical slots; 54DATA batches plus4nominal control proofs. No proxy probability score or new observer fitting.',
        prelaunch_requirements=['A new truthful fixed-research-head intrinsic contract and physical identities, without forging a qualified-head lock.',
            'Original-image full/masked technical anchors remain original theta0/evidence. Validate CPU-CUDA correspondence for the actual candidate tau24, runtime update, independent replicas and both GPUs.',
            'An independent collector must verify all physical parameters per role, all1080DATApaths, raw counts/raster reference replay against the archived half-head repeat0, source/privacy/version/provenance and complete output backup.',
            'Fresh actual owner occupancy/quota and storage forecasts; preserve all old costs and the live W0 job without cancellation or duplication.'],
        decision='Prespecified all-five native guard and fixed cost screening versus paired half-head and original-neutral reference. R1 cannot establish stable improvement; matched R3 and unchanged dual-reference uncertainty requirements precede any promotion.',
        no_guaranteed_gain=True,parameter_grid=False,new_fit_or_simulation_by_registration=False,remote_submissions=0,accepted=False,final_identity_locked=False)
    hyp_pin=new(R/'research/K3_HALF_TIMING_NATIVE_HYPOTHESIS_20261118.json',hypothesis)
    path=R/'research/FILTERED_NATIVE_CONTINUATION_20261118.json';state=read(path)
    state['updated_at']=now;state['K3_half_R3_timing_review']=study_pin;state['K3_next_registered_native_hypothesis']=hyp_pin
    state['next_actions'][0]='Keep the same W0 aahm18766/w0-intrinsic-c358f4261792 running per the user\'s keep-in-queue instruction. It naturally started; use only observer13076/session76192 and finalizer24004/session57253. No cancel, migration or duplicate.'
    state['next_actions'][2]='The new half-head timing study is independently verified (all5306 transfer edges, exact physical prefixes and original scores). Prepare one specifically registered20->24ms E-time native probe with the same half-head in both DATA arms; first complete the new truthful contract, candidate-parameter CPU-CUDA controls and independent collector. Registration is not a submission or improvement.'
    update(path,state)
    path=R/'research/FILTERED_NATIVE_WANG_EXECUTION_20261118.json';state=read(path)
    state['updated_at']=now;state['K3_half_R3_timing_review']=study_pin;state['K3_next_registered_native_hypothesis']=hyp_pin
    state['accepted']=False;update(path,state)
    text=(f'\n{now} | Newhalf-headR3 timingdiagnostic independentlyverified:all540images/10785rows/3240paths and5306weightedtransferedges;exact500mspreserveddose,oneclassscaling,causalprefixes,allcells/pairs/originalcostsverified. Low-noiseHorse/Dog neededresponseflow haslater-leadingevidence51.04%/52.15%;otheredgesweakthroughout. Associationonly,nocounterfactualgain. Diagnostic.578125CPU-s+independentreview.921875CPU-s=1.5s;zero fits/API/nativepaths. Allprivatewitnessesretainedlocal. OnefalsifiableE_tau20->24ms fixedhalf-headhypothesisregisteredpendingnewcontract/actualcandidateCPU-CUDA/rawcollector/preflight;NOTsubmitted. Halfheadstillunqualifiedduetoneutraltieuncertainty,unchangedcriteria. W0exactexistingjobnaturallystartednative_measurement;noqueuecancellation/migration/duplicate. Goalactive/unachieved.\n')
    with (R/'research/FILTERED_NATIVE_WANG_CHANGELOG_20261118.txt').open('a',encoding='utf8',newline='\n') as f:f.write(text)
    print(json.dumps(dict(study=study_pin,hypothesis=hyp_pin,repository_files_saved=len(saved),total_new_CPU_seconds=1.5)))

if __name__=='__main__':main()
