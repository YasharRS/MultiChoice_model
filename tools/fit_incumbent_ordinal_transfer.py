"""Refit two TRAIN-locked ordinal maps on protected K4/source0; never score held data.

The independently reviewed five-fold cache selects ordinal3. Ordinal5 is a
prespecified secondary report, not a second opportunity to choose on held data.
No existing native, calibration, selection or producer source is modified.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.log_gain_native_api import read,bind,sha
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.cpu_fit_slots import reserve
from tools import refine_incumbent_confidence as cached
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.pooled_observation import make_target
from behavioral.pilot.observation import make_native
from behavioral.research import ordinal_confidence as ordinal
from tools.summarize_pooled_human_fit import learn_noimage

WORK=ROOT.parent/'work'
REG=ROOT/'research/INCUMBENT_ORDINAL_TRANSFER_20261105_v32.json'
OUTPUT=WORK/'pooled_human_fit_20261105_v32/incumbent_ordinal_transfer_01'
RESULT=ROOT/'research/INCUMBENT_K4_CONFIDENCE_RESULT_20261104_v30.json'
EXPECTED_TRAIN='be3b98d268aff6b11d5a1eccb38d41fc5f9d0de5d9e9ae627181dbc58e418c76'
ORIGINAL_OBSERVER=WORK/'pooled_human_fit_20261101/current_reference_R10_fit_01/4class/source_0/parametric.json'


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Prospectively bound artifact changed: '+spec['path'])
    return read(spec['path'])


def policy(reg):
    if (reg['task']!='4class' or reg['context']!='source_0' or reg['primary']!='ordinal3'
            or reg['secondary']!=['ordinal5'] or reg['levels']!=[3,5]
            or reg['original_TRAIN_signature']!=EXPECTED_TRAIN
            or reg['attempt_seconds']!=120. or reg['max_nfev']!=2000
            or reg['original_held_outcomes_used'] or reg['allow_held_scoring']):
        raise ValueError('Locked task/selection/acceptance/TRAIN-only scope changed')


def verified_cache(spec,review_spec):
    ledger=bound(spec);review=bound(review_spec)
    if (ledger['status']!='all_attempts_terminal' or ledger['error'] is not None
            or ledger['original_TRAIN_signature']!=EXPECTED_TRAIN
            or ledger['selected_by_ownTRAIN']!='ordinal3' or len(ledger['folds'])!=5
            or review['status']!='verified' or review['producer']!=spec
            or review['registration']!=ledger['registration']
            or review['selected_by_ownTRAIN']!='ordinal3' or review['held_human_outcomes_read']
            or review['attempts_replayed']!=60 or len(review['checks'])!=25):
        raise ValueError('Complete independently reviewed exact inner5 cache required')
    for row in ledger['folds']:
        for name in ('ordinal3','ordinal5'):
            entry=row['models'][name];model=bound(entry['model'])
            if entry['status']!='valid' or model['status']!='converged' or model['levels']!=int(name[-1]):
                raise ValueError('Invalid cached ordinal fit is not reusable evidence')
    return ledger,review


def source_closure():
    files={Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if not name:continue
        path=Path(name).resolve()
        if path.suffix=='.py' and path.is_relative_to(ROOT):files.add(path)
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(files)}


def register():
    if REG.exists():raise FileExistsError('Preserve existing prospective registration')
    result=read(RESULT)
    ledger,review=verified_cache(result['producer_ledger'],result['independent_review'])
    if result['selected_by_ownTRAIN']!='ordinal3':raise ValueError('Original cache selection differs')
    old=bound(ledger['registration'])
    reg=dict(schema='prospective_protected_K4_source0_ordinal_fullTRAIN_transfer_v32',
        status='registered_before_fullTRAIN_fits',recorded_at=datetime.now(timezone.utc).isoformat(),
        task='4class',context='source_0',primary='ordinal3',secondary=['ordinal5'],levels=[3,5],
        selected_from_inner_cache=result['producer_ledger'],inner_TRAIN_review=result['independent_review'],
        cached_result=bind(RESULT),old_registration=ledger['registration'],
        protocol=old['protocol'],reference_native_bank=old['reference_native_bank'],endpoint=old['endpoint'],
        original_numeric_protected_observer=bind(ORIGINAL_OBSERVER),
        original_TRAIN_signature=EXPECTED_TRAIN,expected_human_TRAIN_rows=11200,
        expected_TRAIN_sources=112,expected_native_images=560,expected_actual_native_paths=5600,native_R=10,
        original_held_outcomes_used=False,allow_held_scoring=False,new_neural_paths=0,
        selection='Reuse sealed inner5 selection ordinal3. Ordinal5 is fixed secondary; no new CV, numeric fit, histogram fit, or winner choice.',
        bins={'3':[100./3.,200./3.],'5':[20.,40.,60.,80.]},
        bin_convention='Lower-inclusive, upper-exclusive;100 belongs to last category. Same boundaries for original human and modeled reports.',
        ordinal_fit='Same cumulative-logit gap/latency model, TRAIN-native scales and global TRAIN-bin raw representatives;three fixed starts;unchanged KKT<=1e-4,finite,solver-success,no-worse-than-start.',
        controls='Frozen original protected numeric observer, plus same-ownTRAIN noise-only C means. No raw held means/metrics parsed by producer.',
        downstream='STOP after TRAIN models. Independent new TRAIN replay must be frozen before original source0 held comparison. Preserve raw0--100 meanC error and same-resolution proper ordinal distribution scores separately. No best promotion from this single context.',
        unchanged='All actual native paths,choices,DT/RT calibrations,original acceptance margins and main6D GP objective remain byte-exact.',
        limitations='Adaptive same-cohort conditional-observer study;not independent population validation;not evidence of full human fitting. No confidence invented for missing native decisions.',
        attempt_seconds=120.,max_nfev=2000,starts_per_model=3,max_local_fitters=2,
        operational_stage_seconds=1200.,output=str(OUTPUT),
        prior_costs=result['producer_ledger'],prior_TRAIN_review_costs=result['independent_review'],
        source_sha256=source_closure(),source_closure_policy='Every currently imported repository Python source plus producer, before any new fit.',
        best_replaced=False,human_fit_accepted=False,goal_complete=False)
    policy(reg);write_json(REG,reg);return reg


def load_inputs(reg):
    policy(reg)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered source changed: '+name)
    ledger,review=verified_cache(reg['selected_from_inner_cache'],reg['inner_TRAIN_review'])
    if ledger['registration']!=reg['old_registration']:raise ValueError('Cached policy changed')
    # Existing loader filters task/source metadata BEFORE parsing human outcomes.
    old,protocol,fold,train,paths,split=cached.inputs()
    for key in ('protocol','reference_native_bank','endpoint'):
        if reg[key]!=old[key]:raise ValueError('Wrong protected native/protocol binding')
    if training_signature(train)!=EXPECTED_TRAIN or len(train)!=11200 or len(paths)!=5600:
        raise ValueError('Full original outerTRAIN support/signature required')
    if bind(reg['original_numeric_protected_observer']['path'])!=reg['original_numeric_protected_observer']:
        raise ValueError('Frozen numeric observer changed')
    return fold,train,paths


def run(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Reconcile existing attempt; do not duplicate active or terminal fitter')
    reg=read(REG)
    if output!=Path(reg['output']).resolve():raise ValueError('Use prospectively registered output')
    cpu,tick=time.process_time(),time.monotonic();fold,train,paths=load_inputs(reg)
    target,native=make_target(train,4,norms=fold['norms']),make_native(paths,4)
    output.mkdir(parents=True)
    state=dict(schema='protected_ordinal_TRAIN_progress_v32',status='running',pid=os.getpid(),
        registration=bind(REG),completed_models=0,expected_models=2,new_neural_paths=0,original_held_outcomes_used=False)
    def progress(**value):
        state.update(value,wall_seconds=time.monotonic()-tick,updated_at=datetime.now(timezone.utc).isoformat())
        write_json(output/'progress.json',state);print('ORDINAL_TRANSFER '+json.dumps(value),flush=True)
    models={};error=None;terminal='incomplete_preserved'
    try:
        with state_lock(output/'TRAIN_ledger.json'),reserve(WORK/'cpu_fit_slots',timeout=120,on_wait=lambda:progress(phase='waiting_cpu_slot')):
            for levels in reg['levels']:
                if time.monotonic()-tick>reg['operational_stage_seconds']:raise TimeoutError('Operational ordinal transfer stage watchdog')
                name='ordinal'+str(levels);progress(phase='full_ownTRAIN_fit',family=name)
                model=ordinal.fit(target,native,levels,seconds=reg['attempt_seconds'],max_nfev=reg['max_nfev'])
                path=output/(name+'_fullTRAIN.json');write_json(path,model)
                models[name]=dict(model=bind(path),status=model['status'],role='primary' if levels==3 else 'prespecified_secondary')
                progress(completed_models=len(models),phase='model_terminal',family=name,model_status=model['status'])
            noimage=learn_noimage(train,4);write_json(output/'noise_only_fullTRAIN.json',dict(training_signature=EXPECTED_TRAIN,model=noimage))
            terminal='TRAIN_fits_complete_awaiting_independent_review' if all(v['status']=='converged' for v in models.values()) else 'invalid_TRAIN_models_preserved'
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc);raise
    finally:
        record=dict(schema='protected_K4_source0_ordinal_fullTRAIN_transfer_v32',status=terminal,error=error,
            registration=bind(REG),models=models,training_signature=training_signature(train),
            human_TRAIN_rows=len(train),human_subjects=len({r['subject_id'] for r in train}),
            native_paths=len(paths),native_images=len({r['index'] for r in paths}),native_R=10,
            source_ids=sorted({r['source_id'] for r in train}),groups=[list(g) for g in target.groups],
            noimage_model=bind(output/'noise_only_fullTRAIN.json') if (output/'noise_only_fullTRAIN.json').exists() else None,
            original_numeric_observer=reg['original_numeric_protected_observer'],
            prior_costs=reg['prior_costs'],prior_TRAIN_review_costs=reg['prior_TRAIN_review_costs'],
            actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
            all_attempts_preserved=True,new_CV_fits=0,new_neural_paths=0,new_numeric_fits=0,
            choices_DT_RT_unchanged=True,original_held_outcomes_used=False,held_scoring_performed=False,
            best_replaced=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'TRAIN_ledger.json',record);progress(status=terminal,phase='TRAIN_terminal',error=error)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--register',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=register() if args.register else run(args.output or OUTPUT)
    print(json.dumps(dict(status=result['status'],registration=str(REG),models=result.get('models'))))
