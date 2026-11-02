"""One exact K4 bank -> TRAIN observers -> independent TRAIN seal -> held report.

Waits for the existing native collector; never submits or repeats a notebook,
fits the connector, changes choices, or restarts an existing observation fit.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json,state_lock


def binding(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def finalize(draft_path,science):
    draft_path,science=Path(draft_path).resolve(),Path(science).resolve();draft=read(draft_path)
    root=Path(draft['pipeline_directory']);root.mkdir(parents=True,exist_ok=True);record=root/'controller.json'
    if record.exists():raise FileExistsError('Inspect the existing pipeline/controller; never duplicate')
    tick=time.monotonic();steps=[]
    value=dict(status='running',phase='waiting_independent_native_bank',pid=os.getpid(),draft=binding(draft_path),
        steps=steps,raw_human_upload=False,new_GPU_jobs=0,human_fit_accepted=False,goal_complete=False)
    def save(**extra):
        value.update(extra,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick);write_json(record,value)
    def check_sources():
        if binding(draft_path)!=value['draft']:raise ValueError('Prepared pipeline changed')
        for name,digest in draft['source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Bound observer pipeline source changed: '+name)
    def execute(label,script,args,timeout):
        check_sources();log=root/(str(len(steps)).zfill(2)+'-'+label+'.log');start=time.monotonic();save(phase=label)
        with log.open('x',encoding='utf-8') as stream:
            try:code=subprocess.run([str(science),'-X','utf8','-u',str(ROOT/script),*map(str,args)],cwd=ROOT,
                stdout=stream,stderr=subprocess.STDOUT,timeout=timeout).returncode
            except subprocess.TimeoutExpired:code=-1
        steps.append(dict(step=label,returncode=code,wall_seconds=time.monotonic()-start,log=binding(log)));save()
        print(json.dumps(dict(step=label,returncode=code)),flush=True)
        if code:raise RuntimeError(label+' did not complete; preserve its outputs before any repair')
    with state_lock(record):
        save();print(json.dumps(dict(controller_pid=os.getpid(),record=str(record))),flush=True)
        try:
            for key in ('fits','TRAIN_review','comparison'):
                if Path(draft[key]).exists():raise FileExistsError('An observation attempt already exists: '+key)
            native_controller=Path(draft['native_controller']);bank=Path(draft['native_bank'])
            while time.monotonic()-tick<9000:
                check_sources();current=read(native_controller)
                if current['jobs_manifest_sha256']!=draft['registration']['native_jobs']['sha256']:raise ValueError('Waiting on the wrong native controller')
                if current['status']=='native_bank_verified':break
                if current['status']!='running':raise RuntimeError('Native review stopped: '+str(current.get('error')))
                save(native_phase=current.get('phase'));time.sleep(15)
            else:raise TimeoutError('Local observation pipeline wait watchdog; no remote job altered')
            # No human calibration or held scoring occurs before this proof.
            from tools.fit_native_link_observers import check_native
            check_native(bank,draft['registration'])
            regpath=Path(draft['registration_path'])
            if regpath.exists():raise FileExistsError('An observer registration already exists')
            registration=dict(draft['registration'],registered_at=datetime.now(timezone.utc).isoformat(),
                independently_verified_native_bank=binding(bank),status='registered_after_independent_native_verification_before_observer_fitting')
            write_json(regpath,registration);save(registration=binding(regpath),native_bank=binding(bank))
            execute('fit_ownTRAIN','tools/fit_native_link_observers.py',['--bank',bank,'--registration',regpath,'--output',draft['fits']],7500)
            save(observer_ledger=binding(Path(draft['fits'])/'outer_ledger.json'))
            execute('independent_TRAIN_review','tools/review_native_link_observers.py',['--fits',draft['fits'],'--output',draft['TRAIN_review']],1200)
            proof=read(Path(draft['TRAIN_review'])/'TRAIN_verification.json')
            if proof['status'] not in ('verified','verified_available_invalid_preserved') or proof['held_evaluation_performed']:
                raise ValueError('TRAIN must be independently sealed before reading held outcomes')
            execute('held_comparison','tools/compare_native_link_humans.py',['--fits',draft['fits'],'--TRAIN-review',Path(draft['TRAIN_review'])/'TRAIN_verification.json','--output',draft['comparison']],1800)
            save(status='human_comparison_available_scientific_review_pending',phase='awaiting_independent_endpoint_acceptance_audit',
                comparison=binding(Path(draft['comparison'])/'comparison.json'))
        except Exception as exc:save(status='needs_review',phase='stopped_preserving_outputs',error=type(exc).__name__+': '+str(exc))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--draft',type=Path,required=True);p.add_argument('--science-python',type=Path,required=True)
    a=p.parse_args();r=finalize(a.draft,a.science_python);print(json.dumps({k:r[k] for k in ('status','phase')}));raise SystemExit(0 if r['status']=='human_comparison_available_scientific_review_pending' else 2)
