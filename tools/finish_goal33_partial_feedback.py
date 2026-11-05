"""Finite postprocessor of one existing native controller, without submissions.

Waits for the actual owned process to exit after its preserved native handoff;
then replays raw controls, tells fresh fork snapshots and updates/reviews the
native-control GPs. It never polls Kaggle, duplicates downloads or fits humans.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.goal32_native_objective import bind,bound,read,sha
from tools.kaggle_parallel_vision import state_lock,write_json
from tools.run_goal33_ax_loop import python_processes,native_process_guard,validate_handoff


def ready(controller,live):
    if live:return False
    if controller['status']!='Ax_native_results_ready_for_tell':
        raise RuntimeError('Native controller stopped without a fully verified handoff; cause review required')
    return True


def expected_support(reg):
    count=reg.get('expected_points_per_task',9)
    if type(count) is not int or count<9:raise ValueError('Registered complete growing native support required')
    return count


def finish(registration,output):
    registration=Path(registration).resolve();reg=read(registration)
    if reg['schema']!='registered_finite_partial_native_feedback_v1':raise ValueError('Registered finite stage required')
    expected=expected_support(reg)
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Reconcile the previous finite feedback process; never duplicate it')
    native_reg=bound(reg['native_registration']);request=bound(native_reg['Ax_requests'])
    if native_reg['jobs_manifest']!=reg['jobs_manifest']:raise ValueError('Wrong native run')
    bound(reg['prior_data_registration'])
    for task,spec in reg['states'].items():
        if spec!=request['tasks'][task]['ax_state_binding']:raise ValueError('Wrong reserved fork state')
        bound(spec)
    output.mkdir(parents=True);record=output/'controller.json';tick=time.monotonic();cpu=time.process_time()
    value=dict(schema='finite_partial_native_feedback_controller_v1',status='running',phase='waiting_owned_native_controller',
        pid=os.getpid(),command=sys.argv,registration=bind(registration),children={},new_submissions=0,
        max_local_fitters=2,held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False)
    def source_guard():
        for name,digest in reg['source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Bound finite-feedback source changed: '+name)
    def save(**fields):
        value.update(fields,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick)
        write_json(record,value)
    def invoke(interpreter,script,args,label,watchdog=300):
        source_guard();log=output/(label+'.log')
        with log.open('x',encoding='utf-8') as stream:
            child=subprocess.Popen([str(interpreter),'-u',str(ROOT/script),*map(str,args)],cwd=ROOT,
                stdout=stream,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1'))
            value['children'][label]=dict(pid=child.pid,log=str(log),status='running');save()
            try:code=child.wait(timeout=watchdog)
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True,timeout=30)
                child.wait(timeout=30);save(status='technical_failure_preserved',phase=label)
                raise TimeoutError('Owned feedback child operational watchdog: '+label)
        value['children'][label].update(status='terminal',exit_code=code);save()
        if code:raise RuntimeError('Preserved finite-feedback child failed: '+label)
    numerical=Path(reg['numerical_interpreter']);axpython=Path(reg['Ax_interpreter'])
    with state_lock(record):
        try:
            source_guard();save()
            while True:
                controller=read(reg['native_controller'])
                if controller['pid']!=reg['owned_native_pid']:
                    raise RuntimeError('Registered native controller identity changed; reconcile before feedback')
                live=native_process_guard(python_processes(),reg['jobs_manifest']['path'],controller)
                save(native_controller_live=live,native_status=controller['status'])
                if ready(controller,live):break
                time.sleep(30)
            # The original controller is genuinely terminal, so this snapshot is
            # immutable and cannot race a live backup, collector or human fitter.
            frozen=output/'terminal_native_controller.json';shutil.copyfile(reg['native_controller'],frozen)
            handoff=bound(controller['Ax_handoff']);validate_handoff(handoff,native_reg,request)
            costs=bound(controller['costs'])
            prior=bound(reg['prior_data_registration']);scores=prior['scores']+[r['result'] for r in handoff['measurements']]
            data_reg=dict(schema='registered_native_feasibility_data_v1',objective_registration=native_reg['analysis_registration'],
                banks=prior['banks']+[handoff['native_bank']],scores=scores,
                source_sha256={n:reg['source_sha256'][n] for n in reg['data_sources']},
                unknown_R1_variance_not_zero=True,held_human_outcomes_used=False,goal_complete=False)
            data_path=output/'native_data_registration.json';write_json(data_path,data_reg)
            data=output/'native_data.json';save(phase='independent_raw_control_replay')
            invoke(numerical,'tools/prepare_native_feasibility_data.py',['--registration',data_path,'--output',data], 'replay-raw-controls')
            raw=read(data)
            if any(sum(r['task']==t for r in raw['records'])!=expected for t in ('3class','4class')):
                raise ValueError('Expected every registered measured native point per task')
            feedback_reg=dict(schema='registered_partial_native_Ax_feedback_v1',terminal_controller=bind(frozen),
                handoff=controller['Ax_handoff'],native_data=bind(data),costs=controller['costs'],states=reg['states'],
                source_sha256={n:reg['source_sha256'][n] for n in reg['feedback_sources']})
            fp=output/'feedback_registration.json';write_json(fp,feedback_reg);save(phase='actual_partial_Ax_tell')
            invoke(axpython,'tools/update_native_constrained_ax.py',['--registration',fp,'--output',output/'Ax_feedback'], 'Ax-feedback')
            gpreg=dict(schema='registered_native_feasibility_surrogate_v1',data=bind(data),expected_points_per_task=expected,
                unsubmitted_requests=None,seed=0,maxiter=500,watchdog_seconds=120,
                source_sha256={n:reg['source_sha256'][n] for n in reg['GP_sources']},
                role='Auxiliary native acquisition constraint; actual gates and J unchanged',goal_complete=False)
            gp=output/'native_GP_registration.json';write_json(gp,gpreg);save(phase='native_GP_update_and_review')
            # Serial calls are intentional: at most one local numerical child,
            # no cross-thread record races and never more than the two-worker cap.
            reviews={}
            for task in ('3class','4class'):
                folder=output/'native_GP'/task
                invoke(axpython,'tools/fit_native_feasibility_gp.py',['--registration',gp,'--task',task,'--output',folder], 'GP-'+task)
                proof=folder/'independent_review.json'
                invoke(axpython,'tools/review_native_feasibility_gp.py',['--fit',folder/'result.json','--output',proof], 'GP-review-'+task)
                reviews[task]=bind(proof)
            feedback=bind(output/'Ax_feedback/feedback.json')
            local_costs=dict(schema='append_only_partial_feedback_costs_v1',prior_costs=controller['costs'],
                all_prior_charges_retained=True,new_charge_is_this_block_only=True,
                raw_control_replay_seconds=raw['actual_process_seconds'],
                Ax_import_seconds=read(feedback['path'])['actual_process_seconds'],
                GP_seconds={t:read(output/'native_GP'/t/'result.json')['actual_process_seconds'] for t in reviews},
                GP_review_seconds={t:read(reviews[t]['path'])['actual_process_seconds'] for t in reviews},
                controller_process_seconds=time.process_time()-cpu,
                child_import_startup_seconds='not included in body CPU fields; wall logs retained',goal_complete=False)
            cp=output/'costs.json';write_json(cp,local_costs)
            save(status='native_feedback_and_GP_verified_ready_for_acquisition',phase='awaiting_next_registered_partial_acquisition',
                feedback=feedback,native_data=bind(data),native_GP_reviews=reviews,costs=bind(cp))
            return value
        except Exception as exc:
            import traceback
            (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            save(status='needs_cause_review',error=type(exc).__name__+': '+str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(finish(a.registration,a.output)))
