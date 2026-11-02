"""Reconcile current precision stage without changing scientific acceptance."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,shutil,subprocess,sys,tempfile,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json


def binding(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def stage_label(status):
    label={'precision_native_submitted':'fixed-parameter TRAIN R3 native streams running;1500newpaths; human fit not accepted',
        'precision_sources_and_preflight_in_progress':'fixed-parameter TRAIN R3 input preparation; not submitted or accepted human fit',
        'precision_bank_verified_requires_ownTRAIN_R3_union':'native streams preserved/verified; registered TRAIN R3 comparison pending; not finalR10 or accepted fit',
        'precision_TRAIN_review_requires_independent_metric_audit':'TRAIN R3 review ready; independent raw-count audit pending; not finalR10 or accepted fit',
        'precision_independently_reviewed_K3_full_TRAIN_next':'R3 independently verified; K3 full TRAIN extension preparing; K4 negative preserved; no active native job or accepted fit'}
    return 'Stage3/5: '+label[status]


def compressed_replace(path,value):
    path=Path(path).resolve();workspace=(ROOT.parent/'work').resolve()
    if not path.is_relative_to(workspace):raise ValueError('Continuation outside intended work directory')
    fd,name=tempfile.mkstemp(prefix='precision_',suffix='.tmp',dir=path.parent);os.close(fd);temp=Path(name)
    subprocess.run(['compact.exe','/C','/I','/Q',str(temp)],capture_output=True,check=True,timeout=30)
    if not temp.stat().st_file_attributes&0x800:raise ValueError('Compressed continuation tempfile required')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    deadline=time.monotonic()+1
    while True:
        try:os.replace(temp,path);break
        except PermissionError:
            if time.monotonic()>=deadline:raise
            time.sleep(.05)
    if not path.stat().st_file_attributes&0x800:raise ValueError('Continuation compression lost')


def sync():
    authority=ROOT/'research/HUMAN_FIT_GOAL_20261101.json'
    if authority.exists() and read(authority).get('status')=='paused':
        raise RuntimeError('User-paused Goal: do not change execution state until the user resumes')
    now=datetime.now(timezone.utc).isoformat();local=ROOT.parent/'work/pooled_human_fit_20261101'
    prepared=read(local/'native_precision_build_pointer_01.json');jobs=read(prepared['jobs']);root=Path(prepared['state']).parent
    state=read(prepared['state']) if Path(prepared['state']).exists() else dict(jobs={})
    controller=read(root/'native_controller.json') if (root/'native_controller.json').exists() else None
    finite_path=root/'precision_stage_controller.json'
    finite=read(finite_path) if finite_path.exists() else None
    active=[dict(job=j['job'],account=j['account'],profile=j['profile'],ref=j['kernel_slug'],version=state['jobs'].get(j['job'],{}).get('version_number'),
        status=state['jobs'].get(j['job'],{}).get('status','NOT_SUBMITTED')) for j in jobs['jobs']]
    submitted=all(x['version']==1 for x in active)
    status='precision_native_submitted' if submitted else 'precision_sources_and_preflight_in_progress'
    if controller and controller['status']=='native_bank_verified':status='precision_bank_verified_requires_ownTRAIN_R3_union'
    if finite and finite['status']=='R3_review_ready_requires_independent_metric_audit':status='precision_TRAIN_review_requires_independent_metric_audit'
    seal_path=ROOT/'research/NATIVE_PRECISION_R3_REVIEW_20261103.json'
    completed=seal_path.exists()
    if completed:
        seal=read(seal_path)
        if seal['status']!='verified_K3_larger_TRAIN_supported_K4_negative_preserved':raise ValueError('Unverified R3 seal')
        if not all(j['status']=='COMPLETE' for j in active):raise ValueError('Nonterminal job cannot be called completed')
        status='precision_independently_reviewed_K3_full_TRAIN_next'
    action=('Fixed-parameter source-TRAIN sampling precision is first: preserve and independently verify all six exact versions, then join cachedR1 with actual new reference repeats1/2, three distinct native slots/image. '
        'K3 compares frozen original and existing mean-matched gains; K4 existing mean-matched only. Exactly1500new paths plus750cachedR1, not full coverage or finalR10. '
        'No new parameter point, training, held scoring or observer fitting. Unchanged original full source-block/subject validation,25200observations/endpoints/margins/finalsingleidentity/R10 remain. '
        'Cached35Hz K3 readout is conditional and postponed until precision review, not certified or run. Storage blocker resolved by user and verified; no further storage approval needed. '
        'Completed mean-gain control is closed: K3support2/5,K4support1/5; no unchanged retries/grids or oldcontroller polling.')
    if completed:
        action=('Fixed R3 is independently sealed: all1262published files/1500new paths plus750cachedR1,45metric views and75source-block checks verified. '
            'K3 mean-matched frozen drive-time heads support5/5 pilot contexts; advance one full native ownTRAIN coverage question, including unchanged original full source-block and subject-context gates with preregistered reference fallback. '
            'K4 mean-matched full heads support1/5 and are not promoted: diagnose TRAIN evidence-to-native fidelity using existing data, no unchanged retry or broad grid. '
            'No current native/fitting/controller process. Prepare/independently check new immutable K3 plans, quota, source, CPU-CUDA/replay and storage before submission; no SNN/head retraining. '
            'Matched DT/RT/confidence observers and held comparisons only after original ownTRAIN acceptance/policy frozen. All25200observations/540-720stimuli/originalmargins/5source+5subject/finalsingleidentity/R10 preserved. SchedulerPAUSED.')
    path=ROOT/'research/NATIVE_PRECISION_EXECUTION_20261103.json'
    value=dict(schema='native_precision_execution_v1',status=status,updated_at=now,run_id=jobs['run_id'],scientific_goal_revision=27,
        registration=binding(ROOT/'research/NATIVE_PRECISION_R3_DESIGN_20261103.json'),preparation=binding(root/'preparation.json'),
        jobs_manifest=binding(prepared['jobs']),state_path=prepared['state'],independent_input_preflight=binding(root/'independent_input_preflight_01.json'),
        jobs=active,controller=controller,session_id=None,active_stage=stage_label(status),planned_new_native_paths=1500,cached_R1_paths_reused=750,
        combined_R3_requires_all_exact_streams=True,combined_R3_model_paths=2250,new_model_parameter_points=0,new_fits=0,
        held_human_outcomes_read=False,raw_human_uploaded=False,storage_blocker_resolved=True,free_disk_bytes=shutil.disk_usage(ROOT.anchor).free,
        finite_stage_controller=dict(path=str(finite_path),pid=finite['pid'],status_at_sync=finite['status'],phase_at_sync=finite['phase']) if finite else None,
        recurring_scheduler_status='PAUSED',recurring_scheduler_user_authorized_disable=True,
        prior_GPU_costs=read(ROOT/'research/NATIVE_PRECISION_R3_DESIGN_20261103.json')['prior_GPU_costs'],all_prior_costs_retained=True,
        next_action=action,human_fit_accepted=False,final_R10_confirmation=False,goal_complete=False)
    if completed:value.update(independent_review=binding(seal_path),account_costs=seal['account_costs'],active_controller=None)
    if path.exists():
        previous=read(path);value['session_id']=previous.get('session_id')
    write_json(path,value);ref=binding(path)
    nextorder=['fixed_parameter_actual_native_R3_precision','independent_ownTRAIN_R3_review_and_full_source_gate',
        'conditional_cached_K3_readout_then_small_failure_directed_Wang_block','matched_DT_RT_confidence_ownTRAIN_then_held_review',
        'final_single_identity_full_R10_and_all20_group_delivery']
    if completed:nextorder=['qualified_K3_full_native_ownTRAIN_coverage_and_original_gates','parallel_K4_TRAIN_evidence_native_fidelity_diagnosis',
        'matched_DT_RT_confidence_ownTRAIN_then_held_review','conditional_failure_directed_native_block','final_single_identity_full_R10_and_all20_group_delivery']
    for name in ('HUMAN_BRIDGE_EXECUTION_20261102.json','DRIVE_TIME_BRIDGE_EXECUTION_20261102.json','GOAL_EXECUTION_20261101.json'):
        p=ROOT/'research'/name;x=read(p)
        if 'before_native_precision' not in x:x['before_native_precision']={k:x.get(k) for k in ('status','next_action','current_execution','jobs')}
        x.update(status=status,updated_at=now,active_stage=stage_label(status),next_action=action,current_next_action=action,current_execution=ref,native_precision=ref,
            active_jobs=[r for r in active if r['version']==1 and r['status'] not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED')],
            active_finalization_controller=None if completed else controller or value['finite_stage_controller'],active_fitting_processes=[],storage_blocker_resolved=True,
            finite_stage_controller=value['finite_stage_controller'],recurring_scheduler_status='PAUSED',
            pending_user_input=None,human_fit_accepted=False,goal_complete=False)
        if name=='GOAL_EXECUTION_20261101.json':x.update(run_id=jobs['run_id'],jobs_manifest=binding(prepared['jobs']),state_path=prepared['state'],jobs=active)
        write_json(p,x)
    p=ROOT/'research/HUMAN_FIT_PRIORITY_QUEUE_20261102_v27.json';q=read(p)
    q.update(status=status,updated_at=now,current_action_order=nextorder,current_first_action=ref)
    for item in q['priorities']:
        if item['priority']==3:
            item.update(status='K3_full_TRAIN_extension_K4_fidelity_diagnosis' if completed else 'fixed_parameter_precision_before_more_model_parameters',actions=[action],current_execution=ref)
    write_json(p,q)
    readable=ROOT/'research/HUMAN_FIT_GOAL_FINAL_FA.txt';text=readable.read_text(encoding='utf-8')
    old='اولویت بعد، خوانش محدودِ۳۵Hz از اسپایک‌های ذخیره‌شدهٔ سه‌کلاسه و طراحی افزایش دقت/پوشش با پارامترهای ثابت است؛'
    text=text.replace(old,'اولویت بعد، افزایش دقت نمونه‌گیری با پارامترهای ثابت و سه تکرار واقعی است؛ کنترل محدودِ۳۵Hz سه‌کلاسه تا پس از این بررسی به تعویق می‌افتد؛')
    marker='\nوضعیت جاریِ کنترل دقت نمونه‌گیری — ۳ نوامبر ۲۰۲۶\n'
    if marker in text:text=text.split(marker)[0]
    text+=marker+(('هر شش اجرا تمام و ۱۲۶۲ فایل مستقل بازهش شدند. بررسی مستقل ۲۲۵۰ مسیر R3 و معیارهای TRAIN تأیید شد: سه‌کلاسه با شدت ورودی همتاشده در ۵ از ۵ بخش پایلوت بهتر شد؛ چهارکلاسه تنها در ۱ از ۵ بخش و واجد ارتقا نیست. اولویت بعد، پوشش کامل‌تر سه‌کلاسه و دروازه‌های اصلی TRAIN است؛ چهارکلاسه هم‌زمان از نظر انتقال اطلاعات شواهد به تصمیم عیب‌یابی می‌شود. هنوز هویت نهایی، R10 یا برازش پذیرفته‌شدهٔ انتخاب/زمان/اطمینان نداریم. هیچ اجرای GPU یا برازش محلی فعال نیست.\n' if completed else 'فضای لازم فراهم و مستقل بررسی شد. شش اجرا با همان SNN، اتصال، پارامترهای مدار و خوانش ثابت: چهار اجرای سه‌کلاسه و دو اجرای چهارکلاسه؛ فقط تکرارهای واقعی دوم و سوم با slotهای دقیق مرجع. ۱۵۰۰ مسیر تازه، همراه با ۷۵۰ مسیر ذخیره‌شدهٔ نخست، کنترل R3 را می‌سازند. این کنترل هنوز برازش پذیرفته‌شده، پوشش کامل محرک‌ها یا R10 نهایی نیست. مقایسهٔ TRAIN و دروازه‌های قبلی بدون تغییر؛ کنترل خوانش۳۵Hz پس از نتیجهٔ دقت نمونه‌گیری و فقط در صورت توجیه.\n')
        +'مرحلهٔ اجرایی فعلی: '+status+'\n')
    readable.write_text(text,encoding='utf-8');version=ROOT/'research/HUMAN_FIT_GOAL_20261102_v27_CURRENT_FA.txt';version.write_text(text,encoding='utf-8')
    p=ROOT/'research/HUMAN_FIT_GOAL_20261101.json';g=read(p)
    g.update(status='active',next_action=action,current_next_action=action,updated_at=now,current_stage=3,current_stage_priority_order=nextorder,
        current_stage_priority_order_fa=['کنترل دقت نمونه‌گیری با پارامترهای ثابت، روی شش حساب و فقط TRAIN؛ سه تکرار واقعی با جریان‌های همتا.',
            'بررسی مستقل R3 و سپس پوشش کامل بلوک‌های TRAIN؛ هیچ بلوک ناقص پذیرفته نشود.',
            'خوانش محدود یا پارامتر تازهٔ ونگ فقط پس از نتیجهٔ بالا و با شاهد نیاز.',
            'برازش زمان/اطمینان منصفانه و بررسی کنارگذاشته‌شده فقط برای نامزد واجد شرایط.',
            'هویت نهایی واحد، تمام محرک‌ها با حداقل۱۰تکرار واقعی و بازبرازش گروهی.'],
        native_precision=ref,storage_blocker_resolved=True,current_execution=binding(ROOT/'research/GOAL_EXECUTION_20261101.json'),
        recurring_scheduler_status='PAUSED',finite_stage_controller=value['finite_stage_controller'],
        readable_definition_sha256=sha(readable),readable_current_copy=binding(version))
    if completed:g.update(native_precision_review=binding(seal_path),current_stage_priority_order_fa=[
        'سه‌کلاسه: پوشش کامل‌تر با اتصال و gain همتاشدهٔ ثابت؛ بررسی دروازه‌های اصلی TRAIN منبع و فرد.',
        'چهارکلاسه: عیب‌یابی فقط TRAIN از شواهد تا تصمیم ونگ؛ بدون تکرار تنظیم ردشده.',
        'نامزد واجد شرایط: کالیبراسیون منصفانهٔ زمان و اطمینان و سپس بررسی کنارگذاشته‌شده.',
        'آزادی تازهٔ مدل فقط با شاهد مشخص از محل خطا.',
        'قفل هویت نهایی و تمام محرک‌ها با حداقل۱۰تکرار واقعی؛ سپس بازبرازش همان۲۰نفر.'])
    write_json(p,g)
    p=ROOT.parent/'work/iterative_human_fit/20261031t201300z/continuation.json';c=read(p);v=c['current_pooled_human_fit_goal_20261101']
    if v.get('pending_user_input'):v['resolved_storage_user_input_before_native_precision']=v['pending_user_input']
    v.update(status='active_unachieved',active_stage=stage_label(status),next_action=action,current_next_action=action,pending_user_input=None,updated_at=now,
        native_precision=ref,active_jobs=[r for r in active if r['version']==1 and r['status'] not in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED')],
        current_native_controller=None if completed else controller,active_fitting_processes=[],current_priority_order=nextorder,
        finite_stage_controller=value['finite_stage_controller'],recurring_scheduler_status='PAUSED',
        current_execution=ref,goal_execution=binding(ROOT/'research/GOAL_EXECUTION_20261101.json'),goal_definition=binding(ROOT/'research/HUMAN_FIT_GOAL_20261101.json'),
        storage_blocker_resolved=True,human_fit_accepted=False,goal_complete=False)
    c['updated_at']=now;compressed_replace(p,c)
    return value


if __name__=='__main__':
    r=sync();print(dict(status=r['status'],run_id=r['run_id'],submitted=sum(j['version']==1 for j in r['jobs'])))
