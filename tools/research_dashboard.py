"""Read-only, full-screen project dashboard with explicit provenance and clocks.

Only the existing exact-version reader talks to Kaggle. This viewer never
submits, cancels, resets or trains anything; its keyboard actions only open
the user's own notebook links or local result directories.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlparse
import json,math,os,time,webbrowser
from rich import box
from rich.console import Console,Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.bar import Bar
from rich.columns import Columns
from tools.watch_kaggle_vision import monitor_timezone,safe_message

ACTIVE={'RUNNING','QUEUED'}
COLORS={'RUNNING':'bright_cyan','QUEUED':'yellow','COMPLETE':'green','ERROR':'red','READ_ERROR':'yellow','IDLE':'dim'}
ACCOUNTS=('yasharrs','yasharrshahir','yshahir','thisisyrs')
GOAL36_ACCOUNTS=('yasharrs','yasharrshahir','yshahir','aahm18766','ibrainbytes','barekati77')


def timestamp(value):
    try:
        result=datetime.fromisoformat(str(value).replace('Z','+00:00'))
        return result if result.tzinfo else None
    except (ValueError,TypeError):return None


def age(value,now):
    t=timestamp(value)
    return max(0.,(now-t).total_seconds()) if t is not None and (now-t).total_seconds()>=-1 else None


def duration(seconds):
    try:seconds=float(seconds)
    except (ValueError,TypeError):return '--'
    if not math.isfinite(seconds):return '--'
    seconds=max(0,int(seconds));h,rem=divmod(seconds,3600);m,s=divmod(rem,60)
    return f'{h}h {m:02d}m' if h else f'{m}m {s:02d}s'


def size(value):
    try:value=float(value or 0)
    except (ValueError,TypeError):return '--'
    for unit in ('B','KiB','MiB','GiB'):
        if value<1024 or unit=='GiB':return f'{value:.1f} {unit}'
        value/=1024


def read_json(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError,TypeError):return {}


def managed(path,root):
    try:
        p=Path(path).resolve()
        return p if p.is_relative_to((Path(root).parent/'work').resolve()) else None
    except (ValueError,TypeError,OSError):return None


def reviewed_human_task(reviewed):
    """Normalize display labels without changing scientific report contents."""
    if reviewed.get('status')!='verified' or reviewed.get('task') not in ('3class','4class'):return None
    task=dict(reviewed,promoted=False)
    if reviewed.get('schema')=='reviewed_fixed_r10_pipeline_observers_v1':
        task['aggregate']={key:reviewed['aggregate'][source] for key,source in [('reference','reference'),('selected','candidate')]}
        task['heldout_patterns']={}
        for display,source in [('reference','reference'),('selected','candidate')]:
            rows=reviewed['neural'][source];n=sum(r['n'] for r in rows)
            task['heldout_patterns'][display]=dict(accuracy=sum(r['n']*r['accuracy'] for r in rows)/n)
        images=len(reviewed['source_heldout_predictions']['reference'])//10
        task['display_scope']=f'R10 / {images} noisy images / fixed pipelines'
    elif reviewed.get('schema')=='verified_subset_R10_dwell_human_review_v1':
        task['display_scope']=f"R10 / {reviewed['coverage']['noisy_images']} noisy images / fixed connector, nested readout"
    else:task['display_scope']='R1 / 10 sources per class / nested model selection'
    a=task['aggregate'];task['relative_total_error_increase']=a['selected']['total']/a['reference']['total']-1
    return task


def attach_context(value,root):
    """Read small local indexes; do not hash multi-GB payloads every refresh."""
    from tools.watch_research import goal32_job,goal33_job
    is_ax=any(goal33_job(r.get('job_spec',{})) for r in value.get('rows',[]))
    if is_ax or any(goal32_job(r.get('job_spec',{})) for r in value.get('rows',[])):
        # Goal32 owns a new full-coverage R1 study. Do not load a large historical
        # continuation or use an old405-image pilot as this stage's focus/result.
        current=[r for r in value['rows'] if (goal33_job if is_ax else goal32_job)(r.get('job_spec',{}))]
        focus=current[-1]['job_spec']['run_id'];result=dict(value)
        context=dict(focus_run_id=focus,fit_report={},fit_report_kind='Goal33_Ax' if is_ax else 'Goal32_pending',
            report_is_previous_stage=True,result_directory=None,backup_directory=None,
            history=[],research_stage=dict(name='Goal33 Ax/BoTorch actual native R1 fitting' if is_ax else 'Goal32 source_0 actual native R1 / ownTRAIN objective',
                visual_status='complete_verified',human_goal_complete=False))
        for row in current:
            context['history'].append(dict(account=row['account'],ref=row['job_spec']['kernel_slug'],
                version=row.get('version'),status=row.get('status')))
            folder=managed(row.get('state_directory'),root)
            if not folder:continue
            context['backup_directory']=str(folder)
            inv=read_json(folder/'artifact_inventory'/(row.get('job','')+'.json'))
            if inv.get('ref')!=row['job_spec']['kernel_slug'] or inv.get('version_number')!=row.get('version'):continue
            row['artifact_details']=dict(bytes=inv.get('downloaded_bytes',0),
                verified_files=sum(f.get('backup_status') in ('downloaded','verified') for f in inv.get('files',[])),
                log_retained=bool(inv.get('live_log_backup',{}).get('manifest_path')),
                errors=[safe_message(str(e)) for e in inv.get('errors',[])][:2],
                categories=artifact_categories(inv.get('files',[])))
        result['context']=context
        return result
    if any(any(r.get('job_spec',{}).get(flag) for flag in ('current_Wang_BO_initial_v29','current_Wang_BO_adaptive_v29','current_rank1_native_residual_v29','current_rank1_native_step_v29','current_background_variance_v29','current_native_critic_Wang_GP_v29','current_incumbent_Wang_transfer_v29','current_native_aware_coupling_v29','current_Wang_time_scale_v29','current_NMDA_charge_v29','current_NMDA_area_image_v29','current_NMDA_train_confirmation_v29')) for r in value.get('rows',[])):
        from tools.wang_bo_dashboard import attach
        return attach(value,root,artifact_categories)
    from tools.watch_research import submitted
    value=dict(value);continuation=read_json(Path(root).parent/'work/iterative_human_fit'/value['round_id']/'continuation.json')
    entries=[e for e in submitted(root) if e['round_id'] in value.get('related_rounds',[value['round_id']])]
    focus=max(entries,key=lambda e:e['stamp'])['job'].get('run_id',entries[-1]['state_path'].parent.name) if entries else None
    history=[dict(account=e['job']['account'],ref=e['job']['kernel_slug'],version=e['saved']['version_number'],
        status=e['saved'].get('status','UNKNOWN'),submitted_at=e['stamp']) for e in sorted(entries,key=lambda e:e['stamp'],reverse=True)[:16]]
    fits=continuation.get('readout_revision',{});report_path=managed(fits.get('complete_comparison'),root)
    report=read_json(report_path) if report_path else {}
    report_kind='readout'
    current_path=managed(continuation.get('controlled_coupling',{}).get('complete_comparison'),root)
    current=read_json(current_path) if current_path else {}
    if current.get('status')=='complete_verified':report_path,report,report_kind=current_path,current,'coupling'
    causal=continuation.get('causal_native_comparison',{})
    causal_path=managed(causal.get('complete_comparison'),root)
    causal_report=read_json(causal_path) if causal_path else {}
    causal_reviewed=causal_report.get('status')=='complete_verified'
    if causal_reviewed:report_path,report,report_kind=causal_path,causal_report,'coupling'
    # Each task may have a newer independently reviewed physical experiment.
    # Keep its scope visible; do not label these as results of a running R10 job.
    report=dict(report,tasks=dict(report.get('tasks',{})))
    for key in ('targeted_intrinsic','balanced_memory_followup','background_readout_reselection',
                'memory_timing_human_fit','fixed_R10_observer_recalibration','subset_sustained_readout'):
        section=continuation.get(key,{});path=managed(section.get('human_review'),root)
        reviewed=read_json(path) if path else {}
        task=reviewed_human_task(reviewed)
        if task:
            report['tasks'][reviewed['task']]=task;report_kind='coupling';report_path=path
    context=dict(focus_run_id=focus,history=history,fit_report=report,fit_report_kind=report_kind,
        result_directory=str(report_path.parent) if report_path else None,backup_directory=None)
    context['report_is_previous_stage']=bool(causal_reviewed and focus not in causal.get('run_ids',[]))
    followup=continuation.get('visual_evidence_followup',{})
    folder=managed(followup.get('path'),root)
    preparation=read_json(folder/'evidence_bank/preparation.json') if folder else {}
    context['research_stage']=dict(name=continuation.get('active_stage',''),
        visual_status=followup.get('status'),evidence_status=preparation.get('status'),
        human_goal_complete=continuation.get('goal_complete') is True)
    confidence={}
    for section,schema in [('timed_confidence_followup','verified_nested_timed_confidence_review_v1'),
                           ('incoming_confidence_followup','verified_nested_incoming_confidence_review_v1')]:
        for task,path in continuation.get(section,{}).get('reviews',{}).items():
            path=managed(path,root);record=read_json(path) if path else {}
            if record.get('schema')==schema and record.get('status')=='verified' and record.get('task')==task:
                confidence[task]=record['aggregate']
    context['confidence_only_followup']=confidence
    for row in value['rows']:
        if report_kind=='coupling' and row.get('job_spec',{}).get('run_id')==continuation.get('controlled_coupling',{}).get('run_id'):
            row['human_comparison_stage']='reviewed_not_promoted'
        if causal_reviewed and row.get('job_spec',{}).get('run_id') in causal.get('run_ids',[]):
            row['human_comparison_stage']='reviewed_not_promoted'
        folder=managed(row.get('state_directory'),root)
        if not folder:continue
        inventory=read_json(folder/'artifact_inventory'/(row.get('job','')+'.json'))
        if inventory.get('ref')!=row.get('job_spec',{}).get('kernel_slug') or inventory.get('version_number')!=row.get('version'):continue
        verified=sum(f.get('backup_status') in ('downloaded','verified') for f in inventory.get('files',[]))
        row['artifact_details']=dict(bytes=inventory.get('downloaded_bytes',sum(f.get('downloaded_bytes',0) for f in inventory.get('files',[]))),
            verified_files=verified,log_retained=bool(inventory.get('live_log_backup',{}).get('manifest_path')),
            errors=[safe_message(str(e)) for e in inventory.get('errors',[])][:2],
            categories=artifact_categories(inventory.get('files',[])))
        found=[]
        for proof_folder in ('paired_verified_01','verified_native_absolute','verified_native','verified_memory','verified_intrinsic','verified_causal','verified'):
            proof=read_json(folder/proof_folder/'comparison.json')
            matches=[e for e in proof.get('jobs',[]) if e.get('ref')==row['job_spec']['kernel_slug'] and e.get('version')==row.get('version')]
            if matches:
                if not found:found=matches
                if proof.get('status')=='verified' and len(matches)==1 and matches[0].get('status')=='verified':found=matches;break
        row['native_validation']=found[0] if len(found)==1 else {}
        if row['job_spec'].get('run_id')==focus:context['backup_directory']=str(folder)
    value['context']=context
    return value


def artifact_categories(files):
    """Summarize published files; never imply a missing checkpoint was trained."""
    counts={}
    for item in files:
        name=str(item.get('name','')).lower()
        kind=('Weights / models' if name.endswith(('.net','.pth','.pt','.joblib','.pkl')) or
              ('model' in name and name.endswith('.npz')) else
              'Activity / features' if name.endswith(('.npz','.npy','.bin')) else
              'Figures' if name.endswith(('.png','.svg','.gif','.jpg','.pdf')) else
              'Reports / tables' if name.endswith(('.json','.csv','.md','.html','.zip')) else 'Logs / other')
        counts[kind]=counts.get(kind,0)+1
    return counts


def account_rows(value):
    """Stable account order, including completed and historical failed runs."""
    rows=[]
    scope={r['account'] for r in value['rows'] if r.get('job_spec',{}).get('current_goal32_six_intrinsic') is True
           or r.get('job_spec',{}).get('current_six_intrinsic') is True}
    roster=ACCOUNTS
    if value.get('goal36'):
        roster=GOAL36_ACCOUNTS
        scope=set(roster)|{r['account'] for r in value['rows'] if r.get('goal36_lane') or r.get('status') in ACTIVE}
    names=((*[a for a in roster if a in scope],*sorted(scope-set(roster))) if scope else
           (*roster,*sorted(({r['account'] for r in value['rows']}|set(value.get('account_quotas',{})))-set(roster))))
    for account in names:
        candidates=[r for r in value['rows'] if r.get('account')==account]
        row=next((r for r in candidates if r.get('status') in ACTIVE),candidates[0] if candidates else None)
        rows.append(row or dict(account=account,status='IDLE',job_spec={},url='',version=None))
    return rows


def goal36_queue_label(row,now):
    queue=row.get('goal36_queue_age')
    if row.get('status')!='QUEUED' or not queue:
        return ''
    elapsed=duration(queue['seconds'])
    since=age(queue['checked_at'],now)
    return 'In queue '+elapsed+(' at last check' if since is not None and since>120 else '')


def goal36_smoke_phase(row):
    if row.get('goal36_lane')!='smoke':return ''
    status=row.get('status')
    last={'fixture':'protected CPU/CUDA fixture started',
          'compile':'full Wang compilation started',
          'baseline':'baseline replay started',
          'parent':'fixed-parent replay started',
          'worker_complete':'worker reported completion'}.get(row.get('goal36_smoke_worker_phase'))
    if status=='ERROR':
        return 'Smoke failed'+(' · last log: '+last if last else ' · check preserved logs')
    if status=='COMPLETE' and row.get('goal36_smoke_review_verified') is True:
        return 'Independent CUDA smoke verified'
    if status=='COMPLETE' or status=='RUNNING' and row.get('goal36_smoke_worker_phase')=='worker_complete':
        return 'Worker ended · independent review pending'
    if status=='RUNNING':
        return 'Last log: '+last if last else 'Waiting for a smoke worker milestone'
    return ''


def goal36_runtime_note(details,now):
    parts=[]
    sources=details.get('private_sources')
    if sources:
        parts.append(f"Private sources staged {sources['ready']}/{sources['total']}")
    waiter=details.get('waiter')
    if waiter:
        status=waiter['status']
        phase={'waiting_for_exact_dependency_reviews':'waiting for independent reviews',
               'executing_once':'gated dispatch started',
               'execution_returned':'dispatch ended',
               'dependency_or_gate_blocked':'dependency or gate blocked',
               'execution_needs_reconciliation':'dispatch needs reconciliation',
               'wait_window_elapsed':'wait window ended'}.get(status,status.replace('_',' '))
        elapsed=age(waiter.get('updated_at'),now)
        detail=f'Joint waiter: {phase}'
        if elapsed is not None:
            detail+=' · '+duration(elapsed)+' since update'
        parts.append(detail)
    return '\n'.join(parts)


def overview_panel(value,now,width,height=42):
    compact=width<110 or len(account_rows(value))>4 and height<50
    table=Table(box=box.SIMPLE_HEAVY,expand=True,padding=(0,1))
    headings=('Account','State / batches','GPU / quota left','Backup') if compact else ('Account / last notebook','Kaggle / progress','GPU measurement / quota left','Saved outputs')
    for index,label in enumerate(headings):
        table.add_column(label,ratio=(3,3,2,2)[index] if compact else (3 if index==0 else 2),overflow='fold')
    prepared_pilots={r['account'] for r in value['rows'] if r.get('goal36_lane')=='matched'
                     and r.get('status')=='PREPARED_NOT_SUBMITTED'}
    for number,row in enumerate(account_rows(value),1):
        status=row.get('status','UNKNOWN');spec=row.get('job_spec',{})
        ref=spec.get('kernel_slug','');name=ref.split('/',1)[-1]
        title=Text(f'[{number}] '+row['account'],style='bold bright_cyan')
        if safe_url(row.get('url')):title.stylize('link '+row['url'])
        paired=spec.get('family')=='paired_sg_stdp'
        subtitle=(name or 'No submitted notebook') if width>=110 else ('SG / class-STDP pilot' if paired else
            str(spec['n_choices'])+' choices' if spec.get('n_choices') else 'CPU audit' if not spec.get('gpu_required',True) else 'Last notebook' if name else 'No notebook')
        if row.get('goal36_lane') and width<110:
            subtitle={'smoke':'CUDA smoke','matched':'Matched pilot','joint':'Joint pilot'}[row['goal36_lane']]
        if len(subtitle)>43:subtitle=subtitle[:40]+'...'
        title.append('\n'+subtitle,style='dim')
        if row.get('version'):title.append(f" / v{row['version']}",style='dim')
        prepared=row.get('goal36_lane') and status=='PREPARED_NOT_SUBMITTED'
        label=Text('Not submitted' if prepared else status,style='yellow' if prepared else COLORS.get(status,'white'))
        if row.get('goal36_lane')=='smoke' and row['account'] in prepared_pilots:
            label.append('\nMatched pilot prepared',style='dim')
        queued=goal36_queue_label(row,now)
        if queued:label.append('\n'+queued,style='dim')
        smoke_phase=goal36_smoke_phase(row)
        if smoke_phase:label.append('\n'+smoke_phase,style='red' if status=='ERROR' else 'dim')
        if 'Ax_trial_index' in row:
            label.append(f"\nAx trial {row['Ax_trial_index']} / "+('BO' if 'qLogNEI' in row.get('Ax_method','') else 'explore'),style='bright_cyan')
        if not compact and status in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):
            label.append('\nEnded; no active run',style='dim')
        elif status=='READ_ERROR':label.append('\nStatus unknown' if compact else '\nCurrent status unknown',style='yellow')
        p=progress(row)
        if p:
            unit=p.get('unit','batches')
            label.append(f"\n{p['done']}/{p['total']} "+('verified' if compact and p['source']=='verified_raw' else unit if compact else f"{unit} ({p['percent']:.0f}%)"),style='dim')
        training=row.get('paired_training',{})
        if paired:
            label.append('\nSG / class-STDP',style='dim')
            if training:
                label.append(f" | epoch {training['epoch']}/{training['max_epochs']}",style='dim')
        samples=gpu_rows(row,now);live=[x for x in samples if x['fresh']]
        gpu=Text()
        if status=='IDLE':gpu.append('No active job',style='dim')
        elif not spec.get('gpu_required',True):gpu.append('CPU only' if compact else 'CPU notebook',style='dim')
        elif live:
            for item in live:
                d=item['device'];pct=d.get('utilization_percent')
                gpu.append(f"GPU{d.get('index','?')} {pct if pct is not None else '?'}% LIVE\n",style='green')
                if not compact:gpu.append(size(d.get('memory_used_bytes'))+' VRAM\n',style='dim')
        elif samples:
            gpu.append('Not live\n' if compact else 'Historical sample only\n',style='dim')
            gpu.append(('Last ' if compact else '')+duration(samples[-1]['age'])+('' if compact else ' ago; not live'),style='yellow')
        else:gpu.append('No sample' if compact else 'No utilization sample',style='dim')
        if not compact and status in ('COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):gpu.append('\nWorker ended',style='dim')
        quota=value.get('account_quotas',{}).get(row['account'],{})
        remaining=quota.get('remaining_hours');measured_age=age(quota.get('checked_at'),now)
        prefix='' if gpu.plain.endswith('\n') else '\n'
        if remaining is not None and measured_age is not None:
            current=quota.get('status')=='available' and measured_age<=180
            gpu.append(prefix+('' if compact else 'Quota ')+f"{remaining:.2f}h left"+('' if current else ' (stale)'),style='bright_cyan' if current else 'yellow')
            if not compact:gpu.append(' / checked '+duration(measured_age)+' ago',style='dim')
        elif 'account_quotas' in value:gpu.append(prefix+('Quota: unavailable' if quota.get('status')=='unavailable' else 'Quota: checking'),style='dim')
        backup=row.get('backup',{});total=backup.get('available_files',0);done=backup.get('downloaded_files',0)
        saved=Text(f'{done}/{total}'+('' if compact else ' files') if total else 'Not published yet' if status in ACTIVE else 'No inventory',
            style='green' if total and backup.get('backup_complete') else 'yellow')
        if total:saved.append('\n'+size(row.get('artifact_details',{}).get('bytes')),style='dim')
        if not compact and p and p['source']=='verified_raw':saved.append('\nNative activity verified',style='green')
        table.add_row(title,label,gpu,saved)
    stage=value.get('context',{}).get('research_stage',{})
    active=sum(r.get('status') in ACTIVE for r in value['rows'])
    unknown=sum(r.get('status')=='READ_ERROR' for r in value['rows'])
    message=(f'{active} tracked notebook(s) active.' if active else 'No tracked notebook is currently running.' if not unknown else
             'Live status could not be read for every account; activity is unconfirmed.')
    note=Text(message,style='bold bright_cyan' if active else 'bold yellow')
    causal_submitted=any(r.get('job_spec',{}).get('controlled_coupling_design')=='causal_train_v1' and r.get('version') for r in value['rows'])
    if value.get('goal36'):
        note.append('\n'+value['active_goal_stage'],style='white')
        details=goal36_runtime_note(value.get('goal36_details',{}),now)
        if details:note.append('\n'+details,style='dim')
    elif stage.get('evidence_status')=='prepared_not_submitted' and not causal_submitted:
        note.append('\nNext connector: NOT SUBMITTED.' if compact else '\nNext connector evidence: prepared locally; NOT SUBMITTED to Kaggle.',style='yellow')
    elif stage.get('name'):
        note.append('\nProject stage: '+stage['name'].replace('_',' '),style='white')
    if stage.get('visual_status')=='complete_verified':
        note.append('\nTRAIN connector review complete.' if compact else '\nTRAIN connector review complete. This is separate from Wang simulation and human fitting.',style='dim')
    body=[table,note]
    if value.get('goal33'):
        ax=value['goal33'];host=ax.get('host',{})
        body.append(Text('Ax host (saved): '+str(host.get('phase','awaiting host record')).replace('_',' ')+' | '+str(host.get('status','unknown')),style='cyan'))
        stats=[]
        for task,s in ax.get('statistics',{}).items():
            best='--' if s['best_feasible_J'] is None else f"{s['best_feasible_J']:.4f}"
            stats.append(f"{task}: {s['observations']} measured, best feasible J={best}, {len(s['pending_trials'])} pending")
        body.append(Text('TRAIN observations: '+'; '.join(stats)+' | NOT accepted human fit',style='yellow'))
    if not compact and height>=46:
        pipeline=Table(box=box.SIMPLE,expand=True,padding=(0,1))
        for heading in ('Research step','Status','Meaning'):pipeline.add_column(heading)
        has_paired=any(r.get('job_spec',{}).get('family')=='paired_sg_stdp' for r in value['rows'])
        has_cache=any(r.get('job_spec',{}).get('family')=='paired_learning_cache' for r in value['rows'])
        pipeline.add_row('1. SNN / Conv1-3','Conv3 pilot' if has_paired else 'Frozen',
            'Paired SG / class-modulated STDP trains Conv3; Conv1/2 stay fixed.' if has_paired else 'Saved vision weights are reused; no new SNN training.')
        visual_label='New cache pending' if has_cache and active else 'Verified' if stage.get('visual_status')=='complete_verified' else 'See CPU records'
        pipeline.add_row('2. Connector / TRAIN',visual_label,'Visual evidence review; separate from human-fit results.')
        wang_active=any(r.get('status') in ACTIVE and r.get('job_spec',{}).get('native_plan') for r in value['rows']) if has_paired or has_cache else active
        pipeline.add_row('3. Wang simulation','ACTIVE' if wang_active else 'Awaiting next submission' if stage.get('evidence_status')=='prepared_not_submitted' and not causal_submitted else 'See exact versions above','Full spiking circuits; progress and GPU use come from worker logs.')
        pipeline.add_row('4. Human fit','Not accepted' if not stage.get('human_goal_complete') else 'See reviewed report','Last verified comparison below; it is not a score for an unrun model.')
        body.append(pipeline)
    if 'account_quotas' in value:body.append(Text('Quota left = account-wide Kaggle GPU allowance; separate from live utilization and project time limits.',style='dim'))
    count=len(account_rows(value));label='FOUR' if count==4 else str(count)
    scope='prepared / exact-version status' if any(r.get('status')=='PREPARED_NOT_SUBMITTED' for r in value['rows']) else 'exact submitted versions'
    return Panel(Group(*body),title=f'ALL {label} ACCOUNTS / {scope}',border_style='cyan',padding=(0,1))


def artifacts_panel(value,height):
    table=Table(box=box.SIMPLE,expand=True)
    for label in ('Account','Published / saved','Contents','Local verification'):table.add_column(label,overflow='fold')
    for row in account_rows(value):
        b=row.get('backup',{});d=row.get('artifact_details',{});n=b.get('available_files',0)
        categories='\n'.join(f'{kind}: {count}' for kind,count in d.get('categories',{}).items())
        table.add_row(row['account'],f"{b.get('downloaded_files',0)}/{n} files\n{size(d.get('bytes'))}" if n else 'Awaiting publication',
            categories or 'No inventory available',Text('Backup complete' if b.get('backup_complete') else 'Backup pending',
            style='green' if b.get('backup_complete') else 'yellow'))
    paired=any(r.get('job_spec',{}).get('family')=='paired_sg_stdp' for r in value['rows'])
    cache=any(r.get('job_spec',{}).get('family')=='paired_learning_cache' for r in value['rows'])
    note=('SG / class-STDP pilot trains Conv3 only; Wang notebooks reuse frozen SNN checkpoints.' if paired else
        'Four separately pinned SNN checkpoints are frozen inputs; no training or Wang simulation.' if cache else
        'Frozen SNN checkpoints are inputs; these Wang runs do not retrain convolution weights.')
    return Panel(Group(table,Text('Published files only. B opens the latest backup folder; F opens reviewed results.\n'+note,style='dim')),
        title='OUTPUTS / downloaded inventories',border_style='green')


def current_rows(value):
    focus=value.get('context',{}).get('focus_run_id')
    return [r for r in value['rows'] if r.get('status') in ACTIVE or r.get('goal36_lane') or
            focus is not None and r.get('job_spec',{}).get('run_id')==focus]


def progress(row):
    plan=row.get('job_spec',{}).get('native_plan',{});batches=plan.get('batches',[]);p=row.get('progress',{})
    total=len(batches) or p.get('batches_total');done=p.get('batches_done')
    planned=sum(sum(item is not None for item in b.get('items',[])) for b in batches)
    proof=row.get('native_validation',{});spec=row.get('job_spec',{})
    if spec.get('family')=='paired_learning_cache':
        done,total=p.get('done'),p.get('total')
        if (type(row.get('version')) is int and row['version']==1 and spec.get('expected_rows')==7380
                and total==7380 and type(done) is int and 0<=done<=total):
            return dict(done=done,total=total,paths=done,planned_paths=total,percent=100*done/total,
                source='four_case_cache_worker_log',unit='image rows')
        return None
    if spec.get('family')=='paired_sg_stdp':
        if type(row.get('version')) is not int or row['version']!=1:return None
        paired=row.get('paired_training',{})
        done,total=paired.get('matched_completed_pairs'),paired.get('total_pairs')
        if type(done) is int and type(total) is int and total>0 and 0<=done<=total:
            return dict(done=done,total=total,paths=done,planned_paths=total,percent=100*done/total,
                source='paired_worker_log',unit='pairs')
        return None
    if (batches and proof.get('status')=='verified' and proof.get('errors')==[] and
        proof.get('ref')==spec.get('kernel_slug') and proof.get('version')==row.get('version') and
        proof.get('verified_batches')==len(batches) and proof.get('native_trials')==planned):
        return dict(done=len(batches),total=len(batches),paths=planned,planned_paths=planned,percent=100.,source='verified_raw')
    if type(total) is not int or total<1 or type(done) is not int or not 0<=done<=total:return None
    if p.get('batches_total',total)!=total:return None
    paths=sum(sum(item is not None for item in b.get('items',[])) for b in batches[:done])
    return dict(done=done,total=total,paths=paths,planned_paths=planned,percent=100*done/total,source='worker_log')


def eta(row):
    """Estimate only from advancing batch reports, excluding compile/setup."""
    samples={}
    for p in row.get('progress_history',[]):
        t=timestamp(p.get('measured_at'));n=p.get('batches_done');total=p.get('batches_total')
        if t and type(n) is int and type(total) is int and total>0 and 0<=n<=total:
            samples[n]=max(samples.get(n,t),t)
    pairs=sorted(samples.items());slopes=[]
    for (a,ta),(b,tb) in zip(pairs,pairs[1:]):
        if b>a and tb>ta:slopes.append((tb-ta).total_seconds()/(b-a))
    p=progress(row)
    if p is None or len(slopes)<2 or row.get('status')!='RUNNING':return None
    slopes=sorted(slopes[-6:]);median=slopes[len(slopes)//2]
    return max(0,p['total']-p['done'])*median


def background_failure(row):
    spec=row.get('job_spec',{});plan=spec.get('native_plan',{});proof=row.get('native_validation',{})
    if (plan.get('stage') not in ('robust_subset_repeated','robust_full_repeated') or proof.get('status')!='verified'
            or proof.get('ref')!=spec.get('kernel_slug') or proof.get('version')!=row.get('version')):return None
    candidates=plan.get('candidates',[]);readout=spec.get('decision_readout',{})
    if len(candidates)!=1 or 'threshold_hz' not in readout:return None
    name=candidates[0]['id'];h=str(float(readout['threshold_hz']))
    if proof.get('threshold_eligibility',{}).get(name,{}).get(h) is not False:return None
    n=proof.get('background_crossings',{}).get(name,{}).get(h,'?')
    return f'Background control FAILED: {n}/20 decisions; allowed1/20'


def phase(row):
    status=row.get('status','UNKNOWN');p=progress(row);name=row.get('progress',{}).get('phase','')
    smoke_phase=goal36_smoke_phase(row)
    if smoke_phase:return smoke_phase
    if status in ('PREPARED_NOT_SUBMITTED','NOT_SUBMITTED'):
        return 'Prepared locally; not submitted to Kaggle'
    if status=='COMPLETE':
        if row.get('job_spec',{}).get('family')=='paired_sg_stdp':return 'Training execution ended; validate paired coverage and nominated weights'
        if row.get('job_spec',{}).get('family')=='paired_learning_cache':return 'Frozen extraction ended; verify all four cases and original TEST reproduction'
        if background_failure(row):return 'Background control failed; human fit ineligible'
        if p and p['source']=='verified_raw':return 'Native verified; human comparison reviewed' if row.get('human_comparison_stage')=='reviewed_not_promoted' else 'Native coverage verified; human fit pending'
        return 'Execution ended; validate coverage'
    if status=='ERROR':
        return row.get('stage_line') if row.get('stage_line') and row['stage_line']!='Waiting for progress logs' else 'Kaggle run failed; inspect preserved log'
    if status=='QUEUED':return 'Waiting for a Kaggle worker'
    if status=='READ_ERROR':return 'Connection read failed; last data retained'
    if row.get('job_spec',{}).get('family')=='paired_sg_stdp':
        if name=='paired_conv3_training':return 'Training paired Conv3 arms; lower layers fixed'
        if name=='training_diagnostic':return 'Validating checkpoints on held-out visual TRAIN'
    if p and p['done']==p['total']:return 'Saving / publishing results'
    if name in ('intrinsic_search','background_control','rotating_control'):return 'Simulating full Wang circuits'
    return {'gpu_validation':'Checking CPU / CUDA agreement','compiling':'Compiling CUDA kernels',
            'training':'Training vision','starting':'Starting worker','complete':'Saving / publishing results'}.get(name,name.replace('_',' ').capitalize() or 'Waiting for worker progress')


def safe_url(url):
    p=urlparse(url or '')
    return p.scheme=='https' and p.netloc=='www.kaggle.com' and p.path.startswith('/code/') and not any(ord(c)<32 for c in url)


def gpu_rows(row,now):
    sample=row.get('gpu') or {};spec=row.get('job_spec',{})
    # Independently bind every displayed sample to this exact notebook/version.
    if (sample.get('ref')!=spec.get('kernel_slug') or type(sample.get('version_number')) is not int
            or type(row.get('version')) is not int or sample['version_number']!=row['version']):return []
    if spec.get('family')=='paired_sg_stdp' and row['version']!=1:return []
    elapsed=age(sample.get('measured_at'),now);fresh=row.get('status')=='RUNNING' and elapsed is not None and elapsed<=90
    return [dict(device=d,age=elapsed,fresh=fresh) for d in sample.get('gpus',[])]


def card(row,now,width,height=36):
    spec=row.get('job_spec',{});tasks=spec.get('tasks',[])
    k=spec.get('n_choices',int(tasks[0][0]) if tasks in (['3class'],['4class']) else '?')
    paired=spec.get('family')=='paired_sg_stdp';training=row.get('paired_training',{})
    if paired and (type(row.get('version')) is not int or row['version']!=1):training={}
    status=row.get('status','UNKNOWN');p=progress(row)
    table=Table.grid(expand=True);table.add_column(ratio=1)
    prepared=row.get('goal36_lane') and status=='PREPARED_NOT_SUBMITTED'
    status_line=Text('Not submitted' if prepared else f'Kaggle {status}',style='yellow' if prepared else COLORS.get(status,'white'))
    if not prepared:status_line.append(f"  |  v{row.get('version','?')}",style='dim')
    queued=goal36_queue_label(row,now)
    if queued:status_line.append('  |  '+queued,style='dim')
    table.add_row(status_line);table.add_row(Text(phase(row),style='bold'))
    failure=row.get('failure_message') or row.get('error') or row.get('log_error')
    if failure and status in ('ERROR','READ_ERROR'):table.add_row(Text(safe_message(str(failure))[:160],style='red' if status=='ERROR' else 'yellow'))
    if p:
        line=Table.grid(expand=True);line.add_column(ratio=1);line.add_column(justify='right')
        line.add_row(Bar(p['total'],0,p['done'],color='green' if p['source']=='verified_raw' else 'cyan',bgcolor='grey23'),Text(f" {p['done']}/{p['total']}  {p['percent']:.0f}%"))
        count_label='Last reported matched input pairs' if paired else 'Worker-reported image rows across four frozen cases' if spec.get('family')=='paired_learning_cache' else 'Raw verified trials' if p['source']=='verified_raw' else 'Last batch log; trials' if status=='COMPLETE' else 'Worker-reported trials'
        table.add_row(line);table.add_row(Text(f"{count_label}: {p['paths']}/{p['planned_paths']}",style='dim'))
    else:table.add_row(Text('Paired updates not yet reported' if paired else 'Batch progress not yet reported',style='yellow'))
    plan=spec.get('native_plan',{});condition=str(row.get('progress',{}).get('condition','')).split('/')[0]
    selected=next((c for c in plan.get('candidates',[]) if c.get('id')==condition),None)
    if selected:
        batch_setting=next((b.get('setting',{}) for b in plan.get('batches',[]) if b.get('setting',{}).get('id')==condition),{})
        selected=dict(selected,**batch_setting)
        name=selected.get('evidence_case','').replace('reference-global-temporal','Global / temporal').replace('regional-shared','Regional / shared').replace('regional-temporal','Regional / temporal')
        table.add_row(Text(f"{name} | gain {selected.get('gain','--')} | {selected.get('window_ms','--')} ms",style='bright_white'))
    elif paired:
        table.add_row(Text('Conv1/2 fixed | saved physical thresholds | SG teacher is diagnostic only',style='dim'))
        if training:
            table.add_row(Text(f"Epoch {training['epoch']}/{training['max_epochs']}: {training['epoch_done']}/{training['epoch_total']} paired presentations",style='white'))
            for arm,label in [('sg','SG'),('stdp','Class-modulated STDP')]:
                a=training['arms'][arm];metrics=a.get('last_metrics',{})
                line=f"{label}: {a['completed_presentations']} presentations | {a['updates']} updates | {a['silence']} silent"
                if arm=='sg' and isinstance(metrics.get('conv3_gradient_norm_before_clip'),(int,float)):
                    line+=f" | last Conv3 gradient {metrics['conv3_gradient_norm_before_clip']:.3g}"
                table.add_row(Text(line,style='dim'))
    elif spec.get('family')=='paired_learning_cache':
        table.add_row(Text('Initial / physical / SG / class-STDP | shared Conv1/2 | two GPU source shards',style='dim'))
        table.add_row(Text('Frozen feature extraction only; independent pixel/geometry/identity review follows.',style='dim'))
    else:
        table.add_row(Text(f"{len(plan.get('candidates',[]))} conditions | frozen SNN + full Wang",style='dim'))
        if spec.get('stage')=='research_paired_learning_wang':
            table.add_row(Text('Two physical GPU workers; CPU/CUDA and serial/concurrent replay must pass before batches.',style='dim'))
    devices=gpu_rows(row,now)
    if not spec.get('gpu_required',True):table.add_row(Text('CPU-only notebook; no GPU requested',style='dim'));devices=[]
    elif not devices:table.add_row(Text('GPU use: no exact-version measurement',style='yellow'))
    for item in devices:
        d=item['device'];fresh=item['fresh'];pct=d.get('utilization_percent');label='LIVE' if fresh else 'LAST'
        value='?' if pct is None else f'{pct:g}%'
        measured='unknown age' if item['age'] is None else duration(item['age'])+' ago'
        table.add_row(Text(f"GPU{d.get('index','?')} {d.get('name','')}  {value}  {size(d.get('memory_used_bytes'))}  {label} {measured}",style='green' if fresh and pct else 'white' if fresh else 'yellow'))
    report=row.get('progress',{});remaining=report.get('remaining_work_seconds',report.get('remaining_seconds'))
    estimate=eta(row)
    from tools.watch_research import goal33_job
    timer_label=('Kaggle platform limit remaining: ' if goal33_job(spec) else 'Kaggle session time left: ' if spec.get('time_limit_origin')=='kaggle_platform' else
                 'Last reported work budget: ' if paired else 'Work budget left: ')
    line=timer_label+duration(remaining)
    if estimate is not None:line+=f" | ETA ~{duration(estimate)}"
    if prepared:line='Worker starts after submission'
    elif status not in ACTIVE:line='Last work time: '+duration(report.get('elapsed_seconds'))+' | run ended'
    table.add_row(Text(line,style='dim'))
    old=age(report.get('measured_at'),now)
    if old is not None and status in ACTIVE:table.add_row(Text('Worker event: '+duration(old)+' ago'+(' | progress unverified' if old>300 and status=='RUNNING' else ''),style='yellow' if old>300 and status=='RUNNING' else 'dim'))
    backup=row.get('backup',{});available=backup.get('available_files',0);downloaded=backup.get('downloaded_files',0);details=row.get('artifact_details',{})
    if prepared:preservation='Outputs: no submitted version'
    elif not available:preservation='Outputs: awaiting Kaggle publication'
    else:preservation=f"Backup: {downloaded}/{available} files | {size(details.get('bytes'))}"
    table.add_row(Text(preservation,style='green' if available and backup.get('backup_complete') else 'yellow'))
    if details.get('errors'):table.add_row(Text(details['errors'][0][:130],style='yellow'))
    validation=row.get('native_validation',{})
    if validation.get('status')=='verified':table.add_row(Text(f"Raw coverage VERIFIED: {validation.get('native_trials','?')} native paths",style='green'))
    elif status=='COMPLETE':table.add_row(Text('Scientific validation: pending',style='yellow'))
    if background_failure(row):table.add_row(Text(background_failure(row),style='bold red'))
    if details.get('log_retained'):table.add_row(Text('Exact-version live log retained locally',style='dim'))
    if height>=42 and plan.get('candidates'):
        comparison=Table(box=box.SIMPLE,expand=True,padding=(0,1))
        raw=bool(p and p['source']=='verified_raw')
        for label in ('Input condition','Gain','ms','Verified' if raw else 'Batch log'):comparison.add_column(label)
        for candidate in plan['candidates']:
            cid=candidate['id'];matching=[(n,b) for n,b in enumerate(plan.get('batches',[])) if b.get('setting',{}).get('id')==cid]
            done=sum(n<p['done'] for n,_ in matching) if p else 0
            name=candidate.get('evidence_case',cid).replace('reference-global-temporal','Global temporal').replace('regional-shared','Regional shared').replace('regional-temporal','Regional temporal')
            comparison.add_row(name,str(candidate.get('gain','--')),str(int(candidate.get('window_ms',0))),f'{done}/{len(matching)}')
        table.add_row(comparison)
        table.add_row(Text('Coverage reconstructed from downloaded native activity.' if raw else 'Batch log is the last reported checkpoint; raw coverage is checked separately.',style='dim'))
    lane={'smoke':'CUDA SMOKE','matched':'MATCHED PILOT','joint':'JOINT PILOT'}.get(row.get('goal36_lane'))
    title=Text(f"[{row.get('display_index','?')}] {lane or f'{k} CHOICES'}  /  {row['account']}",style='bold bright_cyan')
    if safe_url(row.get('url')):title.stylize('link '+row['url'])
    return Panel(table,title=title,border_style=COLORS.get(status,'grey50'),padding=(0,1))


def conditions(rows):
    panels=[]
    for row in rows:
        table=Table(box=box.SIMPLE,expand=True);[table.add_column(x) for x in ('Condition','Connector','Gain','Window')]
        for c in row.get('job_spec',{}).get('native_plan',{}).get('candidates',[]):
            table.add_row(c['id'],c.get('evidence_case',''),str(c.get('gain','--')),str(c.get('window_ms','--'))+' ms')
        spec=row.get('job_spec',{});checkpoint=next(iter(spec.get('expected_checkpoint_sha256',{}).values()),'unknown')
        body=Group(table,Text('SNN checkpoint: '+checkpoint[:16]+'…',style='dim'),
            Text('20 isolated circuits × 2,000 neurons; 0.1 ms; float64. No SNN retraining.',style='dim'))
        if spec.get('stage')=='gpu_account_qualification':
            body=Text('Hardware qualification only: nvcc, real CUDA float64 kernel and utilization samples. No Wang simulation or human fitting.')
        panels.append(Panel(body,title=str(spec.get('n_choices','?'))+' choices / planned comparisons',border_style='cyan'))
    return Columns(panels,equal=True,expand=True)


def fit_panel(value,compact=False):
    if value.get('context',{}).get('fit_report_kind')=='Goal33_Ax':
        table=Table(box=None,expand=True,padding=(0,1))
        for title in ('Task','Actual TRAIN points','Best feasible J','Pending Ax trials'):table.add_column(title)
        for task,s in value.get('goal33',{}).get('statistics',{}).items():
            best='--' if s['best_feasible_J'] is None else f"{s['best_feasible_J']:.4f}"
            table.add_row(task,f"{s['observations']} ({s['infeasible']} infeasible)",best,', '.join(map(str,s['pending_trials'])) or 'none')
        return Panel(Group(table,Text('Actual TRAIN J, not an accepted human fit. Current native trials have no score until preservation and independent review.',style='yellow')),
            title='GOAL33 AX / MEASURED OBJECTIVE',border_style='blue',padding=(0,1))
    if value.get('context',{}).get('fit_report_kind')=='previous_reviewed_incumbents':
        from tools.wang_bo_dashboard import incumbent_panel
        return incumbent_panel(value)
    report=value.get('context',{}).get('fit_report',{});tasks=report.get('tasks',{})
    coupling=value.get('context',{}).get('fit_report_kind')=='coupling'
    headings=('Problem','Ref → alternative','Fit error / decision') if compact else ('Problem','Ref → alternative accuracy','Choice error','Time error','C error','Total Δ','Decision') if coupling else ('Problem','Reference','Last alternative','Total fit error','Decision')
    table=Table(box=None,expand=True,padding=(0,1));[table.add_column(x) for x in headings]
    for task,t in tasks.items():
        old=t.get('heldout_patterns',{}).get('reference' if coupling else 'legacy',{});new=t.get('heldout_patterns',{}).get('selected' if coupling else 'sustained',{})
        old_acc=f"{100*old.get('accuracy',0):.1f}%";new_acc=f"{100*new.get('accuracy',0):.1f}%"
        error=f"{100*t.get('relative_total_error_increase',0):+.1f}%"
        decision='Not promoted' if not t.get('promoted') else 'See validation'
        if compact:table.add_row(task,old_acc+' → '+new_acc,error+' / '+decision)
        elif coupling:
            a=t['aggregate'];pairs=[f"{a['reference'][key]:.3f} → {a['selected'][key]:.3f}" for key in ('choice_jsd','time_quantile','confidence_quantile')]
            table.add_row(task,old_acc+' → '+new_acc,*pairs,error,Text(decision,style='yellow'))
        else:table.add_row(task,old_acc,new_acc,error,Text(decision,style='yellow'))
    if not tasks:table.add_row(*(['--']*(len(headings)-1)), 'No validated human comparison yet')
    scopes='; '.join(task+': '+t.get('display_scope','R1 / 10 sources per class') for task,t in tasks.items())
    text=Text(('20 subjects/task; internal validation on previously developed stimuli. Lower errors are better. '+scopes) if coupling else '20 subjects/problem; grouped internal validation. Accuracy is on noisy stimuli.',style='dim')
    note=Text(('Internal comparisons verified; good human fit not established. Full coverage still required.' if compact else 'Internal comparisons verified; good human fit not established. Subset/sampling uncertainty differs from the full-data human benchmark; full confirmation required.') if coupling else 'Previous readout comparison only; current-stage human fit pending.' if compact else 'These are the completed readout results. Human fitting of the current Kaggle stage is pending.',style='yellow')
    previous=value.get('context',{}).get('report_is_previous_stage')
    title='LAST VERIFIED HUMAN COMPARISON' if previous else 'HUMAN FIT / LOCAL CPU'
    if previous:note.append(' Current execution has no reviewed human score yet.')
    followup=value.get('context',{}).get('confidence_only_followup',{})
    extra=Text()
    if followup:
        pairs='; '.join(f"{task} {a['reference']['confidence_quantile']:.3f} → {a['selected']['confidence_quantile']:.3f}" for task,a in followup.items())
        extra=Text('Stage4 confidence-only error: '+pairs+'. Choices and times fixed; internal subsets.',style='cyan')
    return Panel(Group(table,text,note,extra) if not compact else Group(table,note,extra),title=title,border_style='blue',padding=(0,1))


def log_panel(rows,height):
    """Show useful events as plain text; never interpret remote Rich markup."""
    panels=[]
    for row in rows:
        events=[]
        for line in row.get('all_lines',row.get('lines',[])):
            if line.startswith(('WANG_GPU ','VISION_GPU ')):continue
            if line.startswith(('WANG_PROGRESS ','WANG_STAGE ')):
                try:
                    p=json.loads(line.split(' ',1)[1]);line=str(p.get('measured_at',''))[11:19]+' '+str(p.get('phase','event'))
                    if 'batches_total' in p:line+=f" {p.get('batches_done',0)}/{p['batches_total']} batches"
                    if p.get('condition'):line+=' '+str(p['condition'])
                except (ValueError,TypeError):pass
            if line.strip():events.append(safe_message(str(line)))
        lines=events[-max(3,height-21):]
        panels.append(Panel(Text('\n'.join(lines) or 'No recent messages available. Exact-version saved logs are in the backup folder.'),
            title=row['account']+' / recent worker messages',border_style='cyan'))
    return Columns(panels,equal=True,expand=True)


def cpu_panel(value,height):
    from tools.watch_research import local_label
    table=Table(box=box.SIMPLE,expand=True)
    for label in ('Task','Local stage','Recorded status / progress'):table.add_column(label)
    records=sorted(value.get('local',[]),key=lambda p:p.get('progress_age_seconds',float('inf')))
    for p in records[:max(2,height-23)]:
        table.add_row(p.get('task','--'),p.get('stage','--'),str(p.get('status','--'))+' | '+local_label(p))
    if not records:table.add_row('--','No local fitting records in this linked round','--')
    return Panel(Group(table,Text('Saved progress is not proof that a CPU process is still running.',style='yellow')),
        title='LOCAL CPU / saved progress',border_style='blue')


def build_dashboard(value,*,width=150,height=42,now=None,details=False,history=False,logs=False,cpu=False,overview=False,artifacts=False,refreshing=False,error=None,selected_task=0):
    now=now or datetime.now(timezone.utc);local=now.astimezone(monitor_timezone('Asia/Tehran'));active=current_rows(value)
    layout=Layout();header=Table.grid(expand=True);header.add_column(ratio=1);header.add_column(justify='right')
    header.add_row(Text('VISION → WANG → HUMAN BEHAVIOR',style='bold bright_cyan'),Text(local.strftime('%H:%M:%S Tehran'),style='bold'))
    n=sum(r.get('status') in ACTIVE for r in active)
    header.add_row(Text(f"Round {value['round_id']}  |  {n} {'active' if width<105 else 'tracked active notebooks'}",style='white'),Text('Refreshing…' if refreshing else 'Human fit: NOT ACCEPTED',style='cyan' if refreshing else 'yellow'))
    if value.get('active_goal_stage'):
        header.add_row(Text(value['active_goal_stage'],style='bright_cyan',no_wrap=True,overflow='ellipsis'),Text(''))
    if error:header.add_row(Text(safe_message(str(error)),style='yellow'),Text('Last snapshot retained',style='yellow'))
    accounts=Table.grid(expand=True,padding=(0,1))
    for _ in account_rows(value):accounts.add_column(ratio=1)
    account_cells=[]
    for r in account_rows(value):
        is_current=r in active;label=r.get('status','UNKNOWN') if is_current else 'No active tracked job' if width>=120 else 'No active job'
        account_cells.append(Text(r['account']+'\n'+label,style=COLORS.get(r.get('status')) if is_current else 'dim'))
    accounts.add_row(*account_cells)
    pagesize=2 if width>=105 else 1
    offset=pagesize*(selected_task%math.ceil(len(active)/pagesize)) if active else 0
    visible=[dict(r,display_index=i+1) for i,r in enumerate(active) if offset<=i<offset+pagesize]
    if overview:main=overview_panel(value,now,width,height)
    elif artifacts:main=artifacts_panel(value,height)
    elif cpu:main=cpu_panel(value,height)
    elif details:main=conditions(visible)
    elif history:
        table=Table(box=box.SIMPLE,expand=True);[table.add_column(x) for x in ('Account','Notebook / exact version','Saved status')]
        for r in value.get('context',{}).get('history',[])[:max(3,height-25)]:table.add_row(r['account'],Text(r['ref']+f" / v{r['version']}",no_wrap=True,overflow='ellipsis'),r['status'])
        main=Panel(table,title='HISTORY / saved state, not a new account failure',border_style='grey50')
    elif logs:main=log_panel(visible,height)
    elif active:
        panels=[card(r,now,width//max(1,len(visible)),height) for r in visible[:2]]
        main=Layout()
        main.split_row(*[Layout(p) for p in panels])
    else:main=Panel('No tracked active jobs in this research round. Saved results and history remain available.',title='KAGGLE',border_style='blue')
    last=age(value.get('updated_at').isoformat() if isinstance(value.get('updated_at'),datetime) else value.get('updated_at'),now)
    paging=f" ({offset+1 if active else 0}-{offset+len(visible)}/{len(active)})" if not overview and not artifacts else ''
    footer=Text('O overview  N runs  A outputs  L logs  C CPU  H history  D setup\n',style='bold')
    footer.append(f'1-{len(account_rows(value))} open  Tab next'+paging+'  B backup  F results  R refresh  Q quit\n',style='dim')
    footer.append('Snapshot '+duration(last)+' ago · Closing this viewer does not stop Kaggle.',style='dim')
    fit_height=7 if height>=40 else 6
    sections=[Layout(Panel(header,border_style='cyan',padding=(0,1)),size=4+bool(error)+bool(value.get('active_goal_stage')))]
    if not overview and not artifacts:sections.append(Layout(Panel(accounts,border_style='grey35',padding=(0,1)),size=4))
    sections.append(Layout(main,ratio=1,minimum_size=12))
    if not artifacts and not (overview and len(account_rows(value))>4 and height<44):
        sections.append(Layout(fit_panel(value,compact=height<40 or width<110),size=fit_height))
    sections.append(Layout(footer,size=3))
    layout.split_column(*sections)
    return layout


def open_action(key,value,root,overview=False):
    rows=account_rows(value) if overview else current_rows(value)
    if key in tuple(str(i) for i in range(1,min(9,len(rows))+1)):
        index=int(key)-1
        if index<len(rows) and safe_url(rows[index].get('url')):webbrowser.open(rows[index]['url'])
    elif key in ('b','f'):
        path=value.get('context',{}).get('backup_directory' if key=='b' else 'result_directory')
        directory=managed(path,root)
        if directory is not None and directory.is_dir() and os.name=='nt':os.startfile(str(directory))


def live_loop(fetch,args,root,*,renderer=None,actions=True,prompt=None):
    """Network reads run in one background poll; the terminal never freezes."""
    console=Console(highlight=False,safe_box=True);pool=ThreadPoolExecutor(max_workers=1)
    value=None;future=pool.submit(fetch);last_started=time.monotonic();error=None;details=False;history=False;logs=False;cpu=False;overview=True;artifacts=False;selected_task=0
    render=renderer or build_dashboard
    placeholder=Panel(prompt or 'Connecting to the tracked Kaggle notebooks…',title='KAGGLE / LIVE RESEARCH',border_style='cyan')
    try:
        with Live(placeholder,console=console,screen=True,auto_refresh=False,vertical_overflow='crop') as live:
            while True:
                if future is not None and future.done():
                    try:value=future.result();error=None
                    except Exception as exc:error=safe_message(str(exc))
                    future=None
                if future is None and time.monotonic()-last_started>=args.interval:
                    future=pool.submit(fetch);last_started=time.monotonic()
                key=None
                if os.name=='nt':
                    import msvcrt
                    if msvcrt.kbhit():key=msvcrt.getwch().lower()
                if key=='q':break
                if key in ('o','n','a','d','h','l','c'):
                    overview=key=='o';artifacts=key=='a';details=key=='d';history=key=='h';logs=key=='l';cpu=key=='c'
                if key=='\t':selected_task+=1;overview=False;artifacts=False
                if key=='r' and future is None:future=pool.submit(fetch);last_started=time.monotonic()
                if value is not None:
                    if actions and key in ('1','2','3','4','5','6','7','8','9','b','f'):open_action(key,value,root,overview=overview or artifacts)
                    live.update(render(value,width=console.width,height=console.height,details=details,history=history,logs=logs,cpu=cpu,
                        overview=overview,artifacts=artifacts,refreshing=future is not None,error=error,selected_task=selected_task),refresh=True)
                elif error:live.update(Panel('Waiting for a successful read. '+error,title='Connection issue',border_style='yellow'),refresh=True)
                time.sleep(.5)
    except KeyboardInterrupt:pass
    finally:pool.shutdown(wait=False,cancel_futures=True)
    console.print('Viewer closed. Closing this dashboard never stops or changes Kaggle jobs.',style='cyan')
    return 0
