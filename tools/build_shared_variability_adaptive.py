"""Prepare one own-TRAIN GP wave using the already qualified native source.

Only the input programs and job identities change. Native source ZIPs, old
spike anchors, fixed evidence and numerical gates remain byte-identical to
the fully preserved initial pilot. This command never submits a notebook.
"""
from __future__ import annotations
import argparse,ast,base64,copy,hashlib,json,lzma,math,shutil,sys,zlib
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import nbformat
from behavioral.pilot.common import read,sha
from behavioral.research.shared_variability_plan import make_plan,reconstruct_plan,NATIVE_SEED
from behavioral.research.shared_variability_proposals import task_settings
from bridge.shared_variability_capsule import batch_input
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from decision.config import WangConfig
from tools.build_shared_variability_jobs import PHASE
from tools.fit_shared_variability_screen import checked_inputs
from tools.kaggle_parallel_vision import write_json,prepare_job

ASSIGNMENTS=(('3class','yasharrs','yasharrs'),('3class','yshahir','yshahir'),
             ('4class','yasharrshahir','personal'),('4class','aahm18766','aahm18766'),
             ('4class','ibrainbytes','ibrainbytes'))


def checked_review(path):
    path=Path(path).resolve();review=read(path)
    if (review.get('schema')!='shared_variability_TRAIN_review_v1' or review.get('status')!='verified'
            or review.get('held_outcomes_evaluated') is not False
            or review['independent_arithmetic_review']['status']!='verified'):
        raise ValueError('An independently replayed TRAIN-only review is required')
    for name,digest in review['code_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('TRAIN review interpretation changed: '+name)
    binding=review['binding'];ledger=read(binding['fit_ledger_path']);plan=read(binding['plan_path'])
    for name in ('fit_ledger','plan'):
        if sha(binding[name+'_path'])!=binding[name+'_sha256']:raise ValueError('Actual TRAIN fit proof changed')
    if ledger['status']!='complete' or ledger['plan_sha256']!=binding['plan_sha256']:
        raise ValueError('Completed initial local fits are required')
    for name,digest in plan['code_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Initial fitting code changed: '+name)
    for name in ('protocol','bank','reference','budget_source'):
        if sha(plan[name])!=plan[name+'_sha256']:raise ValueError('Initial fit input changed: '+name)
    protocol,bank,native=checked_inputs(plan['protocol'],plan['bank'],plan['reference'])
    proposals={}
    for task in ('3class','4class'):
        attempt=next(a for a in ledger['attempts'] if a['task']==task)
        if attempt['returncode']!=0 or sha(attempt['result_path'])!=attempt['result_sha256']:
            raise ValueError('Initial actual TRAIN result changed')
        result=read(attempt['result_path']);folder=Path(attempt['result_path']).parent
        def load(context):
            cases={}
            for name,item in context['cases'].items():
                p=Path(item['path']).resolve()
                if not p.is_relative_to(folder) or sha(p)!=item['sha256']:
                    raise ValueError('Foreign or changed own-TRAIN calibration')
                cases[name]=read(p)
            return cases
        base=next(r['setting'] for r in native[task]['unchanged']['rows'])
        proposal=task_settings(result,protocol['tasks'][task]['folds'],base,load)
        if proposal!=review['tasks'][task]['own_TRAIN_proposals']:
            raise ValueError('Registered own-fold GP proposals do not replay')
        if not proposal['settings']:raise ValueError('No positive own-TRAIN proposal; do not launch an empty wave')
        proposals[task]=proposal
    return review,plan,bank,proposals


def allocate(proposals):
    result=[]
    for task in ('3class','4class'):
        accounts=[r for r in ASSIGNMENTS if r[0]==task]
        settings=sorted(proposals[task]['settings'],key=lambda s:s['id'])
        if len(settings)+4>24:raise ValueError('Registered per-round native setting limit exceeded')
        for i,(t,account,profile) in enumerate(accounts):
            selected=settings[i::len(accounts)]
            if not selected:raise ValueError('Do not allocate an empty private GPU notebook')
            result.append(dict(task=t,account=account,profile=profile,settings=selected))
    return result


def replace_bound_header(source,old,new):
    """Change only the compressed JOB literal in a hash-qualified notebook."""
    lines=source.splitlines(keepends=True)
    matches=[i for i,line in enumerate(lines) if line.startswith('JOB=json.loads(zlib.decompress(base64.b64decode(')]
    if len(matches)!=1 or '_inputs=[' not in source:raise ValueError('Qualified notebook literal is missing or ambiguous')
    prefix=source.split('_inputs=[',1)[0];namespace={};exec(compile(prefix,'verified_old_header','exec'),namespace)
    if namespace['JOB']!=old:raise ValueError('The source notebook did not execute the old bound job')
    encoded=base64.b64encode(zlib.compress(json.dumps(new,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),9)).decode()
    lines[matches[0]]='JOB=json.loads(zlib.decompress(base64.b64decode('+repr(encoded)+')))\n'
    # A larger input plan needs a smaller transport envelope, not a smaller
    # scientific payload. Only stdlib compression changes; decoded overlay
    # and final source ZIP are independently checked byte-for-byte below.
    overlays=[i for i,line in enumerate(lines) if line.startswith('OVERLAY=')]
    if len(overlays)!=1:raise ValueError('One qualified scientific overlay required')
    packed=base64.b64encode(lzma.compress(json.dumps(namespace['OVERLAY'],sort_keys=True,separators=(',',':'),allow_nan=False).encode(),preset=6)).decode()
    lines[overlays[0]]='OVERLAY=json.loads(lzma.decompress(base64.b64decode('+repr(packed)+')))\n'
    replaced='import lzma\n'+''.join(lines);fresh={};exec(compile(replaced.split('_inputs=[',1)[0],'new_bound_header','exec'),fresh)
    if fresh['JOB']!=new or fresh['OVERLAY']!=namespace['OVERLAY']:
        raise ValueError('New job literal changed the protected source overlay')
    private=Path(new['pilot_base_bundle_path']).read_bytes()
    assembled=fresh['assemble'](private,new['bundle_assembly']['base_sha256'],fresh['OVERLAY'])
    if hashlib.sha256(assembled).hexdigest()!=new['bundle_sha256']:
        raise ValueError('Actual notebook assembly no longer reproduces the qualified source')
    return replaced


def build(stamp,review_path,quota_path,cost_path):
    if len(stamp)!=16 or any(c not in '0123456789tz' for c in stamp):raise ValueError('Explicit UTC stamp required')
    run=PHASE+'-input-gp-'+stamp;target=ROOT/'dist/kaggle_parallel_vision'/run
    work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if target.exists() or work.exists():raise FileExistsError('Never overwrite or automatically retry a wave')
    review_path,quota_path,cost_path=map(lambda p:Path(p).resolve(),(review_path,quota_path,cost_path))
    review,fitplan,bank,proposals=checked_review(review_path)
    quota,cost=read(quota_path),read(cost_path);auth_path=ROOT/'research/EXECUTION_TIME_AUTHORIZATION_20261101.json'
    if (datetime.now(timezone.utc)-datetime.fromisoformat(quota['measured_at'])).total_seconds()>1800:
        raise ValueError('Fresh official exact-account GPU quota required')
    if read(auth_path)['software_gpu_account_cap_seconds'] is not None or cost['account_cap_seconds'] is not None:
        raise ValueError('Retain actual platform limits and the latest user GPU authorization')
    remaining=review['retained_local_fit_seconds'];reserve=52.5+35.
    if any(remaining[t]<reserve for t in ('3class','4class')):
        raise ValueError('Adaptive TRAIN fits and final R10 observer reserve cannot be funded')
    initial_jobs=Path(bank['jobs_manifest']);initial=read(initial_jobs)
    if sha(initial_jobs)!=bank['jobs_manifest_sha256']:raise ValueError('Qualified initial jobs changed')
    root=Path(fitplan['bank']).parent.parent
    prepared=[];forecasts=[];domains=[]
    for assigned in allocate(proposals):
        task,account,profile=(assigned[n] for n in ('task','account','profile'))
        q=next(a for a in quota['accounts'] if a['account']==account)
        if q.get('status')!='available' or q.get('remaining_hours') is None or q['remaining_hours']<1:
            raise ValueError('Unknown or insufficient official GPU allowance: '+account)
        parent=next(j for j in initial['jobs'] if j['account']==account and j['tasks']==[task])
        proof=next(e for e in bank['jobs'] if e['ref']==parent['kernel_slug'])
        if proof['status']!='verified' or sha(parent['bundle_path'])!=parent['bundle_sha256']:
            raise ValueError('Retain the actually qualified native source')
        capsule=FrozenCaseEvidenceCapsule(Path(proof['endpoint_path']).parent/(parent['job']+'_capsule'),
            parent['evidence_capsule']['manifest_sha256'],task,parent['expected_checkpoint_sha256'][task])
        candidate=parent['native_plan']['reference_candidate']
        plan=make_plan(capsule,task,candidate,[s['sensory_variability'] for s in assigned['settings']])
        if plan['candidates']!=assigned['settings']:raise ValueError('Native plans differ from replayed proposals')
        cfg=WangConfig(int(task[0]),batch_size=20,seed=NATIVE_SEED,stim_on_ms=50,stim_off_ms=1050)
        maximum=0.
        for batch in plan['batches']:
            *_,schedule,_audit=batch_input(capsule,batch,cfg);maximum=max(maximum,float(schedule.max()))
        domains.append(dict(task=task,account=account,all_planned_inputs_valid=True,max_rate_hz=maximum))
        inv=read(root/'artifact_inventory'/(parent['job']+'.json'))
        if inv.get('backup_complete') is not True or inv.get('session_status')!='COMPLETE':
            raise ValueError('All initial artifacts must be preserved')
        sizes={};fixed=0
        for record in inv['files']:
            if '/batches/' in record['name']:
                key=record['name'].split('/batches/')[1].split('/')[0];sizes[key]=sizes.get(key,0)+record['downloaded_bytes']
            elif record['name']!='human_pilot_outputs.zip':fixed+=record['downloaded_bytes']
        published=fixed+math.ceil(2.5*len(plan['batches'])*max(sizes.values()))+2*1024**2
        forecasts.append(dict(account=account,reference_inventory=str(root/'artifact_inventory'/(parent['job']+'.json')),
            reference_inventory_sha256=sha(root/'artifact_inventory'/(parent['job']+'.json')),all_published_forecast_bytes=published))
        prepared.append((assigned,parent,plan,capsule))
    free=shutil.disk_usage(ROOT.anchor).free;published=sum(f['all_published_forecast_bytes'] for f in forecasts)
    preparation=16*1024**2;disk_reserve=512*1024**2;needed=published+preparation+disk_reserve
    if free<needed:raise OSError(f'All-output preservation requires{needed}bytes; available{free}')
    target.mkdir(parents=True);work.mkdir(parents=True)
    design=dict(schema='own_TRAIN_shared_variability_adaptive_design_v1',initial_bank=str(Path(fitplan['bank'])),
        initial_bank_sha256=sha(fitplan['bank']),TRAIN_review=str(review_path),TRAIN_review_sha256=sha(review_path),
        own_TRAIN_proposals=proposals,one_proposal_and_paired_mean_control_per_context=True,
        other_fold_proposal_selection_forbidden=True,source_bundle_reused_byte_identically=True,
        new_native_repeats=1,unchanged_reference_repeat=0,native_seed=NATIVE_SEED,
        raw_human_uploaded=False,held_outcomes_used=False,goal_complete=False)
    write_json(work/'design.json',design)
    write_json(work/'cpu_fitting_reservation.json',dict(retained_before_run=remaining,adaptive_reservation_seconds=52.5,
        final_R10_calibration_reserve_seconds=35.,maximum_processes=2,threads_per_process=1,
        prior_budget_source=str(review_path),prior_budget_source_sha256=sha(review_path),no_automatic_retry=True))
    jobs=[]
    for n,(assigned,parent,plan,capsule) in enumerate(prepared):
        task=assigned['task'];name=f'wang-vgp-{task[0]}c-{n}';folder=target/name;folder.mkdir()
        old=copy.deepcopy(parent);old.pop('notebook_sha256');job=copy.deepcopy(old)
        job.update(job=name,account=assigned['account'],profile=assigned['profile'],kernel_slug=f'{assigned["account"]}/{name}-{stamp}',
            directory=str(folder),run_id=run,stage='research_shared_variability_adaptive_R1',
            operation='own_TRAIN_GP_shared_input_variability',family='TRAIN GP / shared sensory variability / full Wang / paired R1',
            native_plan=plan,prior_gpu_wall_seconds=cost['accounts'][assigned['account']]['used_seconds'],
            prior_gpu_attempts=cost['accounts'][assigned['account']]['attempts'],
            retained_cost_snapshot=dict(path=str(cost_path),sha256=sha(cost_path)),
            variability_design=dict(path=str(work/'design.json'),sha256=sha(work/'design.json')),
            own_TRAIN_proposal_review=dict(path=str(review_path),sha256=sha(review_path)),
            initial_variability_jobs=dict(path=str(initial_jobs),sha256=sha(initial_jobs)),
            source_transport='stdlib_lzma_envelope_decodes_identical_qualified_overlay_and_source_zip',
            new_round_reason='Exactly one own-TRAIN GP proposal and paired analytic-mean control per original outer fold; no held-out response evaluated')
        if reconstruct_plan(job,capsule)!=plan:raise ValueError('Actual portable plan reconstruction differs')
        meta=read(Path(parent['directory'])/'kernel-metadata.json');path=Path(parent['directory'])/meta['code_file']
        if sha(path)!=parent['notebook_sha256']:raise ValueError('Qualified initial notebook changed')
        notebook=nbformat.read(path,as_version=4)
        notebook.cells[1].source=replace_bound_header(notebook.cells[1].source,old,job)
        notebook.cells[0].source='# Own-TRAIN GP input-variability wave\nFrozen full 2000-neuron Wang and frozen SNN. Previously qualified native source reused byte-identically. One proposed amplitude and analytic-mean control per original TRAIN fold. Human observations stay local.'
        for cell in notebook.cells:
            if cell.cell_type=='code':ast.parse(cell.source);cell.outputs=[];cell.execution_count=None
        new_path=folder/'input_variability_gp.ipynb';nbformat.write(notebook,new_path)
        if new_path.stat().st_size>=950000:raise ValueError('Source literal exceeds safe Kaggle notebook size')
        job['notebook_sha256']=sha(new_path);write_json(folder/'job-spec.json',job)
        meta.update(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=new_path.name)
        write_json(folder/'kernel-metadata.json',meta);prepare_job(job);jobs.append(job)
    manifest=target/'jobs_manifest.json'
    write_json(manifest,dict(schema='parallel_vision_jobs_v1',run_id=run,round_id=PHASE,
        stage='research_shared_variability_adaptive_R1',jobs=jobs,
        own_TRAIN_design=dict(path=str(work/'design.json'),sha256=sha(work/'design.json'))))
    result=dict(status='prepared_not_submitted',run_id=run,jobs=str(manifest),state=str(work/'deployment.json'),
        scientific_conditions=sum(len(p['settings']) for p in proposals.values()),
        new_native_image_paths=sum(p['coverage']['native_data_paths'] for _,_,p,_ in prepared),
        no_new_SNN_training=True,source_bundle_reused_byte_identically=True,raw_human_uploaded=False,
        input_domain_preflight=domains,disk_free_before_bytes=free,forecast_all_published_bytes=published,
        preparation_bytes=preparation,disk_reserve_bytes=disk_reserve,required_bytes=needed,forecast_by_account=forecasts,
        builder_sha256=sha(__file__),TRAIN_review_sha256=sha(review_path),quota_sha256=sha(quota_path),
        retained_costs_sha256=sha(cost_path),no_automatic_retry=True,goal_complete=False)
    write_json(work/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stamp',required=True)
    for name in ('review','quota','costs'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=build(a.stamp,a.review,a.quota,a.costs)
    print(json.dumps({k:r[k] for k in ('status','run_id','jobs','state','scientific_conditions','new_native_image_paths','required_bytes','disk_free_before_bytes')}))
