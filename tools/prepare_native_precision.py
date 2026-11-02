"""Freeze the exact R3 extensions using existing reviewed inputs, no refitting."""
from pathlib import Path
import argparse,copy,json,re,sys,time
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json
from tools.review_drive_time_native_choices import binding,bound
from tools.fit_pooled_observation import read_native
from bridge.drive_time_capsule import DriveTimeEvidenceCapsule
from behavioral.research.native_precision_plan import make_plan,DATA_PHASE,NATIVE_SEED
from tools.native_precision_source import derive_gpu


def prepare(design_path,output):
    tick,cpu=time.monotonic(),time.process_time();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Keep every immutable preparation')
    design=read(design_path)
    if design['schema']!='registered_fixed_parameter_TRAIN_precision_R3_design_v1' or sha(__file__)!=design['prepare_source_sha256']:
        raise ValueError('Exact fixed-parameter precision design required')
    native_review=bound(design['gain_control_review']);sampling=bound(design['sampling_reference'])
    if native_review['status']!='verified_negative_promotion_result_preserved' or sampling['status']!='verified':raise ValueError('Completed failure and sampling evidence required')
    if derive_gpu((ROOT/'behavioral/research/human_bridge_gpu.py').read_bytes())!=(ROOT/'behavioral/research/native_precision_gpu.py').read_bytes():raise ValueError('Protected worker functions changed')
    prepared=bound(design['capsule_preparation']);reference=bound(design['reference_bank'])
    original=bound(design['original_gain_bank']);matched=bound(design['matched_gain_bank'])
    oldentries={'original':{(e['task'],e['context']):e for e in original['candidates']},
                'mean_matched':{(e['task'],e['context']):e for e in matched['candidates']}}
    reference_rows={};caps={};tasks={}
    for task in ('3class','4class'):
        spec=prepared['tasks'][task];manifest=spec['capsule_manifest'];bound(manifest)
        root=Path(manifest['path']).parent;m=read(manifest['path'])
        caps[task]=DriveTimeEvidenceCapsule(root,manifest['sha256'],task,m['identity']['checkpoint_sha256'])
        source=next(j for j in reference['jobs'] if j['task']==task)
        if sha(source['endpoint_path'])!=source['endpoint_sha256'] or not source['readout_eligible']:raise ValueError('Cached reference changed')
        rows=[r for r in read_native(source['endpoint_path']) if r['split']=='test_noisy' and r['repeat'] in (0,1,2)]
        reference_rows[task]={(r['index'],r['repeat']):r for r in rows}
        if not len(rows)==len(reference_rows[task])==3*len(caps[task].samples['test_noisy']):raise ValueError('Reference R3 missing')
        tasks[task]=dict(capsule_manifest=manifest,transported_contexts=sorted(caps[task].human_contexts),
            executed_contexts=['source_'+str(i)+'__'+design['family_by_task'][task] for i in range(5)],
            SNN_checkpoint_sha256=m['identity']['checkpoint_sha256'],raw_human_records_or_targets_included=False)
    output.mkdir();plans=[];proofs=[]
    for spec in design['allocation']:
        task=spec['task'];cap=caps[task];contexts=tasks[task]['executed_contexts'];repeat=spec['repeat'];rule=spec['gain_rule']
        gains={c:(16. if rule=='original' else prepared['tasks'][task]['contexts'][c]['matched_task_gain']) for c in contexts}
        candidate=next(j for j in reference['jobs'] if j['task']==task)['locked_candidate']
        plan=make_plan(cap,task,candidate,contexts,gains,repeat=repeat,gain_rule=rule)
        if spec['profile']!=('personal' if spec['account']=='yasharrshahir' else spec['account']):raise ValueError('Exact isolated profile required')
        checked=0;maximum=0.
        for c in plan['candidates']:
            name=c['evidence_case'];ids=plan['coverage']['image_indices_by_context'][name]
            cached=oldentries[rule][task,name]
            if ids!=cached['image_indices'] or {k:v for k,v in c.items() if k!='id'}!={k:v for k,v in cached['candidate'].items() if k!='id'}:
                raise ValueError('A model/gain/image was selected again or changed')
            if sha(cached['endpoint_path'])!=cached['endpoint_sha256']:raise ValueError('Cached R1 bytes changed')
            r0={r['index']:r for r in read_native(cached['endpoint_path'])}
            for batch in plan['batches']:
                if batch['phase']!=DATA_PHASE or batch['setting']['id']!=c['id']:continue
                for slot,item in enumerate(batch['items']):
                    if item is None:continue
                    old=reference_rows[task][item['index'],repeat];zero=r0[item['index']]
                    if slot!=old['slot'] or old['native_seed']!=NATIVE_SEED or zero['slot']==slot:raise ValueError('Repeat stream differs or R1 was reused')
                    if any(item[k]!=old[k] for k in ('source_id','label','noise_level','repeat','index','split')):raise ValueError('Actual cached reference alignment changed')
                    streams={(reference_rows[task][item['index'],r]['native_seed'],reference_rows[task][item['index'],r]['slot']) for r in (0,1,2)}
                    if len(streams)!=3:raise ValueError('Independent same-image streams are missing')
                    checked+=1
            probability=float(cap.arrays[name]['test_noisy'].max()*cap.gain_hz(name,c['gain'])*.0001)
            if not 0<=probability<=1:raise ValueError('Poisson domain exceeded; never clip')
            maximum=max(maximum,probability)
        if checked!=plan['coverage']['native_data_paths']:raise ValueError('Incomplete exact stream proof')
        path=output/(task+'_'+rule+'_r'+str(repeat)+'_plan.json');write_json(path,plan)
        # Existing maximum observed batch payload; the builder retains its2.5
        # allowance for raw plus ZIP publication and stochastic size variation.
        roots=[Path(design['matched_gain_bank']['path']).parents[1]]
        sizes=[]
        for inv in (roots[0]/'artifact_inventory').glob('*.json'):
            d=read(inv)
            if (task=='3class')!=('3c-' in d['job']):continue
            totals={}
            for f in d['files']:
                match=re.search(r'/batches/(batch_\d+)/',f['name'])
                if match:totals[match[1]]=totals.get(match[1],0)+f['downloaded_bytes']
            sizes.extend(totals.values())
        if not sizes:raise ValueError('Actual publication-size evidence missing')
        plans.append(dict(spec,plan=binding(path),canonical_batches=len(plan['batches']),native_data_paths=checked,
            publication_max_batch_bytes=max(sizes),maximum_Poisson_step_probability=maximum))
        proofs.append(dict(task=task,gain_rule=rule,repeat=repeat,paired_actual_reference_paths=checked,
            original_R1_not_resimulated=True,same_image_R3_streams_distinct=True,parameters_unchanged=True))
    if len(plans)!=6 or sum(p['native_data_paths'] for p in plans)!=1500 or len({p['account'] for p in plans})!=6:raise ValueError('Registered six-way1500path design required')
    result=dict(schema='fixed_parameter_TRAIN_precision_static_preflight_v1',status='verified_not_uploaded_not_submitted',
        prepared_at=datetime.now(timezone.utc).isoformat(),design=binding(design_path),tasks=tasks,plans=plans,proofs=proofs,
        reused_cached_R1_paths=750,new_native_data_paths_planned=1500,combined_R3_model_paths=2250,
        original_full_source_blocks_and_final_R10_still_required=True,new_fits=0,new_native_paths=0,
        raw_human_records_or_targets_included=False,held_human_outcomes_read=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_ledger=design['sampling_reference'],all_prior_costs_retained=True,human_fit_accepted=False,goal_complete=False)
    write_json(output/'preparation.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--design',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=prepare(a.design,a.output);print(dict(status=r['status'],new_paths=1500,combined_R3_paths=2250,goal_complete=False))
