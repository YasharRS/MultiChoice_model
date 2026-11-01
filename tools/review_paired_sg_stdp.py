"""Audit paired Conv3 artifacts, physical inference and TRAIN-only nomination.

This checks saved tensors, source/slot/order identities, counters and recovery
boundaries. Reported Ridge scores are structurally audited, not independently
rerun here; downstream feature/connector validation remains mandatory. There
is no optimization, CUDA job, training, human fitting or automatic continuation.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,hashlib,json,sys,zipfile
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from behavioral.pilot.common import read,write,sha
from tools.collect_kaggle_wang_results import Inventory
from vision.balanced_retraining import layer_hash,zero_control,diagnostic_key
from vision.checkpoints import state_sha256
from vision.homeostatic_controls import IncomingMassVisionModel
from vision.training_settings import configure_training_thresholds
from vision.paired_sg_stdp_training import (contract,epoch_plan,fingerprint,ARMS,LEVELS,
    _validate_policy_payload)
from vision.multiwinner_learning import MultiWinnerLearning


def require(value,message):
    if not value:raise ValueError(message)


def checked_split(protocol):
    source=protocol['source_hashes'];ids=[r['source_id'] for r in source]
    require(len(ids)==len(set(ids))==1122,'All1122 distinct original TRAIN sources required')
    rank=lambda x:hashlib.sha256(('0|'+x).encode()).hexdigest();fit=[];validation=[];probe=[]
    for label,name in enumerate(('cow','dog','horse')):
        group=sorted([s for s in ids if s.split('/',1)[0]==name],key=rank)
        require(len(group)==374,'Balanced original TRAIN source inventory required')
        validation.extend(group[:75]);fit.extend(group[75:]);probe.extend(group[75:125])
    require(protocol['training_sources']==fit and protocol['validation_sources']==validation
        and protocol['probe_sources']==probe and not set(fit)&set(validation),'TRAIN source split/probe changed')
    rows=[dict(source_id=s,label=('cow','dog','horse').index(s.split('/',1)[0])) for s in fit]
    require(protocol['epochs']==[epoch_plan(rows,e) for e in range(2)]
        and protocol['levels']==list(LEVELS) and protocol['noise_seed']==42
        and protocol['human_outcomes_used'] is False and protocol['test_used'] is False,'Paired TRAIN schedule changed')
    return rows


def checked_pairs(protocol,records,report,input_audits):
    expected=[r for epoch in protocol['epochs'] for r in epoch]
    require(len(records)==len(expected)==1794,'Both complete paired epochs required')
    counts={arm:Counter() for arm in ARMS};gradients=[]
    for number,(record,item) in enumerate(zip(records,expected)):
        require(all(record.get(k)==v for k,v in item.items()),'Paired source/label/noise/order changed')
        require(record['arm_order']==list(ARMS if number%2==0 else ARMS[::-1]),'Arm execution order was not alternated')
        audit=record['input'];key=f"{item['source_id']}|{item['noise_level']:g}|{item['epoch']}"
        require(input_audits.get(key)==audit and audit['source_id']==item['source_id']
            and audit['spec']['mode']=='cumulative' and audit['spec']['level']==item['noise_level']
            and audit['spec']['seed']==42+item['epoch'],'Input/noise pixel-audit identity changed')
        require(all(isinstance(audit.get(k),str) and len(audit[k])==64 and set(audit[k])<=set('0123456789abcdef') for k in
            ('encoded_sha256','selected_mask_sha256','spike_input_sha256')),'Missing paired pixel/input fingerprints')
        for arm in ARMS:
            m=record['metrics'][arm];c=counts[arm];label=item['label'];c[f'class_{label}']+=1
            c[f'class_{label}_noise_{item["noise_level"]:g}']+=1;c['updates']+=int(m['updated'])
            c['silence']+=int(m['events']==0 if arm=='sg' else m['silence'])
            if arm=='sg':
                require(m.get('step',0)==c['updates'],'SG optimizer step/counter differs')
                if m['updated']:
                    g=m.get('conv3_gradient_norm_before_clip')
                    require(type(g) in (int,float) and np.isfinite(g) and g>=0,'Invalid Conv3 gradient evidence')
                    gradients.append(g)
            else:require(0<=m['winner_updates']<=8 and m['updated']==(m['winner_updates']>0),'Invalid k8 STDP update count')
    for arm in ARMS:
        actual=report['arms'][arm]
        require(actual['completed_presentations']==1794 and all(actual['counts'].get(k,0)==v for k,v in counts[arm].items()),
            'Reported class/noise/update/silence counters do not reproduce paired records')
    require(gradients and max(gradients)>0,'No actual nonzero Conv3 surrogate gradient was recorded')
    return {arm:dict(c) for arm,c in counts.items()}


def nomination(report,arm,best):
    candidates=[(0,report['baseline_diagnostic'])]+[(r['epoch'],r['diagnostic']) for r in report['arms'][arm]['epochs']]
    require([r[0] for r in candidates]==[0,1,2],'Full baseline/two-epoch TRAIN diagnostics required')
    for _,measure in candidates:
        rows=measure['records']
        require([r['noise'] for r in rows]==list(LEVELS) and all(r['n']==225 and len(r['recall'])==3 for r in rows),
            'Full225-source/six-condition diagnostic coverage required')
        require(all(np.isfinite(r['recall']).all() and all(0<=x<=1 for x in r['recall'])
            and np.allclose(np.asarray(r['recall'])*75,np.round(np.asarray(r['recall'])*75),atol=1e-10,rtol=0)
            and abs(r['balanced_accuracy']-np.mean(r['recall']))<1e-12
            and type(r['zero_activity']) is int and 0<=r['zero_activity']<=225 for r in rows)
            and abs(measure['score']-np.mean([r['balanced_accuracy'] for r in rows]))<1e-12,
            'Invalid reported diagnostic summaries')
    chosen=max(candidates,key=lambda r:diagnostic_key(r[1]))
    require(best['epoch']==chosen[0] and best['diagnostic']==chosen[1] and best['trained']==(chosen[0]>0)
        and list(diagnostic_key(chosen[1]))==report['arms'][arm]['best_validation_key'],
        'Best checkpoint was not selected by the common TRAIN diagnostic')
    return dict(epoch=chosen[0],trained=chosen[0]>0,noisy_diagnostic_key=list(diagnostic_key(chosen[1])),
        records=chosen[1]['records'],diagnostic_scores_independently_recomputed=False)


def load_physical(inv,prefix,job,initial=None):
    state=torch.load(inv.get(prefix+'.net'),map_location='cpu',weights_only=True);meta=inv.json(prefix+'.json')
    require(sha(inv.get(prefix+'.net'))==meta['weight_sha256'],'Saved physical checkpoint hash differs')
    model=IncomingMassVisionModel();model.load_state_dict(state,strict=True);model.eval()
    configure_training_thresholds(model,job['training_initial_model_settings'])
    require(model.configure_channel_thresholds(saved=job['fixed_channel_thresholds']['values'])==job['fixed_channel_thresholds'],
        'Saved physical thresholds were recomputed or substituted')
    require(meta['task']=='3class' and meta['classes']==['cow','dog','horse'] and meta['preprocessing']=='gray_background'
        and meta['geometry']==[30,400,15,15] and meta['model_settings']==job['training_initial_model_settings']
        and meta['channel_thresholds']==job['fixed_channel_thresholds'] and meta['parameter_sha256']==state_sha256(model),
        'Checkpoint/physical activation identity differs')
    family='surrogate_gradient' if prefix.split('/')[-2]=='sg' else 'multiwinner_class_modulated'
    require(meta['family']==family,'Physical model was assigned to the wrong learning arm')
    for i in (1,2,3):
        w=getattr(model,f'conv{i}').weight.detach()
        require(bool(torch.isfinite(w).all()) and not bool(((w<0)|(w>1)).any()),'Unbounded/nonfinite SNN synapses')
        alias=f'stdp{i}.conv_layer.weight'
        require(alias not in state or torch.equal(state[alias],w),'Conflicting physical convolution aliases')
        exported=torch.load(inv.get(prefix+f'.conv{i}.pt'),map_location='cpu',weights_only=True)
        require(torch.equal(exported,w),'Explicit Conv layer export differs from complete checkpoint')
    if initial is not None:
        for name,tensor in state.items():
            if name not in ('conv3.weight','stdp3.conv_layer.weight'):
                require(torch.equal(tensor,initial[name]),'A frozen non-Conv3 tensor changed')
    require(meta['frozen_layers']=={str(i):layer_hash(model,i) for i in (1,2)},'Frozen layer metadata differs')
    zero=zero_control(model)
    return model,meta,state,zero


def checked_sg_state(payload,model,job,steps,zero_skips):
    """Inspect recorded Adam semantics without pretending to restore Torch2.11 on2.6."""
    meta=payload['metadata'];stored=payload['model_state'];live=model.state_dict()
    require(payload['schema']=='conv3_surrogate_pilot_resume_v1' and meta['step_count']==steps
        and meta['zero_input_skips']==zero_skips and meta['optimizer']=='Adam'
        and meta['learning_rate']==.0004 and meta['weight_decay']==0. and meta['seed']==0
        and meta['classes']==['cow','dog','horse'] and meta['geometry']==[30,400,15,15]
        and meta['parent_identity']==job['initial_identity'] and meta['channel_thresholds']==job['fixed_channel_thresholds']
        and meta['TEST_used'] is False and meta['human_data_used'] is False
        and set(stored)==set(live) and all(torch.equal(stored[k],v) for k,v in live.items()),
        'Recorded SG physical model, training boundary or learning contract differs')
    head=payload['head_state'];require(set(head)=={'weight'} and tuple(head['weight'].shape)==(3,3600)
        and bool(torch.isfinite(head['weight']).all()),'Bias-free diagnostic SG head differs')
    optimizer=payload['optimizer_state'];groups=optimizer['param_groups']
    expected=dict(lr=.0004,betas=(.9,.999),eps=1e-8,weight_decay=0.,amsgrad=False,maximize=False,
        foreach=None,capturable=False,differentiable=False,fused=None,decoupled_weight_decay=False,params=[0,1])
    require(len(groups)==1 and groups[0]==expected,'Saved Torch2.11 Adam semantics changed')
    state=optimizer['state'];require(set(state)==({0,1} if steps else set()),'Missing/extra Adam parameter state')
    for key,shape in [(0,tuple(model.conv3.weight.shape)),(1,(3,3600))]:
        if not steps:continue
        entry=state[key];require(set(entry)=={'step','exp_avg','exp_avg_sq'},'Unknown Adam moment state')
        require(torch.is_tensor(entry['step']) and entry['step'].numel()==1
            and bool(torch.isfinite(entry['step']).all()) and float(entry['step'])==steps,'Adam update boundary differs')
        for field in ('exp_avg','exp_avg_sq'):
            tensor=entry[field];require(torch.is_tensor(tensor) and tuple(tensor.shape)==shape
                and bool(torch.isfinite(tensor).all()),'Invalid saved Adam moment tensors')
        require(not bool((entry['exp_avg_sq']<0).any()),'Negative Adam second moments')
    return dict(optimizer_semantics='pinned Torch2.11 Adam; decoupled_weight_decay=False',steps=steps,
        all_model_and_moment_tensors_verified=True,cross_version_optimizer_restore_performed=False)


def review(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent training review')
    manifest,deploy=read(jobs),read(state);require(len(manifest['jobs'])==1 and manifest['run_id']==deploy['run_id'],'One exact training job required')
    job=manifest['jobs'][0];contract(job);saved=deploy['jobs'][job['job']]
    require(saved['ref']==job['kernel_slug'] and saved['status']=='COMPLETE' and saved['version_number']==1,'Completed exactv1 required')
    inv=Inventory(state.parent/'artifact_inventory'/(job['job']+'.json'),job,saved,state.parent)
    require(inv.value['backup_complete'] is True and not inv.unavailable,'All published training files must be preserved first')
    expected={k:v for k,v in job.items() if k!='notebook_sha256'}
    remote=inv.json('remote_job_manifest.json');outer=inv.json('research_outputs/report.json')
    require(remote==outer and outer['job']==expected and outer['ref']==job['kernel_slug'] and outer['version_number']==1
        and outer['status']=='complete' and outer['worker_exit_code']==0 and outer['torch']['cuda_available'] is True,
        'Remote source/GPU/completion identity differs')
    require(sha(job['bundle_path'])==job['bundle_sha256'],'Prepared source bundle changed')
    with zipfile.ZipFile(job['bundle_path']) as z:
        source=json.loads(z.read('source_manifest.json'))
        for name,digest in source['files'].items():
            require(hashlib.sha256(z.read(name)).hexdigest()==digest and sha(inv.get('research_code/'+name))==digest,
                'Published learning source differs: '+name)
    vendor=Path(job['bundle_path']).with_name('vendor.zip')
    require(sha(vendor)==job['vendor_sha256'],'Prepared SpikeTorch vendor changed')
    with zipfile.ZipFile(vendor) as z:
        for name in z.namelist():
            if name.endswith('/'):continue
            require(sha(inv.get('research_code/_vendor/'+name))==hashlib.sha256(z.read(name)).hexdigest(),
                'Published vendor implementation differs: '+name)
    prefix='research_outputs/learning/';report=inv.json(prefix+'report.json');protocol=inv.json(prefix+'protocol.json')
    require(report==outer['training_result'] and report['job']==expected and report['status']=='complete'
        and report['both_arms_completed'] is True and report['full_epochs_completed']==2
        and report['matched_completed_pairs']==1794 and report['paired_update_counts_equal'] is True
        and report['shared_prefix_checks']==report['hard_forward_parity_checks']==36
        and report['human_data_used'] is False and report['test_selection'] is False and report['human_fit_accepted'] is False,
        'Full paired work/fidelity/no-leakage scope differs')
    require(report['wall_seconds']<=job['wall_seconds']-job['save_reserve_seconds']
        and outer['notebook_wall_seconds']<=job['wall_seconds'],'Training/save time budget exceeded')
    checked_split(protocol);require(fingerprint(protocol)==report['protocol_sha256'],'Training protocol fingerprint differs')
    records=[json.loads(line) for line in inv.get(prefix+'paired_inputs.jsonl').read_text().splitlines() if line.strip()]
    counts=checked_pairs(protocol,records,report,inv.json(prefix+'input_audit_manifest.json'))
    resume=torch.load(inv.get(prefix+'resume.pt'),map_location='cpu',weights_only=False)
    require(resume['schema']=='paired_sg_stdp_training_resume_v1' and resume['job_sha256']==fingerprint(expected)
        and resume['protocol_sha256']==fingerprint(protocol) and resume['report']==report
        and resume['exact_resume_eligible'] is True and resume['cursor']['in_flight'] is None
        and resume['cursor']['completed_pairs']==1794 and resume['cursor']['epoch']==2,
        'Exact closed-pair recovery boundary differs')
    required={f'{arm}/best.net' for arm in ARMS}|{f'{arm}/best.json' for arm in ARMS}|{'sg/best.teacher.pt'}
    require(required<=set(resume['nomination_artifacts']),'Missing nominated recovery artifacts')
    for name,digest in resume['nomination_artifacts'].items():
        require(sha(inv.get(prefix+name))==digest,'Nominated recovery artifact changed')
    results={};initial_state=None;models={}
    for arm in ARMS:
        models[arm]={}
        for name in ('initial','best','last'):
            model,meta,tensors,zero=load_physical(inv,prefix+arm+'/'+name,job,initial_state)
            require(meta['protocol_sha256']==report['protocol_sha256'],'Physical checkpoint belongs to another TRAIN schedule')
            if initial_state is None:
                initial_state=tensors
                require(state_sha256(model)==job['initial_identity']['parameter_sha256'],'Initial physical SNN differs')
            if name=='initial':require(state_sha256(model)==job['initial_identity']['parameter_sha256'],'Arms start from different SNNs')
            models[arm][name]=(model,meta)
        best_model,best=models[arm]['best'];last_model,last=models[arm]['last']
        results[arm]=dict(nomination(report,arm,best),parameter_sha256=state_sha256(best_model),checkpoint_sha256=best['weight_sha256'],
            checkpoint_path=str(inv.get(prefix+arm+'/best.net')),metadata_path=str(inv.get(prefix+arm+'/best.json')),
            conv3_changed=not torch.equal(best_model.conv3.weight.detach(),initial_state['conv3.weight']),zero_control=zero)
    skips=sum(bool(r['metrics']['sg'].get('zero_input',False)) for r in records)
    sg_state=checked_sg_state(resume['sg'],models['sg']['last'][0],job,counts['sg']['updates'],skips)
    best_epoch=models['sg']['best'][1]['epoch'];best_pairs=records[:best_epoch*897]
    best_steps=sum(bool(r['metrics']['sg']['updated']) for r in best_pairs)
    best_skips=sum(bool(r['metrics']['sg'].get('zero_input',False)) for r in best_pairs)
    checked_sg_state(torch.load(inv.get(prefix+'sg/best.teacher.pt'),map_location='cpu',weights_only=False),
        models['sg']['best'][0],job,best_steps,best_skips)
    policy=MultiWinnerLearning(models['stdp']['last'][0],np.asarray(report['channel_teaching_mapping']),ap=.0004,an=-.0003,use_stabilizer=False)
    _validate_policy_payload(policy,resume['stdp_policy'],models['stdp']['last'][0].conv3.weight.detach())
    require(all(torch.equal(v,resume['stdp_model'][k]) for k,v in models['stdp']['last'][0].state_dict().items()),'Saved STDP recovery state differs')
    result=dict(schema='verified_paired_conv3_training_artifacts_v1',status='verified_artifacts_and_physical_inference',
        ref=job['kernel_slug'],version=1,task='3class',jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),inventory_sha256=sha(inv.path),
        code_sha256=sha(__file__),source_bundle_sha256=job['bundle_sha256'],report_sha256=sha(inv.get(prefix+'report.json')),
        protocol_sha256=fingerprint(protocol),completed_pairs=1794,full_epochs=2,counts=counts,baseline_diagnostic=report['baseline_diagnostic'],arms=results,
        raw_human_data_used=False,test_nomination=False,weights_were_trained=True,frozen_Conv1_2=True,thresholds_unchanged=True,
        CPU_zero_input_and_geometry_checks=6,closed_pair_recovery_state_verified=True,actual_GPU_resume_parity_tested=False,
        recorded_optimizer_state=sg_state,recorded_Torch_version=outer['torch']['version'],audit_Torch_version=torch.__version__,
        training_diagnostic_scores_independently_recomputed=False,human_fit_accepted=False,goal_complete=False,
        limitation='Reported visual TRAIN Ridge diagnostics audited for coverage/ranking only. Full independent feature and connector validation is required before downstream model comparison. No human fit or biological equivalence between SG and STDP is claimed.')
    output.mkdir(parents=True);write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=review(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],completed_pairs=r['completed_pairs'],nominations={k:v['epoch'] for k,v in r['arms'].items()})))
