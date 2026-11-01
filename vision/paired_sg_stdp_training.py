"""Bounded, paired Conv3 surrogate-gradient / class-modulated STDP pilot.

Each visual TRAIN source is presented once per epoch, cycling clean plus five
noise levels within each class. Both arms consume the exact same prepared
input before the next source. No TEST or human outcome nominates a checkpoint;
the SG teaching head is never a Wang connector or the nomination readout.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from datetime import datetime,timezone
import hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from SpykeTorch import functional as sf
from .balanced_retraining import layer_hash,unique_cpu_state,zero_control,diagnostic_key
from .checkpoints import load_evaluation_checkpoint,state_sha256,file_sha256
from .config import get_task,resolve_roots
from .homeostatic_controls import IncomingMassVisionModel
from .multiwinner_learning import MultiWinnerLearning
from .research_training import Inputs,training_sources,split_sources,balanced_subset,features,diagnostic,save_json
from .reward import assign_channels
from .training import BalancedInterleavedSampler
from .training_settings import configure_training_thresholds

LEVELS=(0.,.68,.74,.8,.86,.92)
ARMS=('sg','stdp')


def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def contract(job):
    if (job.get('tasks')!=['3class'] or job.get('family')!='paired_sg_stdp'
            or job.get('preprocessing')!='gray_background' or job.get('seed')!=0
            or job.get('max_epochs')!=2 or job.get('training_initial_model_settings')!=dict(conv1_t=5.,conv2_t=5.,conv3_t=10.)
            or job.get('noise_levels')!=list(LEVELS) or job.get('noise_seed')!=42
            or job.get('learning_rate')!=.0004 or job.get('kwta')!=8 or job.get('inhibition_radius')!=1
            or job.get('stdp_use_stabilizer') is not False or job.get('save_reserve_seconds')!=300
            or not 300<job.get('wall_seconds',0)<=3600 or job.get('frozen_layers')!=[1,2]
            or job.get('human_data_uploaded') is not False or job.get('test_selection') is not False):
        raise ValueError('Registered paired K3 original-physical Conv3-only pilot contract required')
    return job['training_initial_model_settings']


def epoch_plan(rows,epoch,*,seed=0):
    if epoch not in (0,1) or seed!=0 or not rows:raise ValueError('Two prespecified paired epochs and seed0 required')
    labels=[r['label'] for r in rows];sampler=BalancedInterleavedSampler(labels,seed);sampler.set_epoch(epoch)
    counts=Counter();result=[]
    for position,index in enumerate(sampler):
        label=int(rows[index]['label']);level=LEVELS[(counts[label]+epoch)%len(LEVELS)];counts[label]+=1
        result.append(dict(position=position,index=index,source_id=rows[index]['source_id'],label=label,noise_level=level,epoch=epoch))
    if len(result)!=len(rows) or len({r['source_id'] for r in result})!=len(rows):raise ValueError('Every fit source must occur once per epoch')
    return result


class AuditedInputs(Inputs):
    """Use the unchanged Inputs path and replay only its pixel recipe for hashes."""
    def __init__(self,profile,seed):
        super().__init__(profile,seed);self.audit_records={}

    def __call__(self,row,level,epoch=0):
        spikes,label,audit=super().__call__(row,level,epoch)
        from PIL import Image
        from .gray_noise import GrayNoise,corrupt,encode_jpeg
        with Image.open(row['path']) as image,Image.open(row['mask']) as mask:
            pixels,selected,replay=corrupt(image.convert('RGB'),np.asarray(mask.convert('L')),row['source_id'],
                GrayNoise(float(level),'cumulative',self.seed+epoch))
        if replay!=audit:raise ValueError('Audited input replay differs from preserved pixel recipe')
        encoded=encode_jpeg(pixels,95)
        recorded=dict(audit,encoded_sha256=hashlib.sha256(encoded).hexdigest(),
            selected_mask_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),
            spike_input_sha256=hashlib.sha256(spikes.contiguous().numpy().tobytes()).hexdigest())
        self.audit_records[f'{row["source_id"]}|{float(level):g}|{epoch}']=recorded
        return spikes,label,recorded


@torch.no_grad()
def stdp_context_inputs(policy,inputs):
    """Exact existing MultiWinnerLearning context after the shared frozen prefix."""
    model=policy.model;raw=model.conv3(inputs)
    threshold=model.conv3_channel_thresholds
    if threshold is None:raise ValueError('Fixed physical channel thresholds required')
    thresholded=torch.where(raw>threshold[None,:,None,None],raw,torch.zeros_like(raw))
    potential=sf.pointwise_inhibition(thresholded.clone());wave=potential.sign()
    winners=sf.get_k_winners(potential,model.k3,model.r3,wave)
    return inputs,potential,wave,winners


def policy_state(policy):
    return dict(metadata=policy.metadata(),reward=deepcopy(policy.reward.state_dict()),punish=deepcopy(policy.punish.state_dict()))


def restore_policy(policy,state):
    meta=state['metadata']
    if (meta['mapping']!=policy.mapping.tolist() or meta['kwta']!=8 or meta['use_stabilizer'] is not False
            or meta['ap']!=policy.ap or meta['an']!=policy.an):raise ValueError('STDP recovery teaching rule changed')
    policy.reward.load_state_dict(state['reward'],strict=True);policy.punish.load_state_dict(state['punish'],strict=True)
    policy.totals=Counter(meta['totals']);policy.winners=np.asarray(meta['winner_counts'],dtype=np.int64)
    policy.reward_factor=meta['reward_factor'];policy.punish_factor=meta['punish_factor']


def _validate_policy_payload(policy,state,weight):
    meta=state['metadata'];current=policy.metadata()
    fixed=('family','mapping','ap','an','anti_ap','anti_an','bounds','kwta','inhibition_radius','use_stabilizer',
        'plasticity_variant','teaching_signal','target_label_used_to_select_winners')
    if any(meta[key]!=current[key] for key in fixed):raise ValueError('STDP recovery rule/mapping changed')
    winners=np.asarray(meta['winner_counts'])
    if (winners.shape!=(400,) or winners.dtype.kind not in 'iu' or np.any(winners<0)
            or any(type(v) is not int or v<0 for v in meta['totals'].values())
            or any(not isinstance(meta[key],(int,float)) or not np.isfinite(meta[key]) or not 0<meta[key]<=1.05
                   for key in ('reward_factor','punish_factor'))):
        raise ValueError('Malformed STDP recovery counters or adaptive factors')
    if (int(winners.sum())!=meta['totals'].get('winner_updates',0)
            or meta['totals'].get('correct',0)+meta['totals'].get('wrong',0)!=int(winners.sum())):
        raise ValueError('STDP winner/update counters disagree')
    for name in ('reward','punish'):
        live=getattr(policy,name).state_dict();stored=state[name]
        if set(live)!=set(stored):raise ValueError('STDP recovery tensor keys changed')
        for key,tensor in live.items():
            value=stored[key]
            if not torch.is_tensor(value) or value.shape!=tensor.shape or value.dtype!=tensor.dtype or not bool(torch.isfinite(value).all()):
                raise ValueError('Malformed STDP recovery tensor')
            if key=='conv_layer.weight' and not torch.equal(value.cpu(),weight.cpu()):raise ValueError('STDP recovery weight alias differs')


def exact_resume_eligible(cursor,report):
    return (cursor.get('in_flight') is None and report.get('status')!='failed'
        and 'baseline_diagnostic' in report
        and all(report['arms'][a].get('best_validation_key') is not None for a in ARMS))


def capture_rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(rng):
    random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
    if rng['cuda']:
        if not torch.cuda.is_available():raise ValueError('CUDA recovery state cannot resume on CPU')
        torch.cuda.set_rng_state_all(rng['cuda'])


def capture_resume(job,protocol,models,sg,policy,cursor,report):
    closed=exact_resume_eligible(cursor,report)
    return dict(schema='paired_sg_stdp_training_resume_v1',job_sha256=fingerprint(job),protocol_sha256=fingerprint(protocol),
        exact_resume_eligible=closed,cursor=deepcopy(cursor),report=deepcopy(report),rng=capture_rng(),
        sg=sg.training_state(),stdp_model=deepcopy(unique_cpu_state(models['stdp'])),stdp_policy=policy_state(policy))


def restore_resume(payload,job,protocol,models,sg,policy):
    if (payload.get('schema')!='paired_sg_stdp_training_resume_v1' or not payload.get('exact_resume_eligible')
            or payload['job_sha256']!=fingerprint(job) or payload['protocol_sha256']!=fingerprint(protocol)
            or payload['cursor'].get('in_flight') is not None):
        raise ValueError('Only an unchanged closed-pair resume is exact; failed/in-flight states are recovery-only')
    cursor=payload['cursor'];report=payload['report']
    if (not exact_resume_eligible(cursor,report) or cursor.get('phase') not in ('training','validation')
            or type(cursor.get('epoch')) is not int or cursor['epoch'] not in (0,1,2)
            or type(cursor.get('completed_pairs')) is not int or cursor['completed_pairs']<0
            or type(cursor.get('next_position')) is not int or cursor['next_position']<0
            or cursor['validation_next_arm'] not in (0,1,2)
            or report['matched_completed_pairs']!=cursor['completed_pairs']
            or any(report['arms'][a]['completed_presentations']!=cursor['completed_pairs'] for a in ARMS)):
        raise ValueError('Recovery cursor/phase and matched completed-pair counts differ')
    epoch=cursor['epoch'];next_position=cursor['next_position'];plans=protocol['epochs']
    expected_pairs=sum(len(p) for p in plans[:epoch])+next_position
    if (len(plans)!=2 or epoch==2 and (next_position!=0 or cursor['phase']!='training')
            or epoch<2 and next_position>len(plans[epoch])
            or cursor['phase']=='validation' and next_position!=len(plans[epoch])
            or expected_pairs!=cursor['completed_pairs'] or report['full_epochs_completed']!=epoch
            or report.get('job')!=job or report.get('protocol_sha256')!=fingerprint(protocol)
            or report['channel_teaching_mapping']!=policy.mapping.tolist()
            or report['channel_thresholds']!=job['fixed_channel_thresholds']):
        raise ValueError('Recovery report, source-order position or model identity changed')
    totals=payload['stdp_policy']['metadata']['totals']
    if sum(totals.get(f'images_class_{c}',0) for c in range(3))!=cursor['completed_pairs']:
        raise ValueError('STDP presentation counters differ from matched pairs')
    start=cursor['epoch_start_totals']
    if start is None:
        if next_position!=0 or cursor['phase']!='training':raise ValueError('Missing in-progress epoch-start counters')
    else:
        if (not isinstance(start,dict) or any(type(v) is not int or v<0 or v>totals.get(key,0) for key,v in start.items())):
            raise ValueError('Invalid STDP epoch-start counters')
        previous=Counter(r['label'] for plan in plans[:epoch] for r in plan)
        if any(start.get(f'images_class_{c}',0)!=previous[c] for c in range(3)):
            raise ValueError('STDP epoch-start presentation counts differ from source order')
    presented=Counter(r['label'] for plan in plans[:epoch] for r in plan)
    if epoch<2:presented.update(r['label'] for r in plans[epoch][:next_position])
    if any(totals.get(f'images_class_{c}',0)!=presented[c] for c in range(3)):
        raise ValueError('STDP per-class presentation counters differ from source order')
    sg_meta=payload['sg']['metadata']
    if (sg_meta['step_count']!=report['arms']['sg']['counts'].get('updates',0)
            or sg_meta['step_count']+sg_meta['zero_input_skips']!=cursor['completed_pairs']):
        raise ValueError('SG optimizer/skip counters differ from paired presentation counts')
    live=models['stdp'].state_dict();stored=payload['stdp_model'];mutable=models['stdp'].conv3.weight.data_ptr();aliases={}
    if set(live)!=set(stored):raise ValueError('STDP recovery model keys differ')
    for key,tensor in live.items():
        value=stored[key]
        if not torch.is_tensor(value) or value.shape!=tensor.shape or value.dtype!=tensor.dtype or not bool(torch.isfinite(value).all()):
            raise ValueError('Malformed STDP model recovery tensor')
        pointer=tensor.data_ptr()
        if pointer in aliases and not torch.equal(value.cpu(),aliases[pointer].cpu()):raise ValueError('STDP model recovery aliases differ')
        aliases[pointer]=value
        if pointer==mutable:
            if bool(((value<0)|(value>1)).any()):raise ValueError('STDP recovery synapse outside[0,1]')
        elif not torch.equal(value.cpu(),tensor.cpu()):raise ValueError('STDP recovery changed a frozen tensor')
    _validate_policy_payload(policy,payload['stdp_policy'],stored['conv3.weight'])
    before=dict(sg=sg.training_state(),stdp=deepcopy(live),policy=policy_state(policy),rng=capture_rng())
    try:
        sg.load_training_state(payload['sg']);models['stdp'].load_state_dict(stored,strict=True)
        restore_policy(policy,payload['stdp_policy']);restore_rng(payload['rng'])
    except BaseException:
        sg.load_training_state(before['sg']);models['stdp'].load_state_dict(before['stdp'],strict=True)
        restore_policy(policy,before['policy']);restore_rng(before['rng']);raise
    return deepcopy(payload['cursor']),deepcopy(payload['report'])


def _save_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temporary);temporary.replace(path)


def verify_nomination_artifacts(output,payload):
    output=Path(output).resolve()
    required={f'{a}/{name}{suffix}' for a in ARMS for name in ('initial','best')
        for suffix in ('.net','.json','.conv1.pt','.conv2.pt','.conv3.pt')}
    required.add('sg/best.teacher.pt')
    if not required<=set(payload.get('nomination_artifacts',{})):
        raise ValueError('Recovery lacks original nominated checkpoint provenance')
    for name,digest in payload['nomination_artifacts'].items():
        path=(output/name).resolve()
        if not path.is_relative_to(output) or file_sha256(path)!=digest:
            raise ValueError('Original nominated checkpoint was altered or is missing')


def restore_input_provenance(loader,payload,protocol,output):
    value=payload['input_provenance']
    if fingerprint(value)!=payload['input_provenance_sha256']:raise ValueError('Recovery input provenance digest changed')
    source={r['source_id']:r for r in protocol['source_hashes']}
    for name,record in value['hashes'].items():
        if name not in source or any(record[key]!=source[name][key] for key in ('source_sha256','mask_sha256')):
            raise ValueError('Recovery consumed-source/mask provenance differs')
    for key,record in value['audit_records'].items():
        name,level,epoch=key.rsplit('|',2);level=float(level);epoch=int(epoch)
        if (name not in source or record['source_id']!=name or level not in LEVELS or epoch not in (0,1)
                or record['spec']['level']!=level or record['spec']['mode']!='cumulative' or record['spec']['seed']!=42+epoch
                or any(not isinstance(record[field],str) or len(record[field])!=64
                       for field in ('encoded_sha256','selected_mask_sha256','spike_input_sha256'))):
            raise ValueError('Recovery masked-input audit differs')
    log=payload['paired_input_log'];path=Path(output)/'paired_inputs.jsonl'
    if log is None:
        if path.exists() and path.stat().st_size:raise ValueError('Unexpected paired log after the saved boundary')
    elif not path.is_file() or path.stat().st_size!=log['bytes'] or file_sha256(path)!=log['sha256']:
        raise ValueError('Paired log changed after saved checkpoint; preserve it rather than silently truncating/repeating rows')
    loader.hashes=deepcopy(value['hashes']);loader.audit_records=deepcopy(value['audit_records'])


def run(job,output,started=None,*,resume=None):
    settings=contract(job)
    if not torch.cuda.is_available():raise RuntimeError('Actual CUDA required; no CPU training fallback')
    from .surrogate_conv3 import Conv3SurrogateLearner,lower_layer_inputs
    started=time.monotonic() if started is None else started;deadline=started+job['wall_seconds']-300
    output=Path(output)
    if resume is None and output.exists() and any(output.iterdir()):raise FileExistsError('New pilot output must be empty; resume is explicit')
    if resume is not None and (not output.is_dir() or Path(resume).resolve().parent!=output.resolve()):
        raise ValueError('Exact resume requires the original output folder and its nominated checkpoint files')
    output.mkdir(parents=True,exist_ok=True)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0);torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data,weights=resolve_roots();spec=get_task('3class');rows=training_sources(data,spec)
    if len(rows)!=1122:raise ValueError('Full original K3 visual TRAIN sources required')
    fit,validation=split_sources(rows,3,seed=0);probe=balanced_subset(fit,3,50,0)
    protocol=dict(schema='paired_sg_stdp_TRAIN_protocol_v1',training_sources=[r['source_id'] for r in fit],
        validation_sources=[r['source_id'] for r in validation],probe_sources=[r['source_id'] for r in probe],
        epochs=[epoch_plan(fit,e) for e in range(2)],noise_seed=42,levels=list(LEVELS),
        source_hashes=[dict(source_id=r['source_id'],source_sha256=file_sha256(r['path']),mask_sha256=file_sha256(r['mask'])) for r in rows],
        exposures='one presentation per fit source per epoch; per-class six-condition cycle, not six augmentations/source/epoch',
        validation='Same external clean-TRAIN event-count Ridge on fixed fit probe, full held-out TRAIN sources × six conditions; SG head never nominates',
        human_outcomes_used=False,test_used=False)
    if resume is None:save_json(output/'protocol.json',protocol)
    elif json.loads((output/'protocol.json').read_text())!=protocol:raise ValueError('Saved source/mask/order protocol changed')
    models={};origins={}
    for arm in ARMS:
        model=IncomingMassVisionModel();origin=load_evaluation_checkpoint(model,spec,weights,'cuda')
        if origin['checkpoint_sha256']!=job['expected_checkpoint_sha256']['3class'] or origin['parameter_sha256']!=job['initial_identity']['parameter_sha256']:
            raise ValueError('Exact original physical starting checkpoint differs')
        configure_training_thresholds(model,settings)
        threshold=model.configure_channel_thresholds(saved=job['fixed_channel_thresholds']['values'])
        if threshold!=job['fixed_channel_thresholds']:raise ValueError('Saved initial physical threshold identity differs')
        # This is an INITIAL-state fidelity check, never threshold adaptation.
        expected=torch.minimum(model.conv3.weight.detach().double().flatten(1).sum(1)*.5,
            torch.full((400,),10.,device='cuda',dtype=torch.float64)).float()
        if not torch.equal(expected,model.conv3_channel_thresholds):raise ValueError('Fixed thresholds do not reproduce original INITIAL masses')
        model.eval();models[arm]=model;origins[arm]=origin
    if state_sha256(models['sg'])!=state_sha256(models['stdp']):raise ValueError('Paired arms must start from identical Conv1–3')
    frozen={str(i):layer_hash(models['sg'],i) for i in (1,2)};loader=AuditedInputs('gray_background',42)
    report=dict(schema='paired_sg_stdp_training_v1',status='starting',job=job,protocol_sha256=fingerprint(protocol),
        checkpoint_origin=origins,initial_parameter_sha256=state_sha256(models['sg']),frozen_layers=frozen,
        model_settings=settings,channel_thresholds=job['fixed_channel_thresholds'],arms={a:dict(epochs=[],completed_presentations=0,counts={}) for a in ARMS},
        matched_completed_pairs=0,full_epochs_completed=0,training_sources=len(fit),validation_sources=len(validation),
        shared_prefix_checks=0,hard_forward_parity_checks=0,geometry=[30,400,15,15],
        snn_training=True,human_data_used=False,test_selection=False,human_fit_accepted=False,sg_is_biologically_equivalent_to_stdp=False,
        teacher_head_scope='SG learning/diagnostic only; not exported as Wang probabilities or used to nominate weights')
    cursor=dict(epoch=0,next_position=0,in_flight=None,completed_pairs=0,phase='training',
        epoch_start_totals=None,validation_next_arm=0);policy=None;sg=None;best={a:None for a in ARMS}
    last_save=time.monotonic();audits=output/'paired_inputs.jsonl';progress_path=output/'progress.json'
    def progress(**details):
        p=dict(task='3class',family='paired_sg_stdp',measured_at=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,deadline-time.monotonic()),
            matched_completed_pairs=cursor['completed_pairs'],**details)
        save_json(progress_path,p);print('VISION_TRAIN '+json.dumps(p,separators=(',',':')),flush=True)
    def snapshot(arm,name,extra):
        model=models[arm];prefix=output/arm/name;state=unique_cpu_state(model);_save_torch(prefix.with_suffix('.net'),state)
        for i in (1,2,3):_save_torch(prefix.with_name(prefix.name+f'.conv{i}.pt'),getattr(model,f'conv{i}').weight.detach().cpu())
        if arm=='sg' and sg is not None:_save_torch(prefix.with_name(prefix.name+'.teacher.pt'),sg.training_state())
        metadata=dict(task='3class',classes=list(spec.classes),family='surrogate_gradient' if arm=='sg' else 'multiwinner_class_modulated',
            preprocessing='gray_background',geometry=[30,400,15,15],model_class='IncomingMassVisionModel',model_settings=settings,
            channel_thresholds=job['fixed_channel_thresholds'],frozen_layers=frozen,weight_sha256=file_sha256(prefix.with_suffix('.net')),
            parameter_sha256=state_sha256(model),cursor=deepcopy(cursor),protocol_sha256=fingerprint(protocol),
            checkpoint_nomination='visual TRAIN validation only; no human-fit acceptance',**extra)
        save_json(prefix.with_suffix('.json'),metadata)
    def seal():
        for model in models.values():
            if any(layer_hash(model,i)!=frozen[str(i)] for i in (1,2)) or model.channel_threshold_metadata()!=job['fixed_channel_thresholds']:
                raise ValueError('Frozen lower layers or fixed physical thresholds changed')
        if sg is not None:sg.assert_frozen()
    def recovery():
        if policy is not None and sg is not None:
            payload=capture_resume(job,protocol,models,sg,policy,cursor,report)
            payload['nomination_artifacts']={p.relative_to(output).as_posix():file_sha256(p)
                for arm in ARMS for p in (output/arm).glob('*') if p.is_file() and (p.name.startswith('best.') or p.name.startswith('initial.'))}
            payload['input_provenance']=dict(hashes=deepcopy(loader.hashes),audit_records=deepcopy(loader.audit_records))
            payload['input_provenance_sha256']=fingerprint(payload['input_provenance'])
            payload['paired_input_log']=dict(bytes=audits.stat().st_size,sha256=file_sha256(audits)) if audits.exists() else None
            _save_torch(output/'resume.pt',payload)
    try:
        payload=None
        if resume is None:
            for arm in ARMS:
                report['arms'][arm]['zero_control']=zero_control(models[arm]);snapshot(arm,'initial',dict(trained=False))
                snapshot(arm,'best',dict(trained=False,nomination_status='baseline retained; validation pending'))
            x,y=features(models['stdp'],loader,probe,0.,deadline,progress)
            if float(np.mean(x.sum(axis=1)==0))>.5:raise RuntimeError('Clean TRAIN prefix is mostly silent; pilot stops without artificial spikes')
            mapping=assign_channels(np.stack([x[y==c].mean(axis=0) for c in range(3)]),0)
        else:
            payload=torch.load(resume,map_location='cpu',weights_only=False)
            verify_nomination_artifacts(output,payload)
            restore_input_provenance(loader,payload,protocol,output)
            mapping=np.asarray(payload['stdp_policy']['metadata']['mapping'],dtype=np.int64)
        policy=MultiWinnerLearning(models['stdp'],mapping,ap=.0004,an=-.0003,use_stabilizer=False)
        sg=Conv3SurrogateLearner(models['sg'],classes=tuple(spec.classes),learning_rate=.0004,seed=0,
            surrogate_slope=10.,grad_clip_norm=1.,preprocessing='gray_background',parent_identity=job['initial_identity'])
        report['channel_teaching_mapping']=mapping.tolist();report['sg_training']=sg.metadata()
        if payload is None:
            baseline=diagnostic(models['stdp'],loader,probe,validation,deadline,progress)
            report['baseline_diagnostic']=baseline
            for arm in ARMS:
                best[arm]=diagnostic_key(baseline);report['arms'][arm]['best_validation_key']=list(best[arm])
                snapshot(arm,'best',dict(trained=False,diagnostic=baseline,epoch=0))
        else:
            cursor,report=restore_resume(payload,job,protocol,models,sg,policy);best={a:tuple(report['arms'][a]['best_validation_key']) for a in ARMS}
        report['status']='running';pair_times=[];last_progress=0.
        for epoch in range(cursor['epoch'],2):
            scheduled=protocol['epochs'][epoch];begin=cursor['next_position'] if cursor['epoch']==epoch else 0
            if cursor['epoch_start_totals'] is None:cursor['epoch_start_totals']=dict(policy.totals)
            before=Counter(cursor['epoch_start_totals']);epoch_tick=time.monotonic()
            for position in range(begin,len(scheduled)):
                if deadline-time.monotonic()<max(20.,max(pair_times,default=0.)*1.5):raise TimeoutError('No time for another complete paired update; recovery/save reserve retained')
                tick=time.monotonic();item=scheduled[position];spikes,label,audit=loader(fit[item['index']],item['noise_level'],epoch)
                if label!=item['label']:raise ValueError('Paired source/noise/label schedule changed')
                spikes=spikes.to('cuda');inputs=lower_layer_inputs(models['sg'],spikes)
                context=stdp_context_inputs(policy,inputs)
                # Representative parity checks are performed before updating
                # either model, including the actual STDP winner selection.
                if position==0 or (position<18):
                    expected_context=policy.context(spikes)
                    if (any(not torch.equal(a,b) for a,b in zip(context[:3],expected_context[:3]))
                            or context[3]!=expected_context[3]):raise ValueError('Shared-prefix STDP route differs from preserved full context')
                    with torch.no_grad():
                        hard=sg.forward_inputs(inputs).events;actual=models['sg'].extract_conv3(spikes).events
                    if not torch.equal(hard,actual):raise ValueError('SG hard forward differs from exact frozen/current SNN route')
                    report['shared_prefix_checks']+=1;report['hard_forward_parity_checks']+=1
                order=ARMS if cursor['completed_pairs']%2==0 else ARMS[::-1]
                cursor.update(epoch=epoch,next_position=position,in_flight=dict(item=item,arm_order=list(order),next_arm=0,input=audit))
                metrics={}
                for arm in order:
                    if arm=='sg':metrics[arm]=sg.step_inputs(inputs,label)
                    else:
                        counts=Counter(policy.totals);choice=policy.update_context(*context,label)
                        metrics[arm]=dict(choice=int(choice),updated=policy.totals['winner_updates']>counts['winner_updates'],
                            winner_updates=policy.totals['winner_updates']-counts['winner_updates'],silence=not context[3])
                    cursor['in_flight']['next_arm']+=1
                cursor.update(next_position=position+1,in_flight=None,completed_pairs=cursor['completed_pairs']+1)
                for arm in ARMS:
                    entry=report['arms'][arm];entry['completed_presentations']+=1;counts=Counter(entry['counts'])
                    counts[f'class_{label}']+=1;counts[f'class_{label}_noise_{item["noise_level"]:g}']+=1
                    counts['updates']+=int(metrics[arm]['updated'])
                    counts['silence']+=int(metrics[arm]['events']==0 if arm=='sg' else metrics[arm]['silence'])
                    if arm=='sg':
                        counts[f'loss_sum_class_{label}']+=float(metrics[arm].get('loss',0.))
                        counts[f'gradient_norm_sum_class_{label}']+=float(metrics[arm].get('gradient_norm_before_clip',0.))
                    entry['counts']=dict(counts)
                with audits.open('a',encoding='utf-8') as stream:stream.write(json.dumps(dict(item,input=audit,arm_order=list(order),metrics=metrics),allow_nan=False)+'\n')
                report['matched_completed_pairs']=cursor['completed_pairs'];pair_times.append(time.monotonic()-tick)
                if (position+1)%25==0:seal()
                if time.monotonic()-last_progress>=10:
                    progress(phase='paired_conv3_training',epoch=epoch+1,done=position+1,total=len(scheduled),arms=report['arms'],metrics=metrics)
                    last_progress=time.monotonic()
                if (position+1)%100==0 or time.monotonic()-last_save>=90:
                    for arm in ARMS:snapshot(arm,'last',dict(partial_epoch=True,trained=True))
                    save_json(output/'report.json',report);recovery();last_save=time.monotonic()
            if cursor['phase']=='training':
                policy.adapt(dict(policy.totals-before));seal();cursor.update(phase='validation',validation_next_arm=0)
            for arm_index in range(cursor['validation_next_arm'],len(ARMS)):
                arm=ARMS[arm_index]
                measure=diagnostic(models[arm],loader,probe,validation,deadline,progress);key=diagnostic_key(measure)
                report['arms'][arm]['epochs'].append(dict(epoch=epoch+1,diagnostic=measure,wall_seconds=time.monotonic()-epoch_tick))
                if key>best[arm]:best[arm]=key;snapshot(arm,'best',dict(trained=True,diagnostic=measure,epoch=epoch+1))
                report['arms'][arm]['best_validation_key']=list(best[arm]);snapshot(arm,'last',dict(trained=True,diagnostic=measure,partial_epoch=False))
                cursor['validation_next_arm']=arm_index+1;recovery()
            cursor.update(epoch=epoch+1,next_position=0,phase='training',epoch_start_totals=None,validation_next_arm=0)
            report['full_epochs_completed']=epoch+1
            save_json(output/'report.json',report);recovery()
        report['status']='complete'
    except TimeoutError as exc:report.update(status='partial_budget',reason=str(exc))
    except Exception as exc:report.update(status='failed',error=type(exc).__name__+': '+str(exc));raise
    finally:
        seal()
        for arm in ARMS:
            report['arms'][arm]['best_validation_key']=None if best[arm] is None else list(best[arm])
            snapshot(arm,'last',dict(trained=report['arms'][arm]['completed_presentations']>0,partial=report['status']!='complete'))
        report.update(wall_seconds=time.monotonic()-started,paired_update_counts_equal=len({report['arms'][a]['completed_presentations'] for a in ARMS})==1,
            both_arms_completed=report['status']=='complete' and report['full_epochs_completed']==2,
            in_flight_recovery_only=cursor['in_flight'] is not None,all_lower_layers_unchanged=True,
            exact_resume_eligible=exact_resume_eligible(cursor,report) and policy is not None and sg is not None)
        save_json(output/'consumed_sources.json',loader.hashes);save_json(output/'input_audit_manifest.json',loader.audit_records)
        save_json(output/'report.json',report);recovery()
    return report
