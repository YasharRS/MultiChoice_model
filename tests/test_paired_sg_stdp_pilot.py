"""Paired input, budget and real recovery-plumbing tests; no training job."""
from collections import Counter
from copy import deepcopy
import ast,hashlib,io,json,random
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from SpykeTorch import snn,functional as sf
from vision import paired_sg_stdp_training as driver
from vision.research_training import Inputs,split_sources
from vision.multiwinner_learning import MultiWinnerLearning
from tools.prepare_paired_sg_stdp_pilot import physical_parent,vision_bundle,execution,START_CHECKPOINT,SETTINGS,DRIVER,SURROGATE


def same(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert set(a)==set(b)
        for key in a:same(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b


def test_full_fit_split_balances_all_six_conditions_and_keeps_source_order_paired():
    rows=[dict(source_id=f'{c}/{i}',label=c) for c in range(3) for i in range(374)]
    fit,held=split_sources(rows,3,0)
    assert len(fit)==897 and len(held)==225
    assert {r['source_id'] for r in fit}.isdisjoint({r['source_id'] for r in held})
    for epoch in (0,1):
        first=driver.epoch_plan(fit,epoch);second=driver.epoch_plan(fit,epoch)
        assert first==second and len(first)==897 and len({r['source_id'] for r in first})==897
        counts=Counter((r['label'],r['noise_level']) for r in first)
        assert set(counts)=={(c,n) for c in range(3) for n in driver.LEVELS}
        assert set(counts.values())=={49,50}
    with pytest.raises(ValueError):driver.epoch_plan(fit,2)


def test_audited_inputs_preserve_original_pixel_recipe_spikes_and_mask_seeds(tmp_path):
    rng=np.random.default_rng(12);pixels=rng.integers(0,255,(32,32,3),dtype=np.uint8)
    mask=np.zeros((32,32),np.uint8);mask[3:29,3:29]=255
    image=tmp_path/'image.png';mpath=tmp_path/'image-map.png'
    Image.fromarray(pixels).save(image);Image.fromarray(mask).save(mpath)
    row=dict(source_id='cow/toy',label=0,path=str(image),mask=str(mpath),original_manifest_path=str(image))
    old=Inputs('gray_background',42);new=driver.AuditedInputs('gray_background',42)
    spikes,label,audit=old(row,.68,0);actual,alabel,record=new(row,.68,0)
    assert torch.equal(spikes,actual) and label==alabel==0
    assert all(record[key]==value for key,value in audit.items())
    assert len(record['encoded_sha256'])==len(record['selected_mask_sha256'])==len(record['spike_input_sha256'])==64
    assert new(row,.68,0)[2]==record
    later=new(row,.68,1)[2]
    assert record['derived_seed']!=later['derived_seed'] and record['encoded_sha256']!=later['encoded_sha256']
    assert len(new.audit_records)==2 and new.hashes==old.hashes


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__();self.conv1=nn.Linear(1,1,bias=False);self.conv2=nn.Linear(1,1,bias=False)
        self.conv3=snn.Convolution(1,400,1,.5,0.);self.k3=8;self.r3=1
        self.conv3_channel_thresholds=torch.full((400,),.1)
        self.requires_grad_(False)
    def _layers(self,spikes,stop_layer=3,training=False):
        wave2=spikes.float();inputs=sf.pad(sf.pooling(wave2,2,2),(2,2,2,2));raw=self.conv3(inputs)
        thresholded=torch.where(raw>self.conv3_channel_thresholds[None,:,None,None],raw,0.)
        return {2:(None,wave2,None),3:(raw,thresholded.sign(),thresholded)}


def test_shared_prefix_stdp_context_matches_preserved_full_context_exactly():
    model=ToyModel();policy=MultiWinnerLearning(model,np.arange(400)%3,use_stabilizer=False)
    for wave in (torch.zeros(3,1,4,4),torch.ones(3,1,4,4)):
        shared=sf.pad(sf.pooling(wave,2,2),(2,2,2,2))
        actual=driver.stdp_context_inputs(policy,shared);expected=policy.context(wave)
        for a,b in zip(actual[:3],expected[:3]):assert torch.equal(a,b)
        assert actual[3]==expected[3]


class FakeSG:
    """Small real Adam learner to test paired recovery, not SG mathematics.

    The separate full-geometry SG module tests cover its custom gradient and
    physical hard-forward parity; this fixture exercises complete driver state.
    """
    def __init__(self,model):
        self.model=model;self.model.conv3.weight.requires_grad_(True);self.head=nn.Parameter(torch.tensor(.2))
        self.optimizer=torch.optim.Adam([self.model.conv3.weight,self.head],lr=.0004);self.steps=0;self.skips=0
    def advance(self):
        self.optimizer.zero_grad();sample=random.random()+float(np.random.rand())+float(torch.rand(()))
        loss=((self.model.conv3.weight.mean()+self.head)-sample)**2;loss.backward();self.optimizer.step()
        with torch.no_grad():self.model.conv3.weight.clamp_(0,1)
        self.steps+=1
    def training_state(self):
        return dict(metadata=dict(step_count=self.steps,zero_input_skips=self.skips),model=deepcopy(self.model.state_dict()),
            head=self.head.detach().clone(),optimizer=deepcopy(self.optimizer.state_dict()))
    def load_training_state(self,state):
        self.model.load_state_dict(state['model']);self.head.data.copy_(state['head']);self.optimizer.load_state_dict(state['optimizer'])
        self.steps=state['metadata']['step_count'];self.skips=state['metadata']['zero_input_skips']


def components(base):
    models={a:deepcopy(base) for a in driver.ARMS};sg=FakeSG(models['sg'])
    policy=MultiWinnerLearning(models['stdp'],np.arange(400)%3,use_stabilizer=False)
    return models,sg,policy


def update_pair(sg,policy,label):
    sg.advance();inputs=torch.ones(2,1,1,1);potential=torch.zeros(2,400,1,1);potential[:,0]=1.
    policy.update_context(inputs,potential,potential.sign(),[(0,0,0)],label)


def recovery_fixture(completed,phase='training',validation_next_arm=0):
    base=ToyModel();models,sg,policy=components(base)
    for i in range(completed):update_pair(sg,policy,i%3)
    job=dict(fixed_channel_thresholds=dict(values=[.1]*400))
    protocol=dict(epochs=[[dict(position=i,label=i%3) for i in range(3)] for _ in range(2)])
    cursor=dict(epoch=0,next_position=completed,in_flight=None,completed_pairs=completed,phase=phase,
                epoch_start_totals={},validation_next_arm=validation_next_arm)
    report=dict(status='running',job=job,protocol_sha256=driver.fingerprint(protocol),baseline_diagnostic={},
        matched_completed_pairs=completed,full_epochs_completed=0,channel_teaching_mapping=policy.mapping.tolist(),
        channel_thresholds=job['fixed_channel_thresholds'],arms={a:dict(completed_presentations=completed,
            best_validation_key=[.5,.5],counts=dict(updates=completed)) for a in driver.ARMS})
    return base,models,sg,policy,job,protocol,cursor,report


def test_closed_pair_resume_preserves_real_optimizer_stdp_counters_rng_and_next_update():
    random.seed(5);np.random.seed(5);torch.manual_seed(5)
    base,models,sg,policy,job,protocol,cursor,report=recovery_fixture(1)
    payload=driver.capture_resume(job,protocol,models,sg,policy,cursor,report)
    preserved=deepcopy(payload)
    update_pair(sg,policy,2)
    expected=dict(sg=sg.training_state(),policy=driver.policy_state(policy),stdp=deepcopy(models['stdp'].state_dict()))
    rng_expected=(random.random(),float(np.random.rand()),float(torch.rand(())))
    # The snapshot must not alias the live CPU model or optimizer tensors.
    same(payload,preserved)
    newmodels,newsg,newpolicy=components(base)
    actual_cursor,actual_report=driver.restore_resume(payload,job,protocol,newmodels,newsg,newpolicy)
    assert actual_cursor==cursor and actual_report==report
    update_pair(newsg,newpolicy,2)
    same(expected,dict(sg=newsg.training_state(),policy=driver.policy_state(newpolicy),stdp=newmodels['stdp'].state_dict()))
    assert (random.random(),float(np.random.rand()),float(torch.rand(())))==rng_expected


def test_pending_validation_cursor_is_preserved_and_partial_states_are_recovery_only():
    base,models,sg,policy,job,protocol,cursor,report=recovery_fixture(3,'validation',1)
    payload=driver.capture_resume(job,protocol,models,sg,policy,cursor,report)
    m,s,p=components(base);restored,_=driver.restore_resume(payload,job,protocol,m,s,p)
    assert restored['phase']=='validation' and restored['validation_next_arm']==1 and restored['epoch_start_totals']=={}
    bad=deepcopy(payload);bad['cursor']['in_flight']=dict(next_arm=1)
    assert not driver.exact_resume_eligible(bad['cursor'],bad['report'])
    with pytest.raises(ValueError,match='closed-pair'):driver.restore_resume(bad,job,protocol,m,s,p)
    no_baseline=deepcopy(report);no_baseline.pop('baseline_diagnostic')
    assert not driver.exact_resume_eligible(cursor,no_baseline)


@pytest.mark.parametrize('damage',('frozen','policy_alias','policy_counter','rng','position','epoch_counter'))
def test_recovery_rejects_invalid_frozen_alias_counter_rng_and_rolls_back_both_arms(damage):
    base,models,sg,policy,job,protocol,cursor,report=recovery_fixture(1)
    payload=driver.capture_resume(job,protocol,models,sg,policy,cursor,report)
    if damage=='frozen':payload['stdp_model']['conv1.weight']+=1.
    elif damage=='policy_alias':payload['stdp_policy']['reward']['conv_layer.weight']+=.01
    elif damage=='policy_counter':payload['stdp_policy']['metadata']['winner_counts'][0]+=1
    elif damage=='rng':payload['rng']['numpy']='invalid'
    elif damage=='position':payload['cursor']['next_position']=2
    else:payload['cursor']['epoch_start_totals']={'images_class_0':999}
    m,s,p=components(base)
    before=dict(sg=s.training_state(),stdp=deepcopy(m['stdp'].state_dict()),policy=driver.policy_state(p),rng=driver.capture_rng())
    with pytest.raises((ValueError,TypeError)):driver.restore_resume(payload,job,protocol,m,s,p)
    after=dict(sg=s.training_state(),stdp=m['stdp'].state_dict(),policy=driver.policy_state(p),rng=driver.capture_rng())
    same(before,after)


def test_nominated_weights_are_hash_checked_and_never_replaced_on_resume(tmp_path):
    artifacts={}
    for arm in driver.ARMS:
        for name in ('initial','best'):
            for suffix in ('.net','.json','.conv1.pt','.conv2.pt','.conv3.pt'):
                key=f'{arm}/{name}{suffix}';path=tmp_path/key;path.parent.mkdir(exist_ok=True)
                path.write_bytes(('nominated-'+key).encode());artifacts[key]=hashlib.sha256(path.read_bytes()).hexdigest()
    teacher=tmp_path/'sg/best.teacher.pt';teacher.write_bytes(b'nominated teacher state')
    artifacts['sg/best.teacher.pt']=hashlib.sha256(teacher.read_bytes()).hexdigest()
    payload=dict(nomination_artifacts=artifacts);driver.verify_nomination_artifacts(tmp_path,payload)
    before={k:(tmp_path/k).read_bytes() for k in artifacts}
    (tmp_path/'sg/best.net').write_bytes(b'wrong initial substitution')
    with pytest.raises(ValueError,match='altered'):driver.verify_nomination_artifacts(tmp_path,payload)
    assert (tmp_path/'stdp/best.net').read_bytes()==before['stdp/best.net']
    assert (tmp_path/'sg/best.net').read_bytes()==b'wrong initial substitution' # Validation never overwrites files.


def test_input_provenance_is_merged_on_resume_and_newer_logs_are_preserved_not_truncated(tmp_path):
    from types import SimpleNamespace
    source=dict(source_id='cow/toy',source_sha256='a'*64,mask_sha256='b'*64)
    record=dict(source_id='cow/toy',spec=dict(level=.68,mode='cumulative',seed=42),
        encoded_sha256='c'*64,selected_mask_sha256='d'*64,spike_input_sha256='e'*64)
    value=dict(hashes={'cow/toy':dict(source_sha256='a'*64,mask_sha256='b'*64)},audit_records={'cow/toy|0.68|0':record})
    log=tmp_path/'paired_inputs.jsonl';log.write_text('saved paired row\n')
    payload=dict(input_provenance=value,input_provenance_sha256=driver.fingerprint(value),
        paired_input_log=dict(bytes=log.stat().st_size,sha256=driver.file_sha256(log)))
    loader=SimpleNamespace(hashes={},audit_records={});driver.restore_input_provenance(loader,payload,dict(source_hashes=[source]),tmp_path)
    assert loader.hashes==value['hashes'] and loader.audit_records==value['audit_records']
    loader.hashes['cow/new']={'extra':'new rows merge without erasing saved history'}
    assert 'cow/toy' in loader.hashes and 'cow/new' not in payload['input_provenance']['hashes']
    log.write_text('saved paired row\nnewer unsaved row\n')
    with pytest.raises(ValueError,match='log changed'):driver.restore_input_provenance(loader,payload,dict(source_hashes=[source]),tmp_path)
    assert log.read_text().endswith('newer unsaved row\n')


def test_builder_binds_same_physical_parent_thresholds_and_keeps_old_source_bytes(tmp_path):
    threshold=dict(values=[.1]*400,sha256=hashlib.sha256(np.full(400,.1,np.float32).tobytes()).hexdigest(),frozen_during_training=True)
    identity=dict(task='3class',classes=['cow','dog','horse'],checkpoint_sha256=START_CHECKPOINT,parameter_sha256='initial',
        profile='gray_background',model_settings=SETTINGS,channel_threshold_sha256=threshold['sha256'])
    capsule=dict(schema='prepared_frozen_case_evidence_v1',status='prepared',task='3class',case='physical_initial',
        classes=identity['classes'],identity=identity,human_data_included=False,test_training=False)
    meta=dict(task='3class',classes=identity['classes'],geometry=[30,400,15,15],preprocessing='gray_background',
        model_settings=SETTINGS,model_class='IncomingMassVisionModel',channel_thresholds=threshold)
    cp=tmp_path/'capsule.json';mp=tmp_path/'metadata.json';cp.write_text(json.dumps(capsule));mp.write_text(json.dumps(meta))
    actual,saved,binding=physical_parent(cp,mp)
    assert actual==identity and saved==threshold and binding['physical_capsule_sha256']==hashlib.sha256(cp.read_bytes()).hexdigest()
    capsule['identity']['profile']='v31_reference';cp.write_text(json.dumps(capsule))
    with pytest.raises(ValueError,match='same original|Same original'):physical_parent(cp,mp)
    files={n:b'preserved module' for n in ('vision/model.py','vision/research_training.py','vision/gray_noise.py',
        'vision/homeostatic_controls.py','vision/multiwinner_learning.py','vision/reward.py')}
    files.update({DRIVER:b'new driver',SURROGATE:b'new SG module'})
    for name,data in files.items():path=tmp_path/name;path.parent.mkdir(exist_ok=True);path.write_bytes(data)
    raw,source=vision_bundle(tmp_path)
    import zipfile
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert all(z.read(n)==data for n,data in files.items()) and z.testzip() is None
        assert set(source['retained_vision_files_sha256'])==set(files)-{DRIVER,SURROGATE}
    assert source['human_data_included'] is False and source['biologically_equivalent_learning_rules'] is False


def test_bounded_notebook_keeps_full_save_reserve_and_imports_only_new_driver():
    code=execution();ast.parse(code)
    assert 'from vision.paired_sg_stdp_training import run as run' in code
    assert "JOB['wall_seconds']-30" in code and "JOB['wall_seconds']-295" not in code
    assert "('complete','partial','partial_budget')" in code
    assert 'CPU-only Torch/environment' in code and 'no GPU training or silent CPU fallback' in code
