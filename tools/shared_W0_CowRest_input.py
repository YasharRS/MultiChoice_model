"""Authenticate the fixed human-supervised W0 shared head and raw input values."""
import hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
from tools.filtered_wang_native import require
from tools import shared_W0_CowRest_wang_native as native
def pin(p):
    p=Path(p).resolve();raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def read(p):return json.loads(Path(p).read_bytes())
def checked(p):
    require(pin(p['path'])['sha256']==p['sha256'],'Input changed');return Path(p['path'])
def encoded(value):return json.dumps(value,sort_keys=True,allow_nan=False).encode()
def digest(value):return hashlib.sha256(value).hexdigest()
def domain(candidate,gain):
    widths=np.diff(np.rint(np.linspace(500,10500,31)))/np.diff(np.rint(np.linspace(500,5500,31)))
    scheduled=candidate*gain*widths[None,:,None]
    require(candidate.shape==(720,30,4) and candidate.dtype==np.float64 and np.isfinite(scheduled).all() and scheduled.min()>=0 and scheduled.max()*.0001<1.,'Full raw sensory domain required')
    return dict(shape=[720,30,4],dtype='float64',gain_hz=gain,dt_ms=.1,stimulus_ms=[50.,550.],simulation_ms=3000.,
        preserved_original_expected_dose=True,dose_width_ratios=widths.tolist(),maximum_step_probability=float(scheduled.max()*.0001),
        class_gains=[0.,0.,0.,0.],image_or_noise_normalization=False,zero_sensory_offset=True)
def load_export(path):
    path=Path(path).resolve();m=read(path);identity=m['identity']
    require(m['schema']=='local_shared_W0_CowRest_native_input_export_v1' and not m['accepted'] and not m['raw_human_rows_or_targets_exported'] and not m['per_image_fitted_parameters'],'Explicit unaccepted shared supervised export required')
    require(digest(encoded(identity))==m['input_identity_sha256'],'Input identity changed')
    probe=dict(schema=native.REQUEST_SCHEMA,task='4class',mode=native.MODE,accepted=False,repeat_ids=[0],roles=['reference','candidate'],input_identity=identity,
        input_identity_sha256=m['input_identity_sha256'],paired_plan_sha256=identity['paired_plan'],geometry_sha256=identity['geometry']['geometry_sha256'],
        protocol_sha256=identity['native_protocol']['protocol_sha256'],registration_sha256='0'*64,ref='local-only/w0-cowrest',version_number=1)
    native.validate_request(probe)
    require(set(m['payloads'])=={'original_technical_evidence','candidate_DATA_evidence','candidate_shared_head'},'Unexpected exported payload')
    payloads={}
    for key,name in [('original_technical_evidence','original_technical_evidence.npz'),('candidate_DATA_evidence','candidate_DATA_evidence.npy'),('candidate_shared_head','candidate_shared_head.npy')]:
        p=checked(m['payloads'][key]);require(p.resolve()==path.parent/name,'Model payload escaped the export');payloads[key]=p
    technical=payloads['original_technical_evidence'].read_bytes()
    require(digest(technical)==identity['original_technical_evidence'] and pin(payloads['candidate_DATA_evidence'])['sha256']==identity['candidate_evidence'] and pin(payloads['candidate_shared_head'])['sha256']==identity['candidate_head'],'Model file hashes changed')
    review=read(checked(m['pins']['independent_fit_review']));fit=read(checked(review['producer_report']));action=read(checked(m['pins']['input_action_review']))
    require(review['status']==action['status']=='passed' and review['qualified'] and review['qualified_folds']==5 and not review['accepted'] and not action['accepted'],'Fixed current direction lacks independent proof')
    require(fit['candidate_head']['sha256']==identity['candidate_head'] and fit['candidate_evidence']['sha256']==identity['candidate_evidence'],'Exported weights differ from the reviewed numerical fit')
    direction=read(checked(m['pins']['direction']));require(m['pins']['direction']['sha256']==identity['direction'] and direction['b']==[-1.,3.,-1.,-1.],'One fixed CowRest direction required')
    phi=np.load(checked(m['pins']['feature_array']),allow_pickle=False)
    with np.load(checked(m['pins']['base_head']),allow_pickle=False) as z:w=np.array(z['weights'],dtype=np.float64)
    head=np.load(payloads['candidate_shared_head'],allow_pickle=False);candidate=np.load(payloads['candidate_DATA_evidence'],allow_pickle=False)
    require(phi.shape==(720,30,256) and w.shape==head.shape==(256,4),'W0 frozen feature/head dimensions changed')
    a,b=np.array(direction['a']),np.array(direction['b']);require(np.array_equal(w+a[:,None]*b,head) and np.array_equal(np.maximum(phi@head,0.),candidate),'Every candidate input must come from the same shared weights')
    with np.load(io.BytesIO(technical),allow_pickle=False) as z:original=np.array(z['input_evidence']);index=np.array(z['index']);gain=float(z['gain_hz'])
    require(np.array_equal(index,np.arange(720)) and np.max(np.abs(np.maximum(phi@w,0.)-original))<=1e-12,'Original technical input cannot be relabeled or replaced')
    require(gain==identity['gain_hz'] and digest(index.tobytes())==identity['original_index_canonical_int64_sha256'],'Original index/gain changed')
    require(native.array_sha256(candidate)==identity['candidate_evidence_canonical_float64_C_order_sha256'] and digest(head.tobytes())==identity['candidate_head_canonical_float64_C_order_sha256'],'Canonical model arrays changed')
    with zipfile.ZipFile(checked(m['pins']['original_capsule'])) as z:require(z.read('final_wang_frozen_inputs/evidence.npz')==technical,'Original technical payload is not byte exact')
    plan=read(checked(m['pins']['paired_plan']));samples=read(checked(m['pins']['feature_plan']))['features']['samples']
    require(digest(encoded(plan))==identity['paired_plan'] and len(samples)==720,'Original physical schedule changed')
    items=[x for batch in plan['repeats'][0]['batches'] for x in batch if x is not None]
    require(len(items)==720 and {x['index'] for x in items}==set(range(720)) and all(all(x[k]==samples[x['index']][k] for k in ['source_id','noise_level','label']) for x in items),'Image/source/noise alignment changed')
    require(domain(candidate,gain)==m['full_schedule_domain'] and np.array_equal(np.zeros((1,256))@head,np.zeros((1,4))),'Zero/dose domain changed')
    return dict(manifest_pin=pin(path),manifest=m,identity=identity,input_identity_sha256=m['input_identity_sha256'],plan=plan,
        original_evidence=original,candidate_evidence=candidate,gain_hz=gain,domain=m['full_schedule_domain'])
