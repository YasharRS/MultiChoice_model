"""Pinned-source/synthetic audit of the reference input encoder, not a model fit.

Establish what the binary rank code preserves at FIXED post-DoG support/order.
DoG thresholding can still respond to absolute intensity. Neither raw images
nor human outcomes are read and no alternative encoder is proposed as a winner.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import write_json
from tools.protected_kinetic_api import read,bind,sha,BASE

REG=ROOT/'research/LATENCY_ENCODER_INFORMATION_AUDIT_20261104_v30.json'
COMMIT='aa302c77cb61de6ec64e40927313137a9855ec6a'


def sources():
    import importlib.util
    spec=importlib.util.find_spec('SpykeTorch');package=Path(spec.origin).parent
    paths=list(package.parent.glob('*SpykeTorch*.dist-info/direct_url.json'))
    if len(paths)!=1:raise ValueError('One installed pinned dependency origin required')
    origin=read(paths[0])
    if origin['vcs_info']['commit_id']!=COMMIT or origin['url']!='https://github.com/miladmozafari/SpykeTorch.git':
        raise ValueError('Reference encoder dependency changed')
    return dict(preprocessing=bind(ROOT/'vision/preprocessing.py'),utils=bind(package/'utils.py'),
                functional=bind(package/'functional.py'),dependency_origin=bind(paths[0]),source_program=bind(Path(__file__)))


def register():
    if REG.exists():raise FileExistsError('Preserve prospective source/synthetic audit')
    value=dict(schema='prospective_pinned_latency_encoder_information_audit_v30',status='registered_before_synthetic_measurements',
        recorded_at=datetime.now(timezone.utc).isoformat(),source=sources(),
        question='Atfixedpositivepost-DoGsupport andstrictordering, doesbinary30binencodingretain absoluteintensity oronlyrank/support? Verify ordinary/sparse/zero cases andeventdifferencing independently.',
        predictions='Strictlyincreasingpositivevalue transformations preservebinaryrankcode; positive-support orspatialrankchangesmayalterit. Almostequalfirst-event counts perbin arewithinimage,not constanttotalacrossimages.',
        limitation='Not a fullraw-image ornoise invariance test: DoGthreshold50 changespositive support,localcontrastnormalization changesvalues,andnoise changespixels/support/order. Syntheticinvariance doesnot establish a human-fit bottleneck,justify SNNretraining orqualify a newpreprocessing model.',
        next='Only if neededaftercurrentactualnative comparison, assess originalownTRAIN stimulus-strength versus Conv3/behavior transfer before any newencoder/extraction. No heldoutcome-guided change.',
        actual_images_read=0,human_outcomes_read=False,SNN_weights_loaded=False,SNN_training=False,Wang_simulations=0,new_human_fits=0,goal_complete=False)
    write_json(REG,value);return value


def numpy_reference(values,bins=30):
    import numpy as np
    x=np.asarray(values);flat=x.reshape(-1);positive=np.flatnonzero(flat>0)
    order=positive[np.argsort(-flat[positive],kind='stable')]
    result=np.zeros((bins,flat.size),np.uint8)
    chunk=len(order)//bins if len(order)>=bins else 1
    for t in range(bins):result[t,order[:min(len(order),(t+1)*chunk)]]=1
    return result.reshape((bins,)+x.shape[1:])


def run(output):
    import numpy as np
    import torch
    from vision.preprocessing import safe_latency
    from SpykeTorch import functional as sf
    torch.set_num_threads(1)
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each synthetic audit attempt')
    reg=read(REG)
    if sources()!=reg['source']:raise ValueError('Registered reference source changed')
    output.mkdir(parents=True);tick,cpu=time.monotonic(),time.process_time()
    base=torch.arange(1,289,dtype=torch.float32).reshape(1,2,12,12)/10
    sparse=torch.zeros_like(base);sparse.reshape(-1)[:17]=torch.arange(1,18,dtype=torch.float32)
    fewer=base.clone();fewer.reshape(-1)[:144]=0
    cases=dict(base=base,scale_point1=base*.1,scale_2=base*2,square=base.square(),
               support_changed=fewer,spatial_rank_changed=torch.roll(base,1,3),zero=torch.zeros_like(base),sparse17=sparse)
    encoded={};records={};payload={}
    for name,x in cases.items():
        actual=safe_latency(x,30).cpu().numpy();expected=numpy_reference(x.cpu().numpy())
        if not np.array_equal(actual,expected):raise ValueError('Independent NumPy rank-packing reconstruction differs')
        events=np.diff(np.concatenate((np.zeros_like(actual[:1]),actual),axis=0).astype(np.int16),axis=0)
        if np.any(events<0) or events.sum()>int(torch.count_nonzero(x)):raise ValueError('Cumulativeflags fabricated repeated events')
        encoded[name]=actual;payload[name+'_input']=x.cpu().numpy();payload[name+'_binary_flags']=actual
        records[name]=dict(positive_inputs=int(torch.count_nonzero(x)),first_events=int(events.sum()),
            first_events_per_bin=events.sum(axis=(1,2,3)).tolist(),independent_numpy_reconstruction=True,
            identical_to_base=bool(np.array_equal(actual,encoded['base'])))
    if (not all(records[n]['identical_to_base'] for n in ('scale_point1','scale_2','square'))
        or records['support_changed']['identical_to_base'] or records['spatial_rank_changed']['identical_to_base']
        or records['zero']['first_events']!=0 or records['sparse17']['first_events']!=17):
        raise ValueError('Prospective source/synthetic predictions failed')
    normal=sf.local_normalization(base.clone(),8)
    scaled=sf.local_normalization((base*.1).clone(),8)
    norm_delta=float(torch.max(torch.abs(normal-scaled)))
    np.savez_compressed(output/'synthetic_inputs_and_flags.npz',**payload)
    result=dict(schema='pinned_latency_encoder_source_and_synthetic_audit_v30',status='verified_synthetic_property_not_behavioral_bottleneck_proof',
        registration=bind(REG),source=reg['source'],torch_version=torch.__version__,cases=records,
        local_normalization_scaled_value_max_abs_difference=norm_delta,
        conclusion='Binary encoding isrank/support-based atfixedpost-DoGsupport/order,so monotoneamplitudechanges neednot reachtheSNN asdifferentbinaryinput. Totalevents stilldepend onpositivecount; no constanttotalacrossimages claim.',
        full_image_noise_invariance_demonstrated=False,human_fit_bottleneck_demonstrated=False,new_preprocessing_implemented=False,
        actual_images_read=0,human_outcomes_read=False,SNN_weights_loaded=False,new_neural_human_paths=0,new_human_fits=0,
        model_or_protected_best_changed=False,human_fit_accepted=False,goal_complete=False,
        arrays=bind(output/'synthetic_inputs_and_flags.npz'),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    r=register() if a.register else run(a.output);print(json.dumps(dict(status=r['status'],new_human_fits=r['new_human_fits'])))
