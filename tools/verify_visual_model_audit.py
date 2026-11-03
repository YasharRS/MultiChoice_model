"""Independently check checkpoint C/summary integrity and export exact current layers."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from PIL import Image
from vision.preprocessing import S1Transform
from tools.native_step_behavior_inputs import bind,bound
from tools.kaggle_parallel_vision import write_json


def verify(report_path):
    cpu,tick=time.process_time(),time.monotonic();report_path=Path(report_path).resolve();out=report_path.parent
    if (out/'verification.json').exists() or (out/'current_Conv1_2_3_weights.npz').exists():raise FileExistsError('Preserve every verification/export')
    report=json.loads(report_path.read_text(encoding='utf8'));catalog=bound(report['catalog']);torch.set_num_threads(1)
    goal_path=ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json';goal=json.loads(goal_path.read_text(encoding='utf8'))
    if report['new_training'] or report['new_behavioral_fit'] or not report['weights_unchanged']:raise ValueError('Frozen illustration required')
    checked=[];arrays={};exports=[];inputs={}
    for name,digest in report['frozen_source_hashes'].items():
        if bind(ROOT/name)['sha256']!=digest:raise ValueError('Inference/training source changed')
    if len(catalog['entries'])!=10 or len(report['activity'])!=20 or len(report['C_statistics'])!=30:raise ValueError('Complete ten-model illustration required')
    for spec in catalog['entries']:
        if bind(spec['checkpoint']['path'])!=spec['checkpoint']:raise ValueError('Checkpoint changed')
        if spec['current']:
            identity=goal['tasks'][spec['task']]['identity'];meta=bound(spec['metadata'])
            if (spec['checkpoint']['sha256']!=identity['checkpoint_sha256']
                    or spec['metadata']['sha256']!=identity['checkpoint_metadata_sha256']
                    or meta['parameter_sha256']!=identity['parameter_sha256']
                    or spec['model_settings']!=identity['model_settings']
                    or meta['channel_thresholds']['sha256']!=identity['channel_threshold_sha256']):
                raise ValueError('Current-model label differs from the authoritative frozen Goal identity')
        state=torch.load(spec['checkpoint']['path'],map_location='cpu',weights_only=True)
        for layer in (1,2,3):
            original=state[f'conv{layer}.weight'].detach().cpu().contiguous().numpy();values=original.astype(np.float64)
            C=float(np.mean(values.reshape(-1)*(1-values.reshape(-1))))
            stat=next(s for s in report['C_statistics'] if s['model']==spec['id'] and s['layer']==layer)
            np.testing.assert_allclose(C,stat['C'],rtol=0,atol=1e-14)
            if stat['C_below_0_001']!=(C<.001) or stat['shape']!=list(original.shape):raise ValueError('C assertion or layer shape differs')
            checked.append(dict(model=spec['id'],layer=layer,C=C,below_0_001=C<.001))
            if spec['current']:
                key=spec['task']+'_conv'+str(layer);arrays[key]=original.copy()
                exports.append(dict(key=key,shape=list(original.shape),dtype=str(original.dtype),
                    tensor_bytes_sha256=hashlib.sha256(original.tobytes()).hexdigest(),source_checkpoint=spec['checkpoint']))
        for activity in [r for r in report['activity'] if r['model']==spec['id']]:
            if bind(activity['input']['path'])!=activity['input'] or bind(activity['raw']['path'])!=activity['raw']:raise ValueError('Input or direct saved trace changed')
            key=activity['input']['path'],spec['profile']
            if key not in inputs:
                with Image.open(key[0]) as image:encoded=S1Transform(key[1],30)(image)
                inputs[key]=hashlib.sha256(encoded.contiguous().numpy().tobytes()).hexdigest()
            if inputs[key]!=activity['input_spikes_sha256']:raise ValueError('Preprocessed spike identity differs')
            with np.load(activity['raw']['path'],allow_pickle=False) as a:
                pot=a['potentials_spatial_max'];event=a['first_event_counts'];trace=a['example_raw_potential'];cum=a['cumulative_unique_neurons']
                if pot.shape!=(30,400) or event.shape!=(30,400) or trace.shape!=(30,) or cum.shape!=(30,):raise ValueError('Temporal/channel geometry changed')
                if not np.isfinite(pot).all() or not np.isfinite(trace).all() or (event<0).any() or (event!=np.floor(event)).any() or (event.sum(axis=0)>225).any():
                    raise ValueError('Invalid raw potential or repeated cumulative spike flags')
                np.testing.assert_array_equal(event.sum(axis=1).cumsum(),cum)
                if int(event.sum())!=activity['total_events'] or int((event.sum(axis=0)>0).sum())!=activity['active_channels']:raise ValueError('Actual event summary changed')
                threshold=float(a['saved_threshold']);cross=np.flatnonzero(trace>threshold)
                first=int(cross[0]+1) if len(cross) else None
                if first!=activity['first_event_bin']:raise ValueError('Example first spike differs from its real threshold crossing')
        del state
    if len(exports)!=6 or {s['key'].split('_')[0] for s in exports}!={'3class','4class'}:raise ValueError('Both current Conv1/2/3 exports required')
    path=out/'current_Conv1_2_3_weights.npz';np.savez_compressed(path,**arrays)
    with np.load(path,allow_pickle=False) as saved:
        if set(saved.files)!=set(arrays):raise ValueError('Missing convolution export')
        for entry in exports:
            actual=saved[entry['key']]
            if hashlib.sha256(actual.tobytes()).hexdigest()!=entry['tensor_bytes_sha256']:raise ValueError('Exported layer bytes differ')
    value=dict(schema='independent_visual_C_and_trace_integrity_v1',status='verified',report=bind(report_path),checked_layers=checked,
        actual_summary_records_checked=20,weight_export=bind(path),exported_layers=exports,source=bind(__file__),current_goal=bind(goal_path),
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,new_training=False,new_behavioral_fit=False,
        proof_limit='Independent checkpoint-C recomputation, input hash replay and saved summary/threshold-crossing integrity. This is not a second full spatial forward pass, a classification evaluation or a human-fit acceptance.')
    write_json(out/'verification.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args();r=verify(a.report)
    print(json.dumps(dict(status=r['status'],layers=len(r['checked_layers']),activity_records=r['actual_summary_records_checked'],exported_layers=len(r['exported_layers']))))
