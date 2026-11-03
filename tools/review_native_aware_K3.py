"""Independent small-K3-head payload and every paired Hz/tick program replay."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.stats import qmc
from behavioral.pilot.common import read,sha
from bridge.incumbent_wang_capsule import EvidenceCapsule,HEAD_SHA256
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Frozen K3 directional input changed')
    return read(s['path'])


def review(preparation,output):
    tick,cpu=time.monotonic(),time.process_time();preparation,output=Path(preparation).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve each independent K3 direction review')
    saved=read(preparation);reg=bound(saved['registration']);parent=bound(reg['protected_parent_jobs']);job=parent['jobs'][0]
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Prospective K3 source changed')
    cap=EvidenceCapsule(Path(reg['base_human_capsule']['path']).parent,reg['base_human_capsule']['sha256'],
                         '3class',job['expected_checkpoint_sha256']['3class'])
    if reg['base_head']['sha256']!=HEAD_SHA256 or sha(reg['base_head']['path'])!=HEAD_SHA256:raise ValueError('Protected base head changed')
    head=np.load(reg['base_head']['path'],allow_pickle=False);f=bound(reg['feature_plan'])['features']
    if f['phi']!=reg['frozen_phi'] or bind(f['phi']['path'])!=f['phi']:raise ValueError('Frozen feature array changed')
    phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False)
    u=2*qmc.Sobol(6,scramble=True,seed=0).random_base2(0)[0]-1.;u=.05*u/np.linalg.norm(u)
    if len(reg['points'])!=2 or len(saved['points'])!=2:raise ValueError('Exactly two opposed predeclared directions required')
    original=job['native_plan']['candidates'][0]
    if reg['fixed_native_input']!=original or reg['original_pilot_owner']!=job['incumbent_native_design']['owner']:
        raise ValueError('Frozen native settings or TRAIN owner changed')
    ids=reg['native_image_indices']
    if ids!=job['native_plan']['coverage']['image_indices'] or len(ids)!=135:raise ValueError('Different source0 native support')
    batches=[b for b in job['native_plan']['batches'] if b['phase']=='incumbent_paired_Wang_TRAIN_R3_images' and b['setting']['id']==original['id']]
    checks=[];payloads=[]
    for number,entry in enumerate(saved['points']):
        point=reg['points'][number]
        if entry['point']!=point:raise ValueError('Directional point identity differs')
        theta=u if number==0 else -u
        np.testing.assert_array_equal(point['theta'],theta)
        matrix=np.eye(3);position=0
        for i in range(3):
            for j in range(3):
                if i!=j:matrix[i,j]=theta[position];position+=1
        for name,spec in entry['payload'].items():
            if bind(spec['path'])!=spec:raise ValueError('Exported K3 payload changed')
        np.testing.assert_allclose(np.load(entry['payload']['mixing.npy']['path']),matrix,rtol=0,atol=0)
        expected_head=head@matrix
        np.testing.assert_allclose(np.load(entry['payload']['head.npy']['path']),expected_head,rtol=0,atol=0)
        with np.load(entry['payload']['evidence.npz']['path'],allow_pickle=False) as z:
            if set(z.files)!={'evidence','labels','noise','source_ids'}:raise ValueError('Unexpected or human-sensitive payload member')
            e=z['evidence'].copy();np.testing.assert_array_equal(e,np.maximum(np.asarray(phi)@expected_head,0.))
            np.testing.assert_array_equal(z['labels'],[s['label'] for s in f['samples']]);np.testing.assert_array_equal(z['noise'],[s['noise_level'] for s in f['samples']])
            if z['source_ids'].tolist()!=[s['source_id'] for s in f['samples']]:raise ValueError('Image order changed')
        scale=cap.cases['source_0']['positive_scale95']
        if entry['static_clean_visual_TRAIN_q95']!=scale:raise ValueError('Global scale changed')
        seen=set();maximum=0.;ticks=np.rint(np.linspace(500,10500,31)).astype(int)
        if len(batches)!=len(entry['batches']):raise ValueError('Missing native input batch')
        for batch,record in zip(batches,entry['batches']):
            schedule=np.zeros((30000,20,3));valid=[]
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                if item['expected_slot']!=slot or item['index'] not in ids:raise ValueError('Image/slot/padding mismatch')
                key=item['index'],item['repeat'],slot
                if key in seen:raise ValueError('Duplicate directional trial')
                seen.add(key);valid.append(slot)
                raw=e[item['index']];rates=(.25*raw+.75*raw.mean(axis=1,keepdims=True))*(40*16./scale)
                for t in range(30):schedule[ticks[t]:ticks[t+1],slot]=rates[t]
            digest=hashlib.sha256(schedule.tobytes()).hexdigest()
            if (record['input_schedule_sha256']!=digest or record['valid_slots']!=valid
                    or record['parent_batch']!=batch['index']):raise ValueError('Independent exact Hz/tick program differs')
            maximum=max(maximum,float(schedule.max()))
        if len(seen)!=405 or {(i,r) for i,r,_ in seen}!={(i,r) for i in ids for r in (0,1,2)}:raise ValueError('Incomplete paired R3 input programs')
        if maximum!=entry['maximum_input_Hz'] or maximum*.0001>1:raise ValueError('Native rate-domain check differs')
        checks.append(dict(candidate=point['id'],actual_mapping_sha256=entry['payload']['head.npy']['sha256'],
             planned_input_paths_checked=405,maximum_input_Hz=maximum,norm=float(np.linalg.norm(theta))))
        payloads.append(entry['payload'])
    result=dict(status='verified_inputs_ready_native_packaging_not_submitted',preparation=bind(preparation),registration=saved['registration'],
        independent_reviewer=bind(__file__),checks=checks,planned_input_paths_checked=810,
        SNN_or_Wang_parameters_changed=False,old_base_head_unchanged=True,new_coupling_payloads_distinct=True,
        actual_native_paths=0,new_human_fits=0,human_fit_accepted=False,goal_complete=False,
        process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=review(a.preparation,a.output);print(json.dumps(dict(status=result['status'],planned_input_paths_checked=810)))
