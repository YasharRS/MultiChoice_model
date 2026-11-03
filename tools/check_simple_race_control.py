"""Independent scalar replay of every counter path; no vectorized producer."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import argparse,json,math,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.kaggle_parallel_vision import write_json

def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def bound(b):
    if bind(b['path'])!=b:raise ValueError('Preserved comparator input changed')
    return read(b['path'])

def scalar_path(evidence,uniforms,q95,setting,edges):
    k=len(evidence[0]);b=setting['bound'];events=[]
    for c in range(k):
        times=[]
        for t in range(30):
            mean=sum(map(float,evidence[t]))/k
            rate=40*setting['gain']/q95*(setting['contrast']*float(evidence[t,c])+(1-setting['contrast'])*mean);p=rate*.0001
            if not 0<=p<=1:raise ValueError('Unclipped Bernoulli domain')
            if p==0:continue
            index=int(edges[t])-1
            for m in range(b):
                delay=1 if p==1 else 1+math.floor(math.log1p(-float(uniforms[t,c,m]))/math.log1p(-p))
                index+=delay
                if index>=edges[t+1]:break
                times.append(index)
                if len(times)==b:break
            if len(times)==b:break
        events.append(times)
    first=[v[-1] if len(v)==b else 30001 for v in events];when=min(first)
    if when==30001:return dict(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None,signed_gap_hz=None,causal_counter_rates_hz=None)
    winners=[c for c,v in enumerate(first) if v==when]
    if len(winners)!=1:return dict(choice=-1,tie=True,timeout=False,L_s=None,gap_hz=None,signed_gap_hz=None,causal_counter_rates_hz=None)
    c=winners[0];rates=[sum(when-500<t<=when for t in v)/.05 for v in events];gap=rates[c]-max(r for j,r in enumerate(rates) if j!=c)
    return dict(choice=c,tie=False,timeout=False,L_s=(when-500)*.0001,gap_hz=max(gap,0.),signed_gap_hz=gap,causal_counter_rates_hz=rates)

def check(bank_path,output):
    bank_path,output=Path(bank_path).resolve(),Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Preserve independent counter reviews')
    bank=read(bank_path);reg=bound(bank['registration']);goal=bound(reg['goal']);checked=[];paths=0
    obs=bound(reg['observation_registration']);jobs=bound(obs['native_jobs']);reference=bound(obs['reference_bank'])
    if len(bank['tasks'])!=2:raise ValueError('Both registered tasks required')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered counter generation source changed')
    for spec in bank['tasks']:
        meta=bound(spec);task=meta['task'];g=goal['tasks'][task];ids=meta['image_indices'];k=int(task[0]);slots=meta['slots']
        cap=FrozenCaseEvidenceCapsule(Path(g['capsule_manifest']['path']).parent,g['capsule_manifest']['sha256'],task,g['identity']['checkpoint_sha256'])
        raw=cap.arrays['causal-kernel']['test_noisy'];samples=cap.samples['test_noisy']
        ufile=meta['stream_template'];u=np.load(ufile['path'],allow_pickle=False)
        if sha(ufile['path'])!=ufile['sha256'] or u.shape!=(3,20,30,k,128):raise ValueError('Counter stream template changed')
        generator=np.random.Generator(np.random.PCG64(np.random.SeedSequence([reg['stream_seed'],k])))
        np.testing.assert_array_equal(u,generator.random(u.shape))
        edges=np.rint(np.linspace(500,10500,31)).astype(int);np.testing.assert_array_equal(edges,meta['bin_edges_ticks'])
        taskjob=next(j for j in jobs['jobs'] if j['tasks']==[task])
        if ids!=taskjob['native_plan']['coverage']['image_indices']:raise ValueError('Different preregistered pilot images')
        if (meta['samples']!=[samples[i] for i in ids] or meta['positive_scale95']!=g['visual_connector']['positive_scale95']
            or meta['classes']!=list(cap.classes) or meta['checkpoint_sha256']!=g['identity']['checkpoint_sha256']
            or meta['mapping_sha256']!=g['visual_connector']['mapping_sha256'] or meta['capsule']!=g['capsule_manifest']):raise ValueError('Frozen evidence/sample/scale identity differs')
        ref=next(j for j in reference['jobs'] if j['task']==task)
        if sha(ref['endpoint_path'])!=ref['endpoint_sha256']:raise ValueError('Reference physical slot evidence changed')
        old={}
        for line in Path(ref['endpoint_path']).read_text(encoding='utf-8').splitlines():
            r=json.loads(line)
            if r['index'] in ids and r['repeat'] in (0,1,2):old[r['index'],r['repeat']]=r['physical_native_path']['slot']
        if slots!=[[old[i,r] for r in (0,1,2)] for i in ids] or any(len(set(v))!=3 for v in slots):raise ValueError('Changed matched reference repeat/slot assignments')
        if len(meta['candidates'])!=8 or [p['id'] for p in meta['candidates']]!=[f'race-init-{i:02d}' for i in range(8)]:raise ValueError('Missing/duplicate/undeclared comparator points')
        for point,unit in zip(meta['candidates'],reg['initial_unit_points']):
            lo=np.asarray(reg['bounds'])[:,0];hi=np.asarray(reg['bounds'])[:,1];z=lo+np.array(unit)*(hi-lo)
            expected=dict(gain=float(g['reference_candidate']['gain']*2**z[0]),contrast=float(z[1]),bound=int(np.floor(2**z[2]+.5)))
            if point['setting']!=expected or point['unit_point']!=unit:raise ValueError('Comparator settings changed')
            if point['status']!='generated_requires_independent_check':raise ValueError('Non-generated comparator point cannot be scored')
            rows=[json.loads(line) for line in Path(point['endpoint']['path']).read_text(encoding='utf-8').splitlines()]
            if sha(point['endpoint']['path'])!=point['endpoint']['sha256'] or len(rows)!=3*len(ids):raise ValueError('Comparator endpoint coverage/hash differs')
            at={(r['index'],r['repeat']):r for r in rows}
            if len(at)!=len(rows) or set(at)!={(i,r) for i in ids for r in (0,1,2)}:raise ValueError('Duplicated/missing counter paths')
            for j,i in enumerate(ids):
                for repeat in (0,1,2):
                    saved=at[i,repeat];slot=slots[j][repeat]
                    if ((saved['source_id'],saved['label'],saved['noise_level'],saved['slot'])!=(samples[i]['source_id'],samples[i]['label'],samples[i]['noise_level'],slot)
                        or saved['full_native_Wang'] or saved['model']!='independent_Bernoulli_race_control' or saved['candidate']!=point['id']
                        or saved['setting']!=expected or saved['CPU_stream_template_sha256']!=ufile['sha256']):raise ValueError('Counter/source/slot alignment differs')
                    actual=scalar_path(raw[i],u[repeat,slot],meta['positive_scale95'],expected,edges)
                    for name,value in actual.items():
                        if value is None:
                            if saved[name] is not None:raise ValueError('Invented report for missing counter decision')
                        elif name in ('choice','tie','timeout'):
                            if value!=saved[name]:raise ValueError('Independent counter outcome differs')
                        else:np.testing.assert_allclose(value,saved[name],rtol=0,atol=1e-12)
                    paths+=1
            checked.append(dict(task=task,candidate=point['id'],paths=len(rows),endpoint=point['endpoint'],status='verified_scalar_event_replay'))
    if paths!=10080 or len(checked)!=16:raise ValueError('All intended16points/10080counter paths required')
    result=dict(schema='independent_simpler_counter_bank_verification_v29',status='verified',checked=checked,counter_paths_replayed=paths,
        bank=bind(bank_path),source_sha256=sha(__file__),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        prior_local_ledger=bank['prior_local_ledger'],new_human_fits=0,new_Wang_paths=0,held_outcomes_used=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=check(a.bank,a.output);print(json.dumps(dict(status=r['status'],counter_paths=r['counter_paths_replayed'])))
