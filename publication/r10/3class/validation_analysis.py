"""Frozen-clock, frozen-confidence assessment of NEW native input responses.

No simulation, input fitting, per-image target routing or confidence refitting.
The reader grid is fixed before the native campaign and frozen before fresh R3.
"""
from pathlib import Path
from hashlib import file_digest
import itertools, json, math, time
import numpy as np
from delayed_readout import prepare_ordered_runs, decode_ordered
from evaluation_helpers import metrics, control_metrics, safe

DT_MS=.1
HORIZON_TICKS=5668  # includes decision sample at566.7; input itself ends566.7.
CONFIG_KEYS=('window_ms','threshold_hz','gap_hz','gate_ms','dwell_ms')
CURRENT=dict(window_ms=20.,threshold_hz=2.4,gap_hz=.2,gate_ms=100.,dwell_ms=10.)
GRID=dict(window_ms=[10.,20.,50.,100.],threshold_hz=[.5,1.5,2.4,5.,10.],
          gap_hz=[.2,.5,1.,2.,3.],gate_ms=[50.,66.7,83.4,100.,116.7,133.4],dwell_ms=[0.,10.,20.])
RANK_DT_NORMALIZER_MS=25.

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(safe(v),indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()

def reference(folder):
    folder=Path(folder)
    with np.load(folder/'aggregate_reference.npz',allow_pickle=False) as z:
        ref={k[len('3class__'):]:z[k] for k in z.files if k.startswith('3class__')}
    for k in ['human_accuracy','human_DT_s','human_RT_s','human_confidence']:
        ref[k]=ref[k].reshape(-1)
    spec=read(folder/'evaluation_parameters.json')['3class']
    mapping=read(folder/'frozen_confidence_maps.json')['3class']
    assert spec['fixed_DT_offset_s']==.59814051609296
    assert mapping['intercept']==-.48971054142171266 and mapping['slope']==1.0000024588542076
    assert ref['confidence_C1_mask'].sum()==418
    return ref,spec,mapping

def ordered_counts(counts,window_ms):
    width=int(round(window_ms/DT_MS));s=np.cumsum(counts,axis=-1,dtype=np.int32)
    s[...,width:]-=s[...,:-width].copy()
    winner=s.argmax(axis=1).astype(np.int16)
    top=np.take_along_axis(s,winner[:,None,:],axis=1)[:,0]
    np.put_along_axis(s,winner[:,None,:],-1,axis=1)
    return top,s.max(axis=1),winner

def load_bank(dataset,refdir):
    dataset=Path(dataset);manifest=read(dataset/'dataset_manifest.json')
    if manifest['status']!='complete_verified':raise RuntimeError('Native dataset incomplete')
    pieces=[];ids=[];phases=[];reps=[];seeds=[]
    for batch in manifest['batches']:
        name=batch['name'];p=dataset/(name+'.npz')
        # Existing engine stores path and raw SHA in the manifest.
        expected=batch.get('raw_sha256',batch.get('sha256'))
        if expected is None:raise RuntimeError('Missing raw hash in native manifest')
        if sha(p)!=expected:raise RuntimeError('Native raw SHA mismatch: '+p.name)
        with np.load(p,allow_pickle=False) as z:
            c=z['pool_counts'];assert c.shape[:2]==(128,3) and c.shape[-1] in[6000,30000] and c.dtype==np.uint16
            if c.shape[-1]==6000:
                assert int(z['actual_native_ticks'])==6000 and len(z['prefix_equivalence_sha256'].item())==64
            pieces.append(c[:,:,:HORIZON_TICKS].copy());ids.extend(z['image_indices_0'].tolist())
            phases.extend(z['phase'].tolist());reps.extend([int(z['repeat'])]*len(c));seeds.extend([int(z['seed'])]*len(c))
    counts=np.concatenate(pieces);del pieces
    bank=dict(ids=np.asarray(ids),phases=np.asarray(phases),repeats=np.asarray(reps),seeds=np.asarray(seeds),ordered={})
    for w in sorted(set(GRID['window_ms']+[50.,CURRENT['window_ms']])):
        bank['ordered'][w]=ordered_counts(counts,w)
    del counts
    bank['ref'],bank['spec'],bank['mapping']=reference(refdir)
    return bank

def decode(bank,cfg,prepared=None):
    return decode_ordered(bank['ordered'][cfg['window_ms']],pool_size=360,dt_ms=DT_MS,
        original_stimulus_on_ms=50.,prepared=prepared,**cfg)

def fixed_confidence(bank,decoded):
    top,runner,leader=bank['ordered'][50.]
    ticks=np.rint(np.nan_to_num(decoded['crossing_time_ms'],nan=0.)/DT_MS).astype(int)
    ticks=np.clip(ticks,0,top.shape[-1]-1);rows=np.arange(len(ticks))
    gap=(top[rows,ticks]-runner[rows,ticks])/(360*.05)
    valid=(decoded['choice']>=0)&np.isfinite(decoded['crossing_time_ms'])&(decoded['choice']==leader[rows,ticks])&(gap>0)
    m=bank['mapping'];C=100/(1+np.exp(-(m['intercept']+m['slope']*np.log1p(np.maximum(gap,0)))))
    return np.where(valid,C,np.nan),gap

def subset(bank,decoded,C,keep):
    ids=bank['ids'][keep];ref=bank['ref'];spec=bank['spec']
    d={k:v[None,keep] for k,v in decoded.items()};score=metrics(d,ids,ref,spec)
    labels=ref['labels'][ids];noise=ref['noise'][ids];c1=ref['confidence_C1_mask'][ids]
    cm=[];cn=[]
    for c in range(3):
        for level in [68,74,80,86,92]:
            mask=(labels==c)&(noise==level)&c1&np.isfinite(C[keep]);cn.append(int(mask.sum()))
            cm.append(float(C[keep][mask].mean()) if mask.any() else np.nan)
    cm=np.asarray(cm);valid=c1&np.isfinite(C[keep])
    row={k:float(score[k][0]) for k in ['accuracy_MAE_pp','DT_MAE_ms','RT_MAE_ms','response_fraction','accuracy_percent','pre_stimulus_crossings','choice_JSD_bits','max_response_bias']}
    row.update(confidence_MAE_points=float(abs(cm-ref['human_confidence']).mean()),
      confidence_C1_coverage=float(valid.sum()/c1.sum()),
      all_cells_defined=bool(np.isfinite(cm).all() and np.isfinite(score['cell_DT_s'][0]).all()),
      native_trials=int(keep.sum()),C1_defined=int(valid.sum()),C1_total=int(c1.sum()),
      class_recalls=[float((decoded['choice'][keep][labels==c]==c).mean())for c in range(3)])
    arrays=dict(cell_accuracy_percent=score['cell_accuracy_percent'][0],cell_DT_s=score['cell_DT_s'][0],
        cell_choice=score['cell_choice'][0],cell_confidence=cm,cell_confidence_defined_count=np.asarray(cn))
    return row,arrays

def evaluate(bank,cfg,prepared=None,capture=False):
    decoded=decode(bank,cfg,prepared);C,gap=fixed_confidence(bank,decoded)
    data=bank['phases']=='data';row,arrays=subset(bank,decoded,C,data)
    repeats=[];repeat_arrays=[]
    for rep in np.unique(bank['repeats']):
        rr=bank['repeats']==rep;r,ra=subset(bank,decoded,C,data&rr)
        repeat_arrays.append(ra)
        bg=rr&(bank['phases']=='background');pref=rr&(bank['phases']=='preferred')
        assert bg.sum()==20 and pref.sum()==20
        ctrl=control_metrics({k:v[None,bg] for k,v in decoded.items()},
                             {k:v[None,pref] for k,v in decoded.items()},3)
        eligible=bool(ctrl['eligible'][0] and r['response_fraction']>=.95 and r['confidence_C1_coverage']>=.95
                      and r['pre_stimulus_crossings']==0 and r['all_cells_defined']
                      and r['accuracy_percent']>100/3 and min(r['class_recalls'])>0)
        r.update(repeat=int(rep),technical_eligible=eligible,controls={k:np.asarray(v).reshape(-1)[0] for k,v in ctrl.items()})
        repeats.append(r)
    row.update(cfg,decision_deadline_ms=566.7,technical_eligible=bool(all(r['technical_eligible']for r in repeats)),
      per_repeat_metrics=repeats,choice_constraint_pass=bool(row['accuracy_MAE_pp']<8.14),
      DT_mean_pass=bool(row['DT_MAE_ms']<=bank['spec']['margins']['DT_ms']))
    row['joint_max']=max(row['accuracy_MAE_pp']/8.14,row['DT_MAE_ms']/RANK_DT_NORMALIZER_MS,row['confidence_MAE_points']/bank['spec']['margins']['C_points'])
    row['joint_sum']=row['accuracy_MAE_pp']/8.14+row['DT_MAE_ms']/RANK_DT_NORMALIZER_MS+row['confidence_MAE_points']/bank['spec']['margins']['C_points']
    if capture:
        for key in ['cell_accuracy_percent','cell_DT_s','cell_confidence']:
            arrays['repeat_'+key]=np.stack([a[key]for a in repeat_arrays])
        arrays['repeat_ids']=np.unique(bank['repeats'])
        arrays.update({k:v[data]for k,v in decoded.items()})
        arrays.update(image_indices_0=bank['ids'][data],repeat=bank['repeats'][data],seed=bank['seeds'][data],
            confidence_fixed50=C[data],confidence_output_gap50_hz=gap[data],
            confidence_valid_C1=np.isfinite(C[data])&bank['ref']['confidence_C1_mask'][bank['ids'][data]])
        return row,arrays
    return row

def finite(row):
    return all(isinstance(row[k],(float,int)) and np.isfinite(row[k]) for k in ['accuracy_MAE_pp','DT_MAE_ms','confidence_MAE_points','joint_max','joint_sum'])

def rank(row):
    return (0 if row['technical_eligible'] else 1,row['joint_max'] if finite(row) else float('inf'),
            row['joint_sum'] if finite(row) else float('inf'),row['accuracy_MAE_pp'] if finite(row) else float('inf'))

def choose(rows,full=False):
    finite_rows=[r for r in rows if finite(r)]
    if not finite_rows:raise RuntimeError('No finite reader assessment')
    eligible=[r for r in finite_rows if r['technical_eligible']]
    if full:
        admissible=[r for r in eligible if r['choice_constraint_pass'] and r['DT_mean_pass']]
        if admissible:eligible=admissible
    return min(eligible or finite_rows,key=rank)

def analyze(dataset,refdir,out,full=False,fixed=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic();bank=load_bank(dataset,refdir)
    identity=dict(dataset_manifest_sha256=sha(Path(dataset)/'dataset_manifest.json'),analysis_sha256=sha(__file__),
      grid=GRID,current=CURRENT,full=full,fixed=fixed,DT_ranking_normalizer_ms=RANK_DT_NORMALIZER_MS,
      reference_sha256={p.name:sha(p) for p in Path(refdir).glob('*') if p.is_file()})
    current,aa=evaluate(bank,CURRENT,capture=True)
    np.savez_compressed(out/'current_reader_arrays.npz',**aa);write(out/'current_reader.json',current)
    rows=[]
    if fixed is not None:
        chosen={k:fixed[k]for k in CONFIG_KEYS};best=evaluate(bank,chosen)
    else:
        rows.append(current)
        for w,h,g in itertools.product(GRID['window_ms'],GRID['threshold_hz'],GRID['gap_hz']):
            p=prepare_ordered_runs(bank['ordered'][w],pool_size=360,window_ms=w,threshold_hz=h,gap_hz=g,
                dt_ms=.1,original_stimulus_on_ms=50.)
            for gate,dwell in itertools.product(GRID['gate_ms'],GRID['dwell_ms']):
                cfg=dict(window_ms=w,threshold_hz=h,gap_hz=g,gate_ms=gate,dwell_ms=dwell)
                rows.append(evaluate(bank,cfg,prepared=p))
        best=choose(rows,full=full)
        write(out/'reader_grid_results.json',rows)
        chosen={k:best[k]for k in CONFIG_KEYS}
    best,aa=evaluate(bank,chosen,capture=True)
    np.savez_compressed(out/'selected_reader_arrays.npz',**aa)
    report=dict(status='complete',current_reader=current,selected_reader=best,
      tested_readers=1 if fixed is not None else len(rows),reader_fitted=fixed is None,
      frozen_confidence_mapping=bank['mapping'],confidence_window_ms=50.,DT_offset_s=.59814051609296,
      confidence_refitted=False,DT_offset_refitted=False,identity=identity,
      elapsed_s=time.monotonic()-started,formal_R10_acceptance=False,
      interpretation='All source allocations are separate from native confidence. R3 is fresh neural seeds, not new images.')
    write(out/'summary.json',report)
    return safe(report)
