"""Frozen manuscript extension inputs and final-size scientific artwork."""
from pathlib import Path
import sys, json, hashlib, csv
from portable_paths import ROOT, W, P, OUT, font_path, frozen_sources, BASE_SHA256
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pypdf import PdfReader
LEVELS=np.array([68,74,80,86,92])
HUMAN,MODEL='#1A1A1A','#397DB8'
PALETTE={'cow':'#0072B2','dog':'#E69F00','horse':'#009E73','car':'#56B4E9','cup':'#CC79A7','pear':'#D55E00'}
PINS={}
for d in ['figures','data']: (OUT/d).mkdir(parents=True,exist_ok=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def pin(p,expected=None):
    p=Path(p)
    key = ('paper/' + p.relative_to(P).as_posix() if p.is_relative_to(P)
           else 'project/' + p.relative_to(ROOT).as_posix())
    p=p.resolve(); h=sha(p)
    if expected is not None and h != expected: raise ValueError(f'Input SHA-256 mismatch: {key}')
    PINS[key]={'sha256':h,'bytes':p.stat().st_size}; return p
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    if isinstance(x,Path):return str(x)
    return x
def dump(path,obj):
    Path(path).write_text(json.dumps(clean(obj),indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
def fmean(v,axis=0):
    v=np.asarray(v,float); n=np.isfinite(v).sum(axis=axis)
    return np.divide(np.nansum(v,axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)
def sem(v,axis=0):
    v=np.asarray(v,float);n=np.isfinite(v).sum(axis=axis);mu=fmean(v,axis)
    out=np.divide(np.nansum((v-np.expand_dims(mu,axis))**2,axis=axis),n*(n-1),out=np.full(np.shape(n),np.nan),where=n>1)
    return np.sqrt(out)
def style():
    for name in ['arial.ttf','arialbd.ttf']:
        fp=font_path(name);font_manager.fontManager.addfont(str(fp))
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':9,'axes.titlesize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.7,'lines.linewidth':1,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.unicode_minus':False,'savefig.facecolor':'white'})
def panel(ax,i,x=-.2,y=1.08):ax.text(x,y,chr(65+i),transform=ax.transAxes,fontsize=10.5,fontweight='bold')
def savefig(fig,name,height_mm,width_mm=173.8):
    fig.set_size_inches(width_mm/25.4,height_mm/25.4)
    rec={'name':name,'width_mm':width_mm,'height_mm':height_mm,'font':'Arial','png_dpi':500,'files':{}}
    for ext in ['pdf','svg','png']:
        path=OUT/'figures'/f'{name}.{ext}';fig.savefig(path,dpi=500)
        rec['files'][ext]={'path':path.relative_to(OUT).as_posix(),'sha256':sha(path)}
    for dpi,suffix in [(150,'preview'),(96,'final_size')]:fig.savefig(OUT/'figures'/f'{name}_{suffix}.png',dpi=dpi)
    box=PdfReader(OUT/'figures'/f'{name}.pdf').pages[0].mediabox
    np.testing.assert_allclose([float(box.width)*25.4/72,float(box.height)*25.4/72],[width_mm,height_mm],atol=1e-5)
    plt.close(fig);return rec
def errorbar(ax,x,y,e,color,label=None,ls='-'):
    y,e=np.asarray(y,float),np.asarray(e,float)
    ax.plot(x,y,color=color,lw=1,ls=ls,label=label)
    ok=np.isfinite(y)&np.isfinite(e)
    if ok.any():ax.errorbar(np.asarray(x)[ok],y[ok],yerr=e[ok],fmt='none',ecolor=color,elinewidth=.8,capsize=3,capthick=.8,zorder=5)
def padded(ax,series,bounded=False):
    ends=np.concatenate([np.ravel(np.asarray(y)-np.nan_to_num(e)) for y,e in series]+[np.ravel(np.asarray(y)+np.nan_to_num(e)) for y,e in series]);ends=ends[np.isfinite(ends)]
    lo,hi=ends.min(),ends.max();pad=max(hi-lo,1)*.12
    if bounded and lo>=0 and hi<=100: ax.set_ylim(max(0,lo-pad),min(100,hi+pad))
    else:ax.set_ylim(lo-pad,hi+pad)
def load_task(task):
    basepath=P/'data/success-results-20261122.json';base=read(pin(basepath, BASE_SHA256));meta=dict(base['tasks'][task])
    frozen=frozen_sources(base['source_files'])
    def archive(p):
        p=Path(p)
        with np.load(pin(p,frozen[p.resolve()]),allow_pickle=False) as a:return {k:a[k] for k in a.files}
    k4=ROOT/'output/unit_wang_4class_R10_20261122_01/yasharrs_v1/extracted'
    allref=archive(k4/'payload/reference/aggregate_reference.npz')
    ref={k[len(task)+2:]:v for k,v in allref.items() if k.startswith(task+'__')}
    path=(ROOT/'output/threeclass_142_locked_R10_20261122_01/native_analysis/locked_reader_arrays.npz' if task=='3class' else k4/'r10_4class/pooled/evaluation_arrays.npz')
    a=archive(path);ids=a['image_indices_0'].astype(int);rep=a['repeat'] if task=='3class' else a['repeat_ids']
    np.testing.assert_array_equal(np.unique(rep),np.arange(10))
    for r in range(10):np.testing.assert_array_equal(np.sort(ids[rep==r]),np.arange(len(ref['labels'])))
    sources=ref['source_id'].astype(str)
    objects=np.array([s.split('/')[0]+'/'+s.split('/')[1].split('-')[0] for s in sources])
    vd=(a['choice']>=0)&np.isfinite(a['neural_latency_ms']);vc=a['confidence_valid_C1'].astype(bool)
    np.testing.assert_array_equal(vc,ref['confidence_C1_mask'][ids]&np.isfinite(a['confidence_fixed50']))
    a.update(repeat_id=rep,image=ids,labels=ref['labels'][ids],noise=ref['noise'][ids],
        source_id=sources[ids],object=objects[ids],correct=a['choice']==ref['labels'][ids],valid_D=vd,valid_C=vc,
        D_s=np.where(vd,a['neural_latency_ms']/1000+meta['DT_offset_s'],np.nan),
        C=np.where(vc,a['confidence_fixed50'],np.nan),C_raw=a['confidence_fixed50'])
    hp=ROOT/f'output/behavioral_DT3_C1_20261118_01/data/behavioral_{task}_DT3_C1.csv'
    with pin(hp,frozen[hp.resolve()]).open(encoding='utf-8-sig',newline='') as f:h=pd.DataFrame(list(csv.DictReader(f)))
    for col in ['vision_sample_index','choice_vision']:h[col]=h[col].astype(int)
    for col in ['decision_time_s','reaction_time_s','confidence_0_100']:h[col]=pd.to_numeric(h[col],errors='coerce')
    for col in ['valid_C','raw_valid_C','valid_choice','valid_DT','valid_RT']:h[col]=h[col].eq('True')
    assert h['valid_choice'].all() and h['valid_DT'].all() and h['valid_RT'].all()
    h['subject']=h['subject_id'];h['image']=h['vision_sample_index'];h['label']=ref['labels'][h['image']]
    h['noise']=ref['noise'][h['image']];h['category']=ref['classes'][h['label']]
    h['correct']=h['choice_vision'].to_numpy()==h['label'].to_numpy();h['D']=h['decision_time_s']
    h['C_raw']=h['confidence_0_100'];h['C']=h['C_raw'].where(h['valid_C'])
    h['object']=objects[h['image']];h['source_view']=sources[h['image']]
    meta.update(task=task,native_array_path=str(path),human_csv_path=str(hp),classes=ref['classes'].astype(str).tolist(),source_objects=objects,
        raw_directory=str(ROOT/'output/threeclass_142_locked_R10_20261122_01/native_raw' if task=='3class' else k4/'native_engine/all720_fresh_final_R10/prelocked_fourclass_R10'))
    rawdir=Path(meta['raw_directory']).resolve()
    meta['raw_files']={str(path):hash for path,hash in frozen.items() if path.parent==rawdir and path.suffix=='.npz'}
    assert h['subject'].nunique()==20 and len(ids)==len(ref['labels'])*10
    return ref,a,h,meta

style()
