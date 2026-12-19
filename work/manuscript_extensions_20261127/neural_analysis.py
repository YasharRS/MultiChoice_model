"""Exploratory reanalysis of frozen R10 activity; no neural run or model fit."""
from pathlib import Path
import sys, json, hashlib, csv, itertools, time
from portable_paths import ROOT, P, OUT, BASE_SHA256, font_path, frozen_sources
O=OUT
import numpy as np
from scipy.stats import spearmanr, rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection

for f in ['arial.ttf','arialbd.ttf']:
    font_manager.fontManager.addfont(font_path(f))
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':9,
 'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.7,
 'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1,
 'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False,'savefig.facecolor':'white'})
LEVELS=np.array([68,74,80,86,92]); MULT=np.array([.5,.75,1.,1.25,1.5,2.])
BLUE='#397DB8'; BLACK='#1A1A1A'; TEAL='#148A8B'; GRAY='#7D8792'
PALETTE={'cow':'#0072B2','dog':'#E69F00','horse':'#009E73','car':'#56B4E9','cup':'#CC79A7','pear':'#D55E00'}
def load_manifest(path):
 data=path.read_bytes()
 if hashlib.sha256(data).hexdigest()!=BASE_SHA256:
  raise ValueError('Frozen source manifest SHA-256 mismatch')
 return json.loads(data)
BASE=load_manifest(P/'data/success-results-20261122.json')
EXPECTED=frozen_sources(BASE['source_files'])
PINS={}; FIGS={}; TASKS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p):
 p=Path(p).resolve()
 if p not in EXPECTED: raise ValueError(f'Unregistered neural input: {p.name}')
 # The output directory may itself be a junction on another drive.
 key='output/'+p.relative_to((ROOT/'output').resolve()).as_posix()
 h=sha(p)
 if h!=EXPECTED[p]: raise ValueError(f'Neural input SHA-256 mismatch: {key}')
 PINS[key]={'sha256':h,'bytes':p.stat().st_size};return p
def read(p):return json.loads(pin(p).read_text(encoding='utf-8-sig'))
def npz(p):
 with np.load(pin(p),allow_pickle=False)as z:return {k:z[k]for k in z.files}
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v)for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v)for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,(np.floating,float)):return float(x)if np.isfinite(x)else None
 if isinstance(x,np.integer):return int(x)
 if isinstance(x,np.bool_):return bool(x)
 return x
def dump(path,x):Path(path).write_text(json.dumps(clean(x),indent=2)+'\n',encoding='utf-8')
def sem(x):
 x=np.asarray(x);n=np.isfinite(x).sum(0);m=np.nanmean(x,axis=0)
 return np.sqrt(np.nansum((x-m)**2,axis=0)/np.maximum(n*(n-1),1))
def save(fig,name,height):
 fig.canvas.draw();figs={}
 for ext in ['pdf','svg','png']:
  p=O/'figures'/f'{name}.{ext}';fig.savefig(p,dpi=500);figs[ext]={'path':p.relative_to(O).as_posix(),'sha256':sha(p)}
 fig.savefig(O/'figures'/f'{name}_preview.png',dpi=140)
 FIGS[name]={'width_mm':173.8,'height_mm':height,'font':'Arial','axis_pt':9,'tick_pt':8,'panel_pt':10.5,**figs}
 plt.close(fig)
def panel(ax,s):ax.text(-.20,1.08,s,transform=ax.transAxes,weight='bold',fontsize=10.5)
def padded(ax,vals):
 v=np.concatenate([np.asarray(x).ravel()for x in vals]);v=v[np.isfinite(v)]
 lo,hi=v.min(),v.max();d=max(hi-lo,.02*max(abs(hi),1));ax.set_ylim(lo-.12*d,hi+.12*d)
def load(task):
 k4=ROOT/'output/unit_wang_4class_R10_20261122_01/yasharrs_v1/extracted'
 allref=npz(k4/'payload/reference/aggregate_reference.npz')
 ref={k[len(task)+2:]:v for k,v in allref.items()if k.startswith(task+'__')}
 if task=='3class':
  path=ROOT/'output/threeclass_142_locked_R10_20261122_01';a=npz(path/'native_analysis/locked_reader_arrays.npz');raw=path/'native_raw';r=a['repeat']
 else:
  a=npz(k4/'r10_4class/pooled/evaluation_arrays.npz');raw=k4/'native_engine/all720_fresh_final_R10/prelocked_fourclass_R10';r=a['repeat_ids']
 ids=a['image_indices_0'].astype(int);meta=BASE['tasks'][task]
 lookup={(int(rep),int(i)):j for j,(rep,i)in enumerate(zip(r,ids))};assert len(lookup)==len(ids)
 return ref,a,raw,r,ids,meta,lookup
def rolling(counts,ticks):
 sums=np.cumsum(counts,axis=-1,dtype=np.int32)
 sums[...,ticks:]-=sums[...,:-ticks].copy();return sums
def decode(top,gap,winner,scale,reader,task,theta_mult=1,gap_mult=1):
 """Replay exact integer-count same-winner trailing-window commitment."""
 good=(top>np.floor(reader['threshold_hz']*theta_mult*scale+1e-9))&(gap>np.floor(reader['gap_hz']*gap_mult*scale+1e-9))
 gate=round(reader.get('gate_ms',50)/.1);dwell=round(reader['dwell_ms']/.1)
 clock=np.arange(top.shape[-1],dtype=np.int32)
 restart=np.ones_like(good)
 restart[:,1:]=(~good[:,1:])|(~good[:,:-1])|(winner[:,1:]!=winner[:,:-1])
 start=np.maximum.accumulate(np.where(restart,clock,0),axis=1)
 if task=='4class':start=np.maximum(start,gate)
 valid=good&(clock>=gate+dwell)&((clock-start)>=dwell)
 if task=='3class':valid[:,5668:]=False
 decided=valid.any(axis=1);tick=valid.argmax(axis=1)
 choice=np.where(decided,winner[np.arange(len(tick)),tick],-1)
 return decided,tick,choice

def process(task):
 ref,a,rawdir,rep,ids,meta,lookup=load(task);k=len(ref['classes']);N=len(ref['labels']);R=len(ids)
 labels=ref['labels'].astype(int);noise=ref['noise'];sources=ref['source_id'].astype(str)
 reader=meta['readout'];pool=360 if k==3 else 480;scale=pool*reader['window_ms']/1000
 variants=[('threshold',float(m),float(m),1.)for m in MULT]+[('gap',float(m),1.,float(m))for m in MULT if m!=1]
 V=len(variants);variant_choice=np.full((V,R),-2,np.int16);variant_tick=np.full((V,R),-1,np.int32)
 variant_c=np.full((V,R),np.nan);input_profiles=np.full((N,30,k),np.nan)
 auc=np.full(R,np.nan);mean_total=np.full(R,np.nan);endpoint_share=np.full((R,k),np.nan);endpoint_total=np.full(R,np.nan)
 samples={}; seen=np.zeros(R,int);full50stats={};times_sample=np.arange(0,30000,50)
 rng=np.random.default_rng(2026112700+k)
 # Deterministic examples: first source id in each condition/outcome, repeat zero.
 wanted={}
 for level in [68,92]:
  for status in ['correct','error','timeout']:
   for lab in range(k):
    mask=(rep==0)&(noise[ids]==level)&(labels[ids]==lab)
    mask&=((a['choice']==labels[ids])if status=='correct'else(a['choice']>=0)&(a['choice']!=labels[ids])if status=='error'else(a['choice']<0))
    cand=np.flatnonzero(mask)
    if len(cand):
     j=min(cand,key=lambda q:sources[ids[q]]);wanted[j]={'level':level,'status':status,'true_label':lab,'source_id':sources[ids[j]]}
 for fnum,p in enumerate(sorted(rawdir.glob('r*_b*.npz'))):
  z=npz(p);raw_ids=z['image_indices_0'];slots=np.flatnonzero(z['phase']=='data');rr=int(z['repeat']);im=raw_ids[slots].astype(int)
  positions=np.array([lookup[(rr,int(i))]for i in im]);seen[positions]+=1
  # Only original decision horizon is eligible in each task.
  limit=5668 if task=='3class' else 30000
  counts=z['pool_counts'][slots,:,:limit];sums=rolling(counts,round(reader['window_ms']/.1))
  top=sums.max(axis=1);winner=sums.argmax(axis=1).astype(np.int16);second=np.partition(sums,-2,axis=1)[:,-2,:];gap=top-second
  fixed=rolling(counts,500)/(pool*.05)
  for vi,(family,mult,tm,gm)in enumerate(variants):
   decided,tick,ch=decode(top,gap,winner,scale,reader,task,tm,gm)
   variant_choice[vi,positions]=ch;variant_tick[vi,positions]=np.where(decided,tick,-1)
   safe=np.maximum(ch,0);rates=fixed[np.arange(len(ch)),:,tick]
   chosen=rates[np.arange(len(ch)),safe];other=np.where(np.arange(k)[None,:]==safe[:,None],-np.inf,rates).max(axis=1)
   cg=chosen-other;valid=decided&(cg>0)&ref['confidence_C1_mask'][im]
   mapping=meta['confidence_mapping'];cc=100/(1+np.exp(-(mapping['intercept']+mapping['slope']*np.log1p(np.maximum(cg,0)))))
   variant_c[vi,positions]=np.where(valid,cc,np.nan)
   if tm==gm==1:
    np.testing.assert_array_equal(ch,a['choice'][positions]);np.testing.assert_allclose(tick[decided]*.1,a['crossing_time_ms'][positions][decided],atol=1e-8)
    np.testing.assert_array_equal(valid,a['confidence_valid_C1'][positions]);np.testing.assert_allclose(cc[valid],a['confidence_fixed50'][positions][valid],atol=1e-8)
  # A fixed external-time interval; includes all paths, even after early commitment.
  # It is an offline circuit diagnostic, not accumulated evidence at commitment.
  diagnostic=(np.arange(limit)*.1>=66.7-1e-8)&(np.arange(limit)*.1<=566.7+1e-8)
  true=fixed[np.arange(len(im)),labels[im],:]
  rivals=np.where(np.arange(k)[None,:,None]==labels[im,None,None],-np.inf,fixed).max(axis=1)
  margins=true-rivals
  auc[positions]=np.trapezoid(margins[:,diagnostic],dx=.1,axis=1)/500
  mean_total[positions]=fixed[:,:,diagnostic].sum(axis=1).mean(axis=1)
  base_vi=next(i for i,x in enumerate(variants)if x[2]==x[3]==1)
  bt=variant_tick[base_vi,positions];endpoint=np.where(bt>=0,bt,limit-1)
  er=fixed[np.arange(len(im)),:,endpoint];tot=er.sum(1)
  endpoint_share[positions]=np.divide(er,tot[:,None],out=np.full_like(er,np.nan),where=tot[:,None]>0);endpoint_total[positions]=tot
  for si,j in enumerate(positions):
   if rr==0:input_profiles[im[si]]=z['input_bin_rates_hz'][slots[si]]
   else:np.testing.assert_allclose(input_profiles[im[si]],z['input_bin_rates_hz'][slots[si]],atol=1e-10)
   if j in wanted:
    end=int(endpoint[si]);step=np.arange(0,end+1,50);step=np.unique(np.r_[step,end]);rates=fixed[si,:,step].T
    # Numpy advanced-index layout is (len(step), K) before transpose; normalize below.
    if rates.shape[0]!=k:rates=rates.T
    assert rates.shape==(k,len(step)),rates.shape
    total=rates.sum(0);pvals=np.divide(rates,total[None,:],out=np.full_like(rates,np.nan),where=total[None,:]>0)
    samples[str(j)]={**wanted[j],'native_index':int(j),'image_index_0':int(im[si]),'repeat':rr,
     'choice':int(a['choice'][j]),'commitment_ms':float(a['crossing_time_ms'][j])if a['choice'][j]>=0 else None,
     'censor_ms':float(end*.1),'time_ms':step*.1,'rates_50ms_hz':rates,'shares':pvals,'total_hz':total}
  if fnum%10==0:print(task,'batches',fnum+1,flush=True)
 assert np.all(seen==1)and np.isfinite(input_profiles).all()
 assert not np.any(variant_choice==-2)and np.isfinite(auc).all()
 np.savez_compressed(O/'data'/f'neural_{task}_derived.npz',variant_choice=variant_choice,variant_tick=variant_tick,
   variant_confidence=variant_c,margin_time_average_hz=auc,total_activity_time_average_hz=mean_total,
   endpoint_share=endpoint_share,endpoint_total_hz=endpoint_total,input_profiles_hz=input_profiles,
   image_indices_0=ids,repeat=rep)
 out={'classes':ref['classes'],'images':N,'paths':R,'repeats':10,'baseline_replay_exact':True,'all_paths_once':True,
  'registered_reader':reader,'registered_deadline_ms':566.7 if task=='3class' else 2999.9,
  'visualization_window_ms':50,'margin_diagnostic_window_ms':[66.7,566.7],
  'margin_diagnostic_includes_postcommit_activity':True,'samples':samples,'variants':variants}
 return out,dict(ref=ref,a=a,rep=rep,ids=ids,meta=meta,choice=variant_choice,tick=variant_tick,C=variant_c,
   auc=auc,total=mean_total,endpoint=endpoint_share,input=input_profiles)

def sweep_stats(task,out,m):
 labels=m['ref']['labels'][m['ids']];noise=m['ref']['noise'][m['ids']];k=len(out['classes']);rep=m['rep'];result=[]
 for vi,(family,mult,tm,gm)in enumerate(out['variants']):
  c=m['choice'][vi];t=m['tick'][vi];cc=m['C'][vi];D=np.where(t>=0,t*.1/1000-.05+m['meta']['DT_offset_s'],np.nan)
  units=[]
  for r in range(10):
   cells=[]
   for lab in range(k):
    for lev in LEVELS:
     keep=(rep==r)&(labels==lab)&(noise==lev)
     cells.append([100*np.mean(c[keep]==labels[keep]),np.nanmean(D[keep])*1000,np.nanmean(cc[keep]),100*np.mean(c[keep]>=0),100*np.mean(np.isfinite(cc[keep]))])
   units.append(np.nanmean(cells,axis=0))
  units=np.array(units);result.append(dict(family=family,multiplier=mult,theta_multiplier=tm,gap_multiplier=gm,
   repeat_summaries_accuracy_D_ms_C_coverage_Ccoverage=units,means=np.nanmean(units,axis=0),SEM=sem(units)))
 return result

def block_bootstrap(view_values,source_ids,seed=20261127,draws=2000):
 """Resample source objects, retaining their views and paired noise values."""
 groups=np.array([s.split('/')[0]+'/'+s.split('/')[1].split('-')[0]for s in source_ids]);unique=np.unique(groups)
 blocks=[np.flatnonzero(groups==g)for g in unique];rng=np.random.default_rng(seed)
 est=np.array([np.nanmean(view_values[np.concatenate([blocks[i]for i in rng.integers(len(blocks),size=len(blocks))])])for _ in range(draws)])
 return dict(estimate=np.nanmean(view_values),CI95=np.quantile(est,[.025,.975]),objects=len(blocks),views=len(view_values),resamples=draws)

def scalar_stats(task,out,m):
 ref=m['ref'];ids=m['ids'];rep=m['rep'];sources=ref['source_id'].astype(str)
 vals=np.stack([m['auc'][(rep==r)][np.argsort(ids[rep==r])]for r in range(10)])
 # Match low/high corruption by source view, not by unrelated image indices.
 views=sorted(set(sources));deltas=[];labs=[]
 for s in views:
  lo=np.flatnonzero((sources==s)&(ref['noise']==68));hi=np.flatnonzero((sources==s)&(ref['noise']==92));assert len(lo)==len(hi)==1
  deltas.append((vals[:,hi[0]]-vals[:,lo[0]]).mean());labs.append(s)
 bs=block_bootstrap(np.array(deltas),labs)
 bs['definition']='High-minus-low corruption difference in time-averaged correct-category minus strongest-rival50ms rate over66.7–566.7ms; includes all native paths,including postcommit activity; conditional on fixed fitted model.'
 return bs

def similarity_stats(task,out,m):
 ref=m['ref'];k=len(out['classes']);N=out['images'];ids=m['ids'];rep=m['rep'];ch=m['a']['choice'];rates=m['input'];labels=ref['labels'];noise=ref['noise']
 # Source channel-rate samples have almost equal166/167tick widths. Use actual rate dose edges.
 rawdir=ROOT/'output/threeclass_142_locked_R10_20261122_01/native_raw'if task=='3class'else ROOT/'output/unit_wang_4class_R10_20261122_01/yasharrs_v1/extracted/native_engine/all720_fresh_final_R10/prelocked_fourclass_R10'
 with np.load(pin(rawdir/'r00_b00.npz'),allow_pickle=False)as z:widths=np.diff(z['input_rate_tick_edges'])*.0001
 dose=(rates*widths[None,:,None]).sum(axis=1);shares=dose/dose.sum(1,keepdims=True)
 # Directed stimulus-specific rival share is an observation, not a category-only N=6 test.
 rows=[]
 for i in range(N):
  c=int(labels[i]);keep=ids==i
  for rival in range(k):
   if rival!=c:rows.append([i,c,rival,int(noise[i]),float(shares[i,rival]-shares[i,c]),float(np.mean(ch[keep]==rival))])
 rows=np.array(rows);x=rows[:,4];y=rows[:,5]
 groups=rows[:,1].astype(int)*k*5+rows[:,2].astype(int)*5+np.searchsorted(LEVELS,rows[:,3])
 # Spearman on cell-residualized values describes within true/rival/noise association.
 xr=x.copy();yr=y.copy()
 for group in np.unique(groups):
  q=groups==group;xr[q]-=xr[q].mean();yr[q]-=yr[q].mean()
 rho=spearmanr(xr,yr).statistic
 # Cluster pairs bootstrap over whole source objects; shared rival rows travel together.
 source_rows=ref['source_id'].astype(str)[rows[:,0].astype(int)]
 objects=np.array([s.split('/')[0]+'/'+s.split('/')[1].split('-')[0]for s in source_rows]);unique=np.unique(objects);blocks=[np.flatnonzero(objects==b)for b in unique]
 rng=np.random.default_rng(202611271+k);boot=[]
 for d in range(1500):
  take=np.concatenate([blocks[i]for i in rng.integers(len(blocks),size=len(blocks))])
  # Re-estimate cell means within each resampled corpus; nuisance adjustment
  # travels with the same object resampling, rather than treating it as known.
  bx=x[take].copy();by=y[take].copy();bg=groups[take]
  for group in np.unique(bg):
   q=bg==group;bx[q]-=bx[q].mean();by[q]-=by[q].mean()
  boot.append(spearmanr(bx,by).statistic)
 # Prototype cosine similarity of temporal input vectors, used for visualization only.
 proto=np.stack([rates[labels==c].mean(0).reshape(-1)for c in range(k)]);pn=proto/np.linalg.norm(proto,axis=1,keepdims=True);cos=pn@pn.T
 confusion=np.array([[np.mean(ch[labels[ids]==c]==r)*100 for r in list(range(k))+[-1]]for c in range(k)])
 return dict(descriptor='Integrated rival-minus-true input share; larger means stronger rival relative to target. Not independently learned visual similarity.',
  directed_image_rival_rows=len(rows),source_objects=len(blocks),within_true_rival_noise_residual_Spearman=rho,
  CI95_source_object_bootstrap=np.nanquantile(boot,[.025,.975]),bootstrap_draws=1500,
  bootstrap_nuisance_adjustment='True-category/rival/noise means recomputed in each whole-source-object resample.',
  inference_scope='Descriptive association in the fitted corpus. Input groups selected using human behavior; no causal claim.',
  prototype_temporal_input_cosine=cos,model_response_percent=confusion,
  model_response_columns=list(ref['classes'])+['Unresolved'],scatter_rows=rows,residual_x=xr,residual_y=yr)

TRI=np.array([[0.,0.],[1.,0.],[.5,np.sqrt(3)/2]])
TET=np.array([[0.,0.,0.],[1.,0.,0.],[.5,np.sqrt(3)/2,0.],[.5,np.sqrt(3)/6,np.sqrt(2/3)]])
def draw_geometry(ax,k,classes):
 verts=TRI if k==3 else TET
 for u,v in itertools.combinations(range(k),2):
  q=verts[[u,v]];ax.plot(*q.T,color='#A7B5C2',lw=.6,zorder=0)
 for i,c in enumerate(classes):
  p=verts[i];ax.text(*p,str(c).capitalize(),color=PALETTE[str(c)],fontsize=8,
    ha='right'if i==0 else'left',va='bottom')
 if k==3:ax.set_aspect('equal');ax.set(xlim=(-.12,1.12),ylim=(-.10,1.03));ax.axis('off')
 else:
  # Fixed orthographic view along opposite edges: all four vertices remain
  # distinct and labels are not hidden behind central trajectories.
  ax.view_init(elev=-35.26438968,azim=-90);ax.set_proj_type('ortho')
  ax.set_box_aspect([1,1,1]);ax.set_axis_off()
 return verts
def geometry_plot():
 fig=plt.figure(figsize=(173.8/25.4,155/25.4));axes=[]
 for ti,(task,t)in enumerate(TASKS.items()):
  k=len(t['classes']);m=t['_memory'];verts=TRI if k==3 else TET
  for col,status in enumerate(['correct','error','timeout']):
   ax=fig.add_subplot(2,3,ti*3+col+1,projection='3d'if k==4 else None);axes.append(ax);draw_geometry(ax,k,t['classes'])
   sam=[s for s in t['samples'].values()if s['status']==status]
   for s in sam:
    shares=np.asarray(s['shares'],dtype=float);xyz=shares.T@verts;valid=np.isfinite(xyz).all(1)
    # Drop all-silent states without connecting across their missing interval.
    z=xyz.copy();z[~valid]=np.nan;color=PALETTE[str(t['classes'][s['true_label']])]
    ax.plot(*z.T,color=color,lw=.8,alpha=.9)
    indices=np.flatnonzero(valid)
    if len(indices):
     ax.scatter(*z[indices[0]],s=8,facecolors='white',edgecolors=color,linewidths=.5)
     ax.scatter(*z[indices[-1]],s=11,marker='x'if status=='timeout'else'o',color=color,linewidths=.7)
   ax.set_title(f'{k} categories: {status}'+('\n2D projection'if k==4 else''),fontsize=9,pad=12 if k==3 else 0)
   if k==3:panel(ax,chr(65+ti*3+col))
   else:ax.text2D(-.12,1.05,chr(65+ti*3+col),transform=ax.transAxes,weight='bold',fontsize=10.5)
 fig.subplots_adjust(left=.055,right=.97,top=.90,bottom=.15,hspace=.35,wspace=.18)
 fig.text(.06,.975,'Native decision trajectories',fontsize=10.5,weight='bold')
 fig.text(.06,.083,'Lines: fixed-rule examples at 68% and 92% replacement; colours identify the true category.',fontsize=7)
 fig.text(.06,.053,'Open circle: first nonzero state. Dot: registered commitment. Cross: decision deadline.',fontsize=7)
 fig.text(.06,.023,'50 ms visualization; native commitment reader. Four-category panel: tetrahedron projection. Silent states omitted.',fontsize=7)
 save(fig,'neural_decision_space',155)

def dynamics_plot():
 fig,axes=plt.subplots(2,3,figsize=(173.8/25.4,125/25.4));fig.subplots_adjust(left=.10,right=.98,top=.87,bottom=.17,hspace=.65,wspace=.48)
 for ti,(task,t)in enumerate(TASKS.items()):
  m=t['_memory'];rep=m['rep'];ids=m['ids'];ref=m['ref'];k=len(t['classes'])
  for col,key in enumerate(['auc','total','endpoint_dominance']):
   values=m[key]if key!='endpoint_dominance'else np.nanmax(m['endpoint'],axis=1)
   units=np.array([[np.nanmean(values[(rep==r)&(ref['noise'][ids]==lev)])for lev in LEVELS]for r in range(10)])
   ax=axes[ti,col];center=units.mean(0);err=sem(units)
   ax.plot(LEVELS,center,color=BLUE,lw=1);ax.errorbar(LEVELS,center,yerr=err,fmt='none',color=BLUE,elinewidth=.8,capsize=3,zorder=5)
   ax.set_xticks(LEVELS);ax.set_title(f'{k} categories');ax.set_ylabel(['True-rival margin (Hz)','Total activity (Hz)','Maximum relative activity'][col]);padded(ax,[center-err,center+err]);panel(ax,chr(65+ti*3+col))
   if ti==1:ax.set_xlabel('Replacement (%)')
 fig.text(.10,.08,'Left/centre: time averages over 66.7-566.7 ms, including activity after commitment.',fontsize=7)
 fig.text(.10,.05,'Right: state at commitment, or deadline for unresolved paths. Bars: SEM across 10 repeats.',fontsize=7)
 fig.text(.10,.02,'Relative dominance alone does not define commitment or confidence.',fontsize=7)
 save(fig,'neural_competition_summary',125)

def sweep_plot():
 fig,axes=plt.subplots(2,3,figsize=(173.8/25.4,125/25.4));fig.subplots_adjust(left=.105,right=.98,top=.87,bottom=.15,hspace=.65,wspace=.48)
 for ti,(task,t)in enumerate(TASKS.items()):
  for family,color in [('threshold',BLUE),('gap',TEAL)]:
   rows=[r for r in t['readout_sweep']if r['family']==family]
   # Gap baseline is shared with threshold baseline and included explicitly.
   if family=='gap':rows+= [dict(next(r for r in t['readout_sweep']if r['multiplier']==1),family='gap')]
   rows=sorted(rows,key=lambda r:r['multiplier']);x=np.array([r['multiplier']for r in rows]);mean=np.array([r['means']for r in rows]);err=np.array([r['SEM']for r in rows])
   for col,idx in enumerate([0,1,3]):
    ax=axes[ti,col];ax.plot(x,mean[:,idx],color=color,label=family.capitalize())
    ax.errorbar(x,mean[:,idx],yerr=err[:,idx],fmt='none',color=color,elinewidth=.8,capsize=3,zorder=5)
    ax.set_xticks(MULT,['.5','.75','1','1.25','1.5','2']);ax.set_title(f'{len(t["classes"])} categories');ax.set_ylabel(['Accuracy (%)','Departure time (ms)','Unique decisions (%)'][col]);panel(ax,chr(65+ti*3+col))
    if ti==1:ax.set_xlabel('Reader multiplier')
   # After both series, limits use every visible SEM; matplotlib default autoscale does so.
  axes[ti,0].legend(fontsize=7,frameon=False)
 fig.text(.105,.055,'Frozen spike counts; only the indicated readout parameter changes. All other settings fixed.',fontsize=7)
 fig.text(.105,.025,'Accuracy includes timeouts as incorrect; time uses unique decisions. Bars: native-repeat SEM (n=10).',fontsize=7)
 save(fig,'readout_sensitivity',125)

def sat_plot():
 fig,axes=plt.subplots(1,2,figsize=(173.8/25.4,85/25.4));fig.subplots_adjust(left=.10,right=.98,top=.84,bottom=.32,wspace=.37)
 for ti,(task,t)in enumerate(TASKS.items()):
  ax=axes[ti]
  for family,color in [('threshold',BLUE),('gap',TEAL)]:
   rows=[r for r in t['readout_sweep']if r['family']==family]
   if family=='gap':rows += [dict(next(r for r in t['readout_sweep']if r['multiplier']==1),family='gap')]
   rows=sorted(rows,key=lambda r:r['multiplier']);v=np.array([r['means']for r in rows]);err=np.array([r['SEM']for r in rows])
   ax.plot(v[:,1],v[:,0],color=color,label=family.capitalize(),lw=1)
   ax.errorbar(v[:,1],v[:,0],xerr=err[:,1],yerr=err[:,0],fmt='none',ecolor=color,elinewidth=.7,capsize=2,zorder=4)
   if np.ptp(v[:,0])<1e-10 and np.ptp(v[:,1])<1e-10:
    ax.annotate(f'0.5-2x; {v[0,3]:.1f}%',(v[0,1],v[0,0]),xytext=(-8,12),textcoords='offset points',fontsize=7,color=color,ha='right')
   else:
    for j in [0,-1]:
     ax.annotate(f'{rows[j]["multiplier"]:g}x; {v[j,3]:.1f}%',(v[j,1],v[j,0]),xytext=(4,4 if j else -12),textcoords='offset points',fontsize=7,color=color,
       ha='right'if j==-1 else'left',annotation_clip=False)
  base=next(r for r in t['readout_sweep']if r['multiplier']==1)
  ax.scatter(base['means'][1],base['means'][0],s=12,facecolors='white',edgecolors=BLACK,linewidths=.7,zorder=6)
  ax.set(xlabel='Departure time (ms)',ylabel='Accuracy (%)',title=f'{len(t["classes"])} categories');panel(ax,chr(65+ti));ax.margins(.25,.25)
 axes[0].legend(fontsize=7,frameon=False,loc='best')
 fig.text(.10,.15,'Frozen-activity reader sweep. Labels: multiplier; percentage of unique decisions.',fontsize=7)
 fig.text(.10,.09,'Open circle: native reader. Error bars: SEM across the same 10 repeats; time excludes timeouts.',fontsize=7)
 fig.text(.10,.03,'Accuracy includes timeouts as incorrect. This is a conditional model diagnostic, without a new fit.',fontsize=7)
 save(fig,'readout_speed_accuracy',85)

def similarity_plot():
 fig,axes=plt.subplots(2,3,figsize=(173.8/25.4,140/25.4));fig.subplots_adjust(left=.10,right=.96,top=.89,bottom=.23,hspace=.80,wspace=.55)
 for ti,(task,t)in enumerate(TASKS.items()):
  s=t['similarity'];classes=list(t['classes']);k=len(classes)
  for col,key in enumerate(['prototype_temporal_input_cosine','model_response_percent']):
   ax=axes[ti,col];v=np.array(s[key]);ax.pcolormesh(np.arange(v.shape[1]+1)-.5,np.arange(k+1)-.5,v,
    cmap='Blues',vmin=0,vmax=1 if col==0 else 100,shading='flat',rasterized=False)
   ax.set(xlim=(-.5,v.shape[1]-.5),ylim=(k-.5,-.5))
   cols=classes if col==0 else classes+['U']
   ax.set_xticks(range(len(cols)),cols,rotation=35,ha='right');ax.set_yticks(range(k),classes);ax.set_title('Input similarity'if col==0 else'Model choices (%)');panel(ax,chr(65+ti*3+col))
   for i in range(k):
    for j in range(len(cols)):ax.text(j,i,f'{v[i,j]:.2f}'if col==0 else f'{v[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white'if v[i,j]>(.55 if col==0 else 55) else BLACK)
  ax=axes[ti,2];x=np.array(s['residual_x']);y=np.array(s['residual_y']);ax.scatter(x,y*100,s=2,color=BLUE,alpha=.35,rasterized=False)
  order=np.argsort(x);bins=np.array_split(order,5);xx=[np.mean(x[b])for b in bins];yy=[np.mean(y[b])*100 for b in bins];ax.plot(xx,yy,color=BLACK,lw=1)
  ax.set(xlabel='Rival-true input share\n(cell residual)',ylabel='Rival choice (%)\n(cell residual)');ax.set_title(f'r_s = {s["within_true_rival_noise_residual_Spearman"]:.2f}');panel(ax,chr(65+ti*3+2))
 fig.text(.10,.075,'U: unresolved. Prototype cosine is descriptive; scatter removes category x rival x replacement means.',fontsize=7)
 fig.text(.10,.043,'Each point is an image-rival pair; all 10 native repeats determine response frequencies.',fontsize=7)
 fig.text(.10,.015,'Intervals resample source objects, retaining views/noise/rival rows together; no causal interpretation.',fontsize=7)
 save(fig,'similarity_input_errors',140)

def diagnostic_stats(t,m):
 ref=m['ref'];noise=ref['noise'][m['ids']];rep=m['rep'];endpoint=np.nanmax(m['endpoint'],axis=1)
 values=np.stack([m['auc'],m['total'],endpoint],axis=1)
 units=np.array([[np.nanmean(values[(rep==r)&(noise==lev)],axis=0)for lev in LEVELS]for r in range(10)])
 base=next(i for i,x in enumerate(t['variants'])if x[2]==x[3]==1)
 return dict(levels=LEVELS,columns=['True-minus-strongest-rival time-average Hz','Summed-pool time-average Hz','Maximum relative activity at commitment/deadline'],
  repeat_level_summaries=units,means=units.mean(0),SEM=sem(units),n_repeats=10,
  endpoint_zero_activity_paths=int(np.sum(~np.isfinite(endpoint))),
  timeouts=int(np.sum(m['choice'][base]<0)),unique_decisions=int(np.sum(m['choice'][base]>=0)),
  total_paths=len(noise),endpoint_definition='Each native commitment; original task deadline for unresolved paths. Normalized values are undefined at zero total activity.')

def main():
 O.mkdir(parents=True,exist_ok=True);(O/'figures').mkdir(exist_ok=True);(O/'data').mkdir(exist_ok=True)
 PINS.clear();FIGS.clear();TASKS.clear()
 cached=json.loads((O/'data/neural_results.json').read_text())if '--cached' in sys.argv else None
 if cached:
  if cached.get('manifest_sha256')!=BASE_SHA256 or cached.get('builder_sha256')!=sha(__file__):
   raise ValueError('Unverified or stale neural cache. Rerun without --cached.')
 for task in ['3class','4class']:
  print('START',task,flush=True)
  if cached:
   t=cached['tasks'][task];ref,a,rawdir,rep,ids,meta,lookup=load(task)
   for path in sorted(rawdir.glob('r*_b*.npz')):pin(path)
   derived=O/'data'/f'neural_{task}_derived.npz'
   if sha(derived)!=cached.get('derived_sha256',{}).get(task):
    raise ValueError('Neural cache SHA-256 mismatch')
   with np.load(derived,allow_pickle=False)as z:
    m=dict(ref=ref,a=a,rep=rep,ids=ids,meta=meta,choice=z['variant_choice'],tick=z['variant_tick'],C=z['variant_confidence'],
      auc=z['margin_time_average_hz'],total=z['total_activity_time_average_hz'],endpoint=z['endpoint_share'],input=z['input_profiles_hz'])
  else:t,m=process(task)
  t['readout_sweep']=sweep_stats(task,t,m);t['margin_noise_contrast']=scalar_stats(task,t,m);t['similarity']=similarity_stats(task,t,m);t['diagnostic_noise_summary']=diagnostic_stats(t,m);t['_memory']=m;TASKS[task]=t
  print('SUMMARY',task,'margin',clean(t['margin_noise_contrast']),'inputrho',t['similarity']['within_true_rival_noise_residual_Spearman'],flush=True)
 if len(PINS)!=113 or (cached and cached.get('source_files')!=PINS):
  raise ValueError('Incomplete frozen neural input inventory')
 if '--data-only' not in sys.argv:
  geometry_plot();dynamics_plot();sweep_plot();sat_plot();similarity_plot()
 for t in TASKS.values():t.pop('_memory')
 record=dict(date='2026-11-27',scope='Exploratory frozen-model/corpus reanalysis; no new neural activity, no parameter fitting.',
  tasks=TASKS,figures=FIGS,source_files=PINS,builder_sha256=sha(__file__),manifest_sha256=BASE_SHA256,
  derived_sha256={task:sha(O/'data'/f'neural_{task}_derived.npz')for task in TASKS},
  nominal_native_repeat_unit=10,visual_window_ms=50,raw_state_variables='Selective-pool counts only, not individual-neuron membrane/synaptic/E-I states.',
  zero_states='Undefined normalized shares omitted, never imputed at simplex centre.',
  geometry=dict(three_class=dict(native_dimension=2,vertices=TRI,display='Full 2D simplex'),
   four_class=dict(native_dimension=3,vertices=TET,display='Fixed 2D orthographic projection of a regular 3D tetrahedron',
    view_elevation_degrees=-35.26438968,view_azimuth_degrees=-90,
    limitation='Projection loses one activity-composition dimension; projected intersections do not imply identical full activity states.'),
   preserved_sample_data='All original category shares, unnormalized 50ms rates and total rates retained in sample records.',
   example_selection='Repeat zero, first lexicographic source-view identifier within true-category x 68/92% replacement x correct/error/timeout; missing strata left absent.',
   path_censoring='Precommit only; unresolved paths stop at the original 566.7ms or 2999.9ms deadline.'),
  limitations=['Normalized geometry omits total activity; use companion total-rate panel.',
  'Chosen examples are deterministic, not statistical evidence; whole-R10 summaries included.',
  'No attractor-basin, energy-landscape or human change-of-mind claim.',
  '50ms visualization differs from native20/195ms commitment windows.',
  'Reader sweeps are conditional re-decoding, not human SAT validation or new fits.',
  'Margin time-average includes postcommit activity and is labelled an offline circuit diagnostic.'],
  new_neural_runs=0,new_model_parameter_fits=0)
 dump(O/'data/neural_results.json',record)
 print('DONE neural plots',len(FIGS),flush=True)
if __name__=='__main__':main()
