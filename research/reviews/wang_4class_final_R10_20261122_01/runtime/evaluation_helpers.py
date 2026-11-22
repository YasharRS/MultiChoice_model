import numpy as np

def safe(value):
    if isinstance(value,dict):return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if isinstance(value,np.ndarray):return safe(value.tolist())
    if isinstance(value,np.generic):return safe(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

def metrics(decoded,image_ids,ref,spec):
    choices=decoded['choice'];valid=choices>=0;labels=ref['labels'][image_ids];noise=ref['noise'][image_ids];m=len(choices);k=len(ref['classes'])
    timing=decoded['neural_latency_ms']/1000+spec['fixed_DT_offset_s']
    cellacc=np.zeros((m,k*5));celldt=np.full_like(cellacc,np.nan);response=np.zeros((m,k*5,k+1));nvalid=np.zeros_like(cellacc)
    for c in range(k):
        for li,level in enumerate((68,74,80,86,92)):
            j=c*5+li;keep=(labels==c)&(noise==level);assert keep.any()
            cellacc[:,j]=(choices[:,keep]==c).mean(axis=1)*100;nvalid[:,j]=valid[:,keep].sum(axis=1)
            np.divide(np.where(valid[:,keep],timing[:,keep],0).sum(axis=1),nvalid[:,j],out=celldt[:,j],where=nvalid[:,j]>0)
            for option in range(k):response[:,j,option]=(choices[:,keep]==option).mean(axis=1)
            response[:,j,k]=(choices[:,keep]<0).mean(axis=1)
    cellrt=celldt+spec['fixed_empirical_click_tail_s']
    acc=np.abs(cellacc-ref['human_accuracy'][None,:]*100).mean(axis=1)
    dt=np.abs(celldt-ref['human_DT_s'][None,:]).mean(axis=1)*1000
    rt=np.abs(cellrt-ref['human_RT_s'][None,:]).mean(axis=1)*1000
    margins=spec['margins'];normalized=np.column_stack((acc/margins['accuracy_pp'],dt/margins['DT_ms'],rt/margins['RT_ms']))
    J3=normalized.max(axis=1);J3[~np.isfinite(J3)]=np.inf;J2=normalized[:,:2].max(axis=1);J2[~np.isfinite(J2)]=np.inf
    human=np.pad(ref['human_choice'],((0,0),(0,1)));middle=(response+human[None,:,:])/2;jsd=np.zeros((m,k*5))
    for p in (response,np.broadcast_to(human,response.shape)):
        ratio=np.ones_like(middle);np.divide(p,middle,out=ratio,where=p>0);jsd+=.5*(p*np.log2(ratio)).sum(axis=2)
    bias=np.abs(response.mean(axis=1)-human.mean(axis=0)).max(axis=1)
    def row_correlation(values,target):
        centered=values-values.mean(axis=1,keepdims=True);y=target-target.mean()
        denominator=np.sqrt(np.square(centered).sum(axis=1)*np.square(y).sum())
        return np.divide(centered@y,denominator,out=np.full(len(values),np.nan),where=denominator>1e-20)
    return dict(J3=J3,J2=J2,normalized=normalized,accuracy_MAE_pp=acc,DT_MAE_ms=dt,RT_MAE_ms=rt,
        cell_accuracy_percent=cellacc,cell_DT_s=celldt,cell_RT_s=cellrt,unique=valid.sum(axis=1),
        response_fraction=valid.mean(axis=1),DT_cells=(nvalid>0).sum(axis=1),
        accuracy_percent=(choices==labels[None,:]).mean(axis=1)*100,
        timeout_fraction=decoded['timeout'].mean(axis=1),tie_fraction=decoded['tie'].mean(axis=1),
        pre_stimulus_crossings=decoded['pre_stimulus_crossing'].sum(axis=1),choice_JSD_bits=jsd.mean(axis=1),max_response_bias=bias,
        accuracy_class_noise_r=row_correlation(cellacc,ref['human_accuracy']*100),
        DT_class_noise_r=row_correlation(celldt,ref['human_DT_s']),RT_class_noise_r=row_correlation(cellrt,ref['human_RT_s']),
        cell_choice=response)

def control_metrics(bg,pref,k):
    correct=pref['choice']==np.tile(np.arange(20)%k,pref['choice'].shape[1]//20)[None,:]
    reps=bg['choice'].shape[1]//20
    recall=np.stack([correct[:,np.tile(np.arange(20)%k,pref['choice'].shape[1]//20)==c].mean(axis=1) for c in range(k)],axis=1)
    background=(~bg['timeout']).sum(axis=1)
    passed=(background<=reps)&((pref['choice']>=0).mean(axis=1)>=.5)&(correct.mean(axis=1)>1/k)&(recall>0).all(axis=1)
    return dict(eligible=passed,background_decisions=background,background_trials=20*reps,
        preferred_accuracy_percent=correct.mean(axis=1)*100,preferred_unique_fraction=(pref['choice']>=0).mean(axis=1))
