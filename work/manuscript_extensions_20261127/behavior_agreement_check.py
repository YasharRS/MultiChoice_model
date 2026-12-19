"""Independent point-estimate check of image_agreement.py; no resampling or fitting."""
from common import *

record={}
for task in ['3class','4class']:
    ref,a,h,meta=load_task(task)
    assert not h.duplicated(['subject','image']).any()
    x=h.pivot(index='subject',columns='image',values='C').reindex(columns=np.arange(len(ref['labels']))).to_numpy(float)
    model=pd.DataFrame({'image':a['image'],'C':a['C']}).groupby('image')['C'].mean().reindex(np.arange(len(ref['labels']))).to_numpy(float)
    keep=np.isfinite(x).all(axis=0)&np.isfinite(model)
    x=x[:,keep];model=model[keep]
    model_r=[];human_r=[]
    for i in range(20):
        model_r.append(stats.spearmanr(x[i],model).statistic)
        other=np.delete(x,i,axis=0).mean(axis=0)
        human_r.append(stats.spearmanr(x[i],other).statistic)
    out=dict(n_images=int(keep.sum()),mean_model_person=float(np.mean(model_r)),mean_human_LOPO=float(np.mean(human_r)),
        model_person_r=model_r,human_LOPO_r=human_r,unique_subject_image_rows=True,all_20_person_complete_support=True,target_person_explicitly_removed=True)
    target=read(OUT/'data/image_agreement_results.json')['tasks'][task]['Confidence']
    assert out['n_images']==target['n_images']
    np.testing.assert_allclose(model_r,target['estimates']['marginal']['model_person_spearman'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(human_r,target['estimates']['marginal']['human_LOPO_spearman'],rtol=0,atol=1e-12)
    record[task]=out
    print(task,out['n_images'],out['mean_model_person'],out['mean_human_LOPO'])
dump(OUT/'data/behavior_agreement_check.json',dict(method='Independent pandas pivot + scipy.stats.spearmanr, with np.delete target identity before human reference mean.',results=record,all_checks_passed=True))
