"""Frozen native-choice emulator on newly measured H inputs; no human fitting."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import softmax
from behavioral.pilot.common import read,sha
from behavioral.research.native_conditional_critic import features,predict,score,weights
from bridge.incumbent_wang_capsule import EvidenceCapsule
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))


def bound(s):
    if bind(s['path'])!=s:raise ValueError('Immutable native transfer input changed')
    return read(s['path'])


def run(registration,output):
    cpu,tick=time.process_time(),time.monotonic();registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Never repeat an unchanged diagnostic')
    reg=read(registration)
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered diagnostic source changed')
    review=bound(reg['native_critic_TRAIN_review']);task=review['tasks']['3class']
    if review['status']!='verified' or task['status']!='qualified_native_emulator':raise ValueError('Qualified frozen technical model required')
    model=bound(task['producer_result']);bank=bound(reg['new_native_bank']);manifest=bound(reg['new_native_jobs']);job=manifest['jobs'][0]
    if bank['status']!='verified' or bank['native_data_paths']!=810 or bank['jobs_manifest_sha256']!=reg['new_native_jobs']['sha256']:
        raise ValueError('Actual complete native H comparison first')
    cap=EvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    data=model['inputs']
    if sha(data['path'])!=data['sha256']:raise ValueError('Original technical training data changed')
    with np.load(data['path'],allow_pickle=False) as z:oldrates=z['rates'].copy();oldparameters=z['parameters'].copy()
    records=[];saved={};raw=cap.arrays['source_0']['test_noisy']
    for arm in bank['candidates']:
        if sha(arm['endpoint_path'])!=arm['endpoint_sha256']:raise ValueError('New actual H data changed')
        setting=arm['candidate'];ids=arm['image_indices'];rows=read_native(arm['endpoint_path']);q=np.zeros((len(ids),5));lookup={i:j for j,i in enumerate(ids)};streams=set()
        for r in rows:
            key=r['index'],r['repeat']
            if key in streams or r['repeat'] not in (0,1,2):raise ValueError('New H repetition duplicated')
            streams.add(key);column=r['choice'] if r['choice']>=0 else 3 if r['tie'] else 4;q[lookup[r['index']],column]+=1./3
        if streams!={(i,r) for i in ids for r in (0,1,2)}:raise ValueError('Every actual paired R3 trial required')
        e=raw[ids];c=setting['contrast'];rates=(c*e+(1-c)*e.mean(2,keepdims=True))*40*setting['gain']/cap.cases['source_0']['positive_scale95']
        pars=np.tile([np.log2(setting['gain']/16.),c-1.,setting['circuit']['w_plus']-1.6,setting['circuit']['inhibition_scale']-1.],(len(ids),1))
        samples=[cap.samples['test_noisy'][i] for i in ids];labels=np.array([r['label'] for r in samples]);sources=np.array([r['source_id'] for r in samples]);points=np.full(len(ids),setting['id'])
        w=weights(sources,labels,points,np.arange(len(ids)));values={};trust={}
        for kind in ('temperature','conditional'):
            final=model['final_models'][kind];fitted=next(f for f in model['fits'] if f['id']==final['fit_id'])
            design=features(rates,pars,kind);prediction=predict(fitted,design)
            manual=softmax(np.einsum('nrd,d->nr',design/np.asarray(fitted['rms']),np.asarray(fitted['theta'])),axis=1)
            np.testing.assert_allclose(prediction,manual,atol=1e-14,rtol=0)
            measured=score(q,prediction,w);replayed=dict(NLL=-float(np.einsum('n,nr,nr->',w,q,np.log(manual))),Brier=float(np.einsum('n,nr,nr->',w,manual-q,manual-q)))
            for n,v in measured.items():np.testing.assert_allclose(v,replayed[n],atol=1e-12,rtol=0)
            old=features(oldrates,oldparameters,kind);lo=old.min(axis=(0,1));hi=old.max(axis=(0,1));bad=(design<lo-1e-12)|(design>hi+1e-12)
            trust[kind]=dict(program_fraction_outside_training_feature_box=float(np.any(bad,axis=(1,2)).mean()),feature_fraction_outside=float(bad.mean()))
            values[kind]=measured;saved[setting['id']+'_'+kind]=prediction
        gain=1-values['conditional']['NLL']/values['temperature']['NLL']
        qualified=gain>=reg['minimum_NLL_relative_gain'] and values['conditional']['Brier']<=values['temperature']['Brier']+1e-12
        records.append(dict(candidate=setting['id'],programs=len(ids),actual_native_paths=len(rows),metrics=values,feature_box_diagnostic=trust,
            NLL_relative_improvement=gain,passed_preregistered_transfer_check=bool(qualified)))
    output.mkdir(parents=True);np.savez_compressed(output/'technical_predictions.npz',**saved)
    result=dict(status='technical_transfer_diagnostic_complete_not_human_fit',registration=bind(registration),new_native_bank=reg['new_native_bank'],
        original_frozen_technical_models=task['producer_result'],records=records,all_arms_passed=all(r['passed_preregistered_transfer_check'] for r in records),
        predictions=bind(output/'technical_predictions.npz'),new_fit_calls=0,new_native_paths=0,raw_human_rows_read=False,
        human_trained_head_used_as_fixed_test_input=True,held_human_evaluation=False,
        interpretation='New connector/input-program transfer on same ownTRAIN source0 images; independent simulator responses, not new human images/population. Technical probabilities never enter Wang. Successful transfer alone does not validate a newly optimized head.',
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,human_fit_accepted=False,goal_complete=False)
    write_json(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.registration,a.output);print(json.dumps(dict(status=r['status'],all_arms_passed=r['all_arms_passed'])))
