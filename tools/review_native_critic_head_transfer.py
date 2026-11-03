"""Independent cross-head NLL/Brier replay and physical-rate gauge diagnostic."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
from collections import Counter
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import softmax
from behavioral.pilot.common import read,sha
from behavioral.research.native_conditional_critic import features
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def bound(s):
    if sha(s['path'])!=s['sha256']:raise ValueError('Bound transfer audit input changed')
    return read(s['path'])


def review(report,output):
    tick,cpu=time.monotonic(),time.process_time();report,output=Path(report).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every independent transfer review')
    p=read(report);reg=bound(p['registration']);bank=bound(reg['new_native_bank']);job=bound(reg['new_native_jobs'])['jobs'][0]
    proof=bound(reg['native_critic_TRAIN_review']);model=bound(proof['tasks']['3class']['producer_result'])
    origin=Path(job['evidence_origin_manifest']);cap=HumanBridgeEvidenceCapsule(origin.parent,job['evidence_capsule']['manifest_sha256'],'3class',job['expected_checkpoint_sha256']['3class'])
    if sha(p['predictions']['path'])!=p['predictions']['sha256']:raise ValueError('Saved technical predictions changed')
    saved=np.load(p['predictions']['path'],allow_pickle=False);checked=[];gauge=[]
    for candidate in bank['candidates']:
        if sha(candidate['endpoint_path'])!=candidate['endpoint_sha256']:raise ValueError('Actual native targets changed')
        ids=candidate['image_indices'];setting=candidate['candidate'];lookup={i:at for at,i in enumerate(ids)};q=np.zeros((len(ids),5));seen=set()
        for r in read_native(candidate['endpoint_path']):
            key=r['index'],r['repeat']
            if key in seen:raise ValueError('Repeated physical path')
            seen.add(key);j=r['choice'] if r['choice']>=0 else 3 if r['tie'] else 4;q[lookup[r['index']],j]+=1
        if seen!={(i,r) for i in ids for r in (0,1,2)}:raise ValueError('Actual R3 incomplete')
        q/=3.;samples=[cap.samples['test_noisy'][i] for i in ids];counts=Counter((r['label'],r['source_id']) for r in samples);sources={y:{r['source_id'] for r in samples if r['label']==y} for y in range(3)}
        w=np.array([1/(3*len(sources[r['label']])*counts[r['label'],r['source_id']]) for r in samples]);np.testing.assert_allclose(w.sum(),1.,atol=1e-12,rtol=0)
        e=cap.arrays['source_0']['test_noisy'][ids];c=setting['contrast'];rates=(c*e+(1-c)*e.mean(2,keepdims=True))*(40*setting['gain']/cap.cases['source_0']['positive_scale95'])
        parameters=np.tile([np.log2(setting['gain']/16.),c-1.,setting['circuit']['w_plus']-1.6,setting['circuit']['inhibition_scale']-1.],(len(ids),1));values={}
        for kind in ('temperature','conditional'):
            record=next(f for f in model['fits'] if f['id']==model['final_models'][kind]['fit_id']);design=features(rates,parameters,kind)
            prediction=softmax(np.einsum('nrd,d->nr',design/np.asarray(record['rms']),np.asarray(record['theta'])),axis=1)
            np.testing.assert_allclose(prediction,saved[setting['id']+'_'+kind],atol=1e-12,rtol=0)
            value=dict(NLL=float(sum(-w[i]*sum(q[i]*np.log(prediction[i])) for i in range(len(ids)))),
                Brier=float(sum(w[i]*sum((prediction[i]-q[i])**2) for i in range(len(ids)))))
            original=next(r for r in p['records'] if r['candidate']==setting['id'])['metrics'][kind]
            for name,v in value.items():np.testing.assert_allclose(v,original[name],atol=1e-12,rtol=0)
            values[kind]=value
            # Fixed precomputed physical r(t), w_plus and inhibition; metadata
            # gain changes only its redundant decomposition into e and gain.
            equivalent=parameters.copy();equivalent[:,0]+=np.log2(1.1)
            other=features(rates,equivalent,kind)
            altered=softmax(np.einsum('nrd,d->nr',other/np.asarray(record['rms']),np.asarray(record['theta'])),axis=1)
            tv=.5*np.sum(abs(prediction-altered),axis=1)
            gauge.append(dict(candidate=setting['id'],technical_model=kind,identical_physical_rate_program=True,
                intrinsic_parameters_unchanged=True,gain_metadata_factor=1.1,
                maximum_predicted_response_TV=float(tv.max()),weighted_mean_predicted_response_TV=float(w@tv),
                exact_reparameterization_invariance=bool(tv.max()<=1e-12)))
        gain=1-values['conditional']['NLL']/values['temperature']['NLL']
        checked.append(dict(candidate=setting['id'],NLL_relative_improvement=gain,
            passed=bool(gain>=reg['minimum_NLL_relative_gain'] and values['conditional']['Brier']<=values['temperature']['Brier']+1e-12)))
    result=dict(status='independently_verified_technical_head_transfer_with_gauge_limitation',
        producer_report=dict(path=str(report),sha256=sha(report)),registration=p['registration'],checked=checked,
        all_arms_passed=all(c['passed'] for c in checked),physical_reparameterization_diagnostic=gauge,
        interpretation='The frozen76coefficient emulator predicts both newHnative distributions better than temperature, yet its gain/contrast metadata features are not functions of physical rate programs alone. Useful for oldidentity point proposals, insufficient by itself to justify gradient-based connector learning. Physical-rate/intrinsic-only model should be evaluated before that new use; do not rewrite oldvalidations as failures.',
        no_human_rows_or_new_fit_calls=True,new_native_paths=0,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.report,a.output);print(json.dumps(dict(status=r['status'],all_arms_passed=r['all_arms_passed'])))
