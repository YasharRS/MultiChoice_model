"""Recover deterministic failed-fold coefficients for provenance, never retune."""
import hashlib,importlib.util,json,os,sys,time
from datetime import datetime,timezone
from pathlib import Path
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
IND=Path(__file__).resolve().parent;OUT=IND.with_name('filtered_wang_fit_20261118_01')
sys.path.insert(0,str(REPO))
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock
def pin(p):
    p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def read(p):return json.loads(Path(p).read_bytes())
def main():
    source=IND/'fit_W0_CarCow_direction_01.py';assert pin(source)['sha256']=='a33d1aeb488a3c671da06ef2001d35b9aa578e1c97f568a8193fc2c6b92b7eb8'
    spec=importlib.util.spec_from_file_location('_closed_W0_intake_for_provenance',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    folder=OUT/'shared_W0_CarCow_direction_01';report=read(folder/'diagnostic.json');targets=read(folder/'private_transfer_targets.json')
    assert report['diagnostic']['qualified'] is False and report['direction'] is None and report['bounds'] is None
    started,cpu=time.monotonic(),time.process_time()
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):
        data=m.intake(read(IND/'W0_CarCow_rank_one_local_registration_01.json'))
        assert np.array_equal(data['y'],targets['y']) and np.array_equal(data['folds'],targets['folds'])
        U,S,_=np.linalg.svd(data['weights'],full_matrices=False);rank=int(np.sum(S>np.finfo(float).eps*max(data['weights'].shape)*S[0]));Q=U[:,:rank]
        early=np.mean(data['phi'][:,:6],axis=1);X=early-(early@Q)@Q.T
        coefficients=[];strengths=[];predictions=np.full(720,np.nan);residuals=[]
        for f,row in enumerate(report['diagnostic']['folds']):
            train=data['folds']!=f;test=~train;gram=X[train].T@X[train];strength=np.trace(gram)/256
            H=gram+strength*np.eye(256);rhs=X[train].T@data['y'][train];a=np.linalg.solve(H,rhs)
            residual=float(np.max(np.abs(H@a-rhs)));assert residual<1e-12
            predictions[test]=X[test]@a
            mse=float(np.mean((predictions[test]-data['y'][test])**2))
            assert abs(mse-row['scores']['direction']['MSE'])<1e-14 and abs(strength-row['ridge_lambda'])<1e-13
            coefficients.append(a);strengths.append(strength);residuals.append(residual)
        difference=float(np.max(np.abs(predictions-np.array(targets['held_predictions']))));assert difference<1e-12
        weights=folder/'reconstructed_failed_fold_weights_01.npz'
        with weights.open('xb') as stream:np.savez_compressed(stream,coefficients=np.array(coefficients),ridge_strengths=np.array(strengths),projector_basis=Q,source_folds=data['folds'])
    proof=dict(schema='closed_negative_W0_fold_coefficient_provenance_reconstruction_v1',status='verified_negative_unchanged',recorded_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),producer=pin(source),registration=pin(IND/'W0_CarCow_rank_one_local_registration_01.json'),original_diagnostic=pin(folder/'diagnostic.json'),private_reconstructed_weights=pin(weights),coefficients_shape=[5,256],label='Deterministically reconstructed from original pinned normal equations; original producer did not save its in-memory coefficients. These are not claimed to be original saved weight bytes.',maximum_normal_equation_residual=max(residuals),maximum_held_prediction_difference=difference,original_all720_predictions_and_fold_MSE_reproduced=True,scientific_outcome_unchanged=True,full_cohort_final_fit=0,new_parameter_settings=0,new_GPU_work=0,no_candidate_export=True,accepted=False,verification_process_CPU_seconds=time.process_time()-cpu,verification_wall_seconds=time.monotonic()-started,prior_charges_preserved=report['cost'])
    target=IND/'W0_failed_fold_coefficient_provenance_01.json'
    with target.open('x',encoding='utf8') as stream:json.dump(proof,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=proof['status'],review=pin(target),maximum_prediction_difference=difference,CPU_seconds=proof['verification_process_CPU_seconds'])))
if __name__=='__main__':main()
