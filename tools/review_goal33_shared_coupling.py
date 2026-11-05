"""Independent TRAIN count and convex KKT certificate replay; no refitting."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research.goal32_native_objective import bind,bound,own_rows
from tools.review_goal33_choice_envelope import pooled
from tools.kaggle_parallel_vision import write_json


def review(manifest,output):
    if Path(output).exists():raise FileExistsError('Preserve independent reviews')
    cpu,tick=time.process_time(),time.monotonic();saved=bound(bind(manifest));reg=bound(saved['registration'])
    obj=bound(reg['objective']);protocol=bound(obj['protocol']);dataset=protocol['dataset']
    if bind(dataset['trials_path'])['sha256']!=dataset['trials_sha256']:raise ValueError('Original human bytes changed')
    checks={}
    for task,spec in saved['tasks'].items():
        d=bound(spec);k=int(task[0]);score=bound(reg['parents'][task]);fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        if d['parent_measurement']!=reg['parents'][task] or d['original_TRAIN_signature']!=fold['train_signature']:
            raise ValueError('Wrong parent/head/ownTRAIN ownership')
        train=own_rows(dataset['trials_path'],task,fold);h=pooled(train,k,True);endpoint=score['candidate_endpoint']
        if bind(endpoint['path'])!=endpoint:raise ValueError('Actual parent endpoints changed')
        native=[r for r in map(json.loads,Path(endpoint['path']).read_text().splitlines()) if r['source_id'] in set(fold['train_ids'])]
        m=pooled(native,k,False);groups=sorted(h)
        if groups!=sorted(m) or len(native)*20!=len(train):raise ValueError('Complete original support required')
        H=[[h[g][j] for j in range(k)] for g in groups];M=[[m[g][j] for j in range(k)] for g in groups]
        np.testing.assert_allclose(H,d['local_only_original_human_response_matrix'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(M,d['local_only_original_native_response_matrix'],rtol=0,atol=1e-12)
        f=d['coupling_direction'];C=f['matrix'];rho=reg['rho'];duals=f['certificate']['row_equality_duals']
        if bind(d['portable_weights']['path'])!=d['portable_weights']:raise ValueError('Learned weights changed')
        with np.load(d['portable_weights']['path'],allow_pickle=False) as z:
            if set(z.files)!={'C_direction','maximum_direction_strength'} or z['C_direction'].dtype!=np.float64:
                raise ValueError('Portable payload must contain only learned full-precision weights')
            np.testing.assert_array_equal(z['C_direction'],C)
            if float(z['maximum_direction_strength'])!=f['maximum_direction_strength']:raise ValueError('Direction scale changed')
        residual=[[sum(M[g][i]*C[i][j] for i in range(k))-H[g][j] for j in range(k)] for g in range(len(groups))]
        loss=sum(v*v for row in residual for v in row)/len(groups)+rho*sum((C[i][j]-(i==j))**2 for i in range(k) for j in range(k))
        original=sum((M[g][j]-H[g][j])**2 for g in range(len(groups)) for j in range(k))/len(groups)
        gradient=[[2*sum(M[g][i]*residual[g][j] for g in range(len(groups)))/len(groups)+2*rho*(C[i][j]-(i==j)) for j in range(k)] for i in range(k)]
        maximum_kkt=0.;primal=0.
        for i in range(k):
            primal=max(primal,abs(sum(C[i])-1))
            for j in range(k):
                x=C[i][j];lo=.5 if i==j else 0.;g=gradient[i][j]+duals[i]
                primal=max(primal,max(0,lo-x,x-1))
                violation=max(0,-g) if x<=lo+1e-8 else max(0,g) if x>=1-1e-8 else abs(g)
                maximum_kkt=max(maximum_kkt,violation)
        if (not f['solver_success'] or not np.isfinite(C).all() or loss>original+1e-12 or primal>1e-9 or maximum_kkt>1e-5
                or abs(loss-f['objective'])>1e-12 or abs(original-f['identity_objective'])>1e-12):
            raise ValueError('Independent convex feasibility/objective/KKT certificate failed')
        deficits=[1-C[i][i] for i in range(k) if 1-C[i][i]>1e-12]
        strength=min(4.,min(.5/v for v in deficits)) if deficits else 0.
        if strength!=f['maximum_direction_strength']:raise ValueError('Static class semantic bound differs')
        if np.min(np.diag(np.eye(k)+strength*(np.array(C)-np.eye(k))))<.5-1e-12:raise ValueError('Effective class identity would be erased')
        checks[task]=dict(result=spec,actual_human_TRAIN_rows=len(train),actual_native_TRAIN_paths=len(native),
            independent_objective=loss,independent_identity_objective=original,KKT_inf=maximum_kkt,primal_inf=primal,
            portable_only_learned_weights=True,positive_definite_regularization_rho=rho,model_fit_or_improvement_established=False)
    result=dict(schema='independent_static_class_coupling_direction_review_v33',status='verified_TRAIN_proposal_directions_not_native_fits',
        manifest=bind(manifest),source=bind(__file__),tasks=checks,held_human_outcomes_read=False,
        new_fits=0,new_native_paths=0,raw_human_or_target_upload=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(Path(output),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=review(a.manifest,a.output);print(json.dumps(dict(status=v['status'],tasks={t:r['KKT_inf'] for t,r in v['tasks'].items()},new_native_paths=0)))
