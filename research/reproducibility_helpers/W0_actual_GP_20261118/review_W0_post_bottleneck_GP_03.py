"""Independent scalar and Gaussian-algebra replay; no optimizer or native run."""
from contextlib import ExitStack
from datetime import datetime,timezone
import hashlib,importlib.util,json,math,os
from pathlib import Path
import sys,time
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"
import numpy as np
from scipy.stats import qmc
BASE=Path(r"C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project")
REPO=Path(r"C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart")
OUT=BASE/"output/filtered_wang_fit_20261118_01";IND=Path(__file__).resolve().parent
P=OUT/"W0_post_bottleneck_GP_01"
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size)
def checked(p):assert pin(p["path"])["sha256"]==p["sha256"];return read(p["path"])
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    result=IND/"W0_post_bottleneck_GP_independent_review_03.json";assert not result.exists()
    common=load(IND/"cpu_terminal_stage_lifecycle_02.py","_post_GP_review_slot")
    runtime=IND/"W0_post_bottleneck_GP_review_runtime_03.json";state=dict(pid=os.getpid(),status="waiting_for_slot",stages=[])
    with common.numerical_slot(common._lock_factory(),Path(r"C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work/native_intrinsic_observer_coordination"),state,runtime):
        start,cpu=time.monotonic(),time.process_time()
        scalar=load(IND/"review_actual_W0_jointLP02_intrinsic_R3_02.py","_independent_W0_target_and_scores")
        report=read(P/"proposal_report.json");reg=checked(report["registered_method"])
        prior=checked(reg["history"]);advance=checked(report["actual_advance"]);history=checked(advance["actual_history"])
        for name in ("records","rounds","trust_radius","plateau_rounds","bridge_cost_ancestry","target_sha256","selected_head_sha256"):
            assert prior[name]==history[name],name
        assert history["post_bottleneck_scheduling_policy"]["deferred_unsubmitted_GP_R3_request"]==reg["deferred_request"]
        assert prior["next_request"]==reg["deferred_request"]
        lock=checked(reg["bridge_lock"]);target=checked(lock["target"]);scalar.human_rebuild(target)
        assert target["observations"]==14324 and target["images"]==720 and target["participants"]==20
        r1=sorted((r for r in history["records"] if r["repeat_ids"]==[0]),key=lambda r:tuple(r["coordinates"]))
        assert len(r1)==7 and len(history["records"])==len(prior["records"]) and history["plateau_rounds"]==2
        n=len(r1)
        assert checked(reg["repeat_noise_review"])["no_fit"] and checked(reg["bottleneck_review"])["required_bottleneck_review"]
        assert history["post_bottleneck_scheduling_policy"]["plateau_not_reset"] is True
        reference=next(r for r in r1 if not any(r["coordinates"]))
        baseline=scalar.manual_score(target,checked(reference["endpoints"]),lock["DT_offset_s"])
        GUARDS=("accuracy_mae","choice_jsd","max_response_bias","tie_fraction","timeout_fraction")
        actual=[]
        for r in r1:
            rows=checked(r["endpoints"]);assert len(rows)==720 and {v["index"] for v in rows}==set(range(720))
            checked(r["native_validation"])
            score=scalar.manual_score(target,rows,lock["DT_offset_s"]);scalar.compare_score(score,checked(r["score"]))
            actual.append([score["J"],*(score["metrics"][g]-baseline["metrics"][g] for g in GUARDS)])
        gp=checked(report["GP_diagnostics"]);observations=checked(report["actual_R1_observations"])
        cachepin=report["posterior_cache"];assert pin(cachepin["path"])["sha256"]==cachepin["sha256"]
        z=np.load(cachepin["path"],allow_pickle=False)
        X,Y,noise,query=(z[k] for k in ("X","Y","likelihood_variance","query"))
        np.testing.assert_array_equal(X,np.array([r["coordinates"] for r in r1]))
        np.testing.assert_allclose(Y,actual,rtol=0,atol=1e-12)
        c=len(query)-n
        assert X.shape==(n,4) and Y.shape==noise.shape==(n,6) and 8<=c<=64
        assert c==gp["acquisition_candidates"]
        assert gp["actual_training_observations"]==n and gp["pending_points"]==0 and gp["pending_points_added_as_observations"]==0
        assert gp["noise"]["R3_rows_added_as_training_observations"]==0 and len(observations)==n
        np.testing.assert_array_equal(noise,gp["noise"]["likelihood_variance"])
        # All actual R3 noise values are a diagonal likelihood, not new scores.
        sources=checked(report["actual_R3_noise"])
        for entry in sources["noise"]:
            per=entry["per_repeat"];assert [v["repeat"] for v in per]==[0,1,2]
            metadata=entry["metadata"];assert metadata["repeat_ids"]==[0,1,2] and metadata["neurons"]==4000
        tr=gp["trust_region"];assert tr["radius"]==prior["trust_radius"]==1.
        lower,upper=np.array(tr["lower"]),np.array(tr["upper"])
        expected=lower+qmc.Sobol(4,scramble=True,seed=reg["seed"]).random_base2(6)*(upper-lower)
        expected=np.array([x for x in expected if not any(np.max(np.abs(x-old))<1e-8 for old in X)])
        np.testing.assert_array_equal(query[:n],X);np.testing.assert_array_equal(query[n:],expected)
        def kernel(a,b):
            dist=np.sqrt(((a[:,None,:]-b[None,:,:])**2).sum(axis=-1));v=np.sqrt(5.)*dist
            return (1+v+5*dist**2/3)*np.exp(-v)
        K=kernel(X,X);cross=kernel(X,query);test=kernel(query,query)
        center=Y.mean(axis=0);amplitude=np.maximum(Y.std(axis=0,ddof=1),np.sqrt(np.median(noise,axis=0)))
        means=[];covs=[];weights=[]
        for j in range(6):
            A=K+np.diag(noise[:,j]/amplitude[j]**2)+np.eye(n)*1e-12
            alpha=np.linalg.solve(A,(Y[:,j]-center[j])/amplitude[j]);weights.append(alpha)
            means.append(center[j]+amplitude[j]*(cross.T@alpha))
            covariance=amplitude[j]**2*(test-cross.T@np.linalg.solve(A,cross))
            covs.append((covariance+covariance.T)*.5)
        means=np.array(means).T;covs=np.array(covs)
        np.testing.assert_allclose(means,z["posterior_mean"],rtol=0,atol=1e-10)
        np.testing.assert_allclose(covs,z["posterior_covariance"],rtol=0,atol=1e-10)
        rng=np.random.default_rng(reg["seed"]);base_z=rng.standard_normal((256,n,6));new_z=rng.standard_normal((256,6))
        base=np.empty_like(base_z);candidate=np.empty((256,c,6))
        for j in range(6):
            block=covs[j,:n,:n]+np.eye(n)*1e-12
            L=np.linalg.cholesky(block);draws=base_z[:,:,j]@L.T
            base[:,:,j]=means[:n,j]+draws
            cross2=covs[j,:n,n:];solved=np.linalg.solve(block,cross2)
            var=np.diag(covs[j,n:,n:])-(cross2*solved).sum(axis=0)
            assert var.min()>-1e-10
            candidate[:,:,j]=means[n:,j]+draws@solved+new_z[:,j,None]*np.sqrt(np.maximum(var,0))
        index=r1.index(reference);assert index==int(z["reference_index"])
        base[:,index,1:]=0
        feasible=np.all(base[:,:,1:]<=0,axis=-1);best=np.where(feasible,base[:,:,0],np.inf).min(axis=1)
        candidate_feasible=np.all(candidate[:,:,1:]<=0,axis=-1)
        acquisition=(np.maximum(best[:,None]-candidate[:,:,0],0)*candidate_feasible).mean(axis=0)
        probability=candidate_feasible.mean(axis=0)
        np.testing.assert_allclose(acquisition,z["constrained_noisy_EI"],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(probability,z["guard_feasibility_probability"])
        selected=int(np.argmax(acquisition));proposal=gp["proposal"]
        np.testing.assert_array_equal(query[n+selected],proposal["coordinates"])
        assert abs(acquisition[selected]-proposal["constrained_noisy_expected_improvement"])<1e-10
        assert probability[selected]==proposal["posterior_native_guard_feasibility_probability"]
        envelope=checked(advance["next_request"]);assert envelope["kind"]=="intrinsic_Bayesian_R1_step"
        assert envelope["accepted"] is False and envelope["actual_native_measurements_required"] is True
        registry=checked(lock["parameter_registry"])
        params=envelope["points"][0]["parameters"]
        for j,entry in enumerate(registry["parameters"]):
            value=entry["center"]+query[n+selected,j]*entry["step"]
            assert value==params[entry["name"]] and entry["lower"]<=value<=entry["upper"]
        assert not any(params==r["parameters"] for r in r1)
        assert params["w_minus"]==1-.15*(params["w_plus"]-1)/.85
        assert all(t["repeat_ids"]==[0] and t["class_gain_spec"]==lock["selected_class_gain_spec"] for t in envelope["native_request"]["trials"])
        assert envelope["native_request"]["trials"][1]["parameters"]==params
        assert report["new_native_runs"]==report["remote_operations"]==0 and not report["accepted"]
        weights_path=P/"independently_reconstructed_GP_weights.npz"
        with weights_path.open("xb") as f:np.savez_compressed(f,alpha=np.array(weights),center=center,amplitude=amplitude)
        review=dict(schema="independent_W0_post_bottleneck_GP_review_v1",status="passed",reviewed_at=datetime.now(timezone.utc).isoformat(),reviewer=pin(__file__),
            proposal_report=pin(P/"proposal_report.json"),cache=cachepin,observations=report["actual_R1_observations"],history=advance["actual_history"],next_request=advance["next_request"],
            human_rows=14324,images=720,actual_R1_points=n,all_scalar_metrics_independently_reproduced=True,all_past_records_costs_stopping_state_preserved=True,
            exact_Gaussian_mean_covariance_replayed=True,all_actual_noisy_constrained_EI_and_feasibility_values_replayed=True,acquisition_candidates=c,MC_seed=reg["seed"],
            posterior_max_abs_difference=float(np.max(np.abs(means-z["posterior_mean"]))),acquisition_max_abs_difference=float(np.max(np.abs(acquisition-z["constrained_noisy_EI"]))),
            reconstructed_GP_weights=pin(weights_path),proposal=proposal,parameters=params,
            predictions_are_not_native_results=True,accepted=False,new_optimizer_calls=0,new_native_runs=0,
            verification_CPU_seconds=time.process_time()-cpu,verification_wall_seconds=time.monotonic()-start)
        with result.open("x",encoding="utf8") as f:json.dump(review,f,indent=2);f.write("\n")
        print(json.dumps(dict(review=pin(result),parameters=params,accepted=False)))

if __name__=="__main__":main()
