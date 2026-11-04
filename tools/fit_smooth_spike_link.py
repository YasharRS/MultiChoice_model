"""One new K4 link/control: fixed spike basis, smooth zero-preserving evidence.

Human TRAIN only, original source0 and its original three inner source folds.
No Wang submission, raw-human upload, TEST selection or observer rescue.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research import smooth_spike_link as smooth
from behavioral.research.human_spike_bridge import diagnostic_probabilities, choice_summary
from behavioral.research.human_spike_likelihood import crossentropy
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.cpu_fit_slots import reserve
from tools.log_gain_native_api import read,bind,sha,BASE
from tools.screen_nmda_charge_choices import own_rows
from tools.review_human_spike_bridge import target,assignment

REG=ROOT/'research/SMOOTH_SPIKE_LINK_CONTROL_20261104_v30.json'
ALPHAS=(.0001,.001,.01)


def register():
    if REG.exists():raise FileExistsError('Preserve prospective scientific model registration')
    b=ROOT.parent/'work/pooled_human_fit_20261101'
    p=b/'human_spike_bridge_inputs_01/4class/worker_plan.json';plan=read(p)
    sources=('behavioral/research/smooth_spike_link.py','tools/fit_smooth_spike_link.py',
             'tools/review_smooth_spike_link.py','behavioral/research/human_spike_bridge.py')
    value=dict(schema='prospective_K4_activity_gated_softplus_spike_link_control_v30',
        recorded_at=datetime.now(timezone.utc).isoformat(),status='registered_before_new_fits',
        goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261104_v30.json'),
        trigger=bind(ROOT/'research/HUMAN_GUIDED_BRIDGE_LIKELIHOOD_REVIEW_20261102.json'),
        protected_best=bind(ROOT/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json'),
        previous_new_head_timing=bind(ROOT/'research/HUMAN_HEAD_TEMPORAL_OPERATOR_AUDIT_20261102.json'),
        existing_feature_plan=bind(p),existing_TRAIN_feature_review=bind(b/'human_spike_bridge_TRAIN_review_02/TRAIN_verification.json'),
        protocol=bind(b/'protocol_01.json'),task='4class',context='source_0',
        hypothesis='Hard rectification removes signed rival drive and produced nonsmooth optimization failures with noK4 improvement. One smooth positive link tests this specific bridge bottleneck; it does not add image information or establish useful native dynamics.',
        model='e_k(t)=L2norm(phi_t)*logaddexp(0,phi_t@W_k). Same frozen zero-anchored causal RFF256/30bins/3x3 firstspikes; nointercept and no fitted amplitude/temperature. Only W changes, L2 toward fixed visualhead.',
        zero='phi=0 gives e=0 exactly, even though softplus(0)>0. No synthetic spikes or image-specific fixed-total normalization.',
        frozen='SNNcheckpoint295e,activation/RFFbasis03ab,preprocessing,originalvisualTRAINq95=1.1304641207245285 remain fixed. No SNN training. Gain8 only used for domain forecast, not optimized here.',
        objective='Original balanced ownTRAIN fractional-choice crossentropy of time-integrated raw evidence, plus alpha||W-Wvisual||^2. Normalized scores only in CPUloss/diagnostic, never Wanginput.',
        alphas=list(ALPHAS),partition='Exact original source0 human-spike targets/three grouped inner sourcefolds; all five noises/source together. No originalouterheld outcomes parsed.',
        initialization='Fixed visualTRAINhead for every attempt; no search over warmstarts',
        solver='L-BFGS-B,ftol1e-14,gtol1e-7,maxiter2000,maxls50; solver-success/finite/no-worse-start/gradient_inf<=1e-4 unchanged.120s operationalwatchdog/attempt. Preserve every invaliditerate, no validscore.',
        selection='Minimum mean complete3inner held crossentropy,1e-12tie favorsstrongeralpha; finalonefullownTRAINrefit. No alphachange onouterheld.',
        controls=['Frozen visualhead/ReLU','Same frozenvisualhead withnewlink (untrained control)','noise-only choice frequencies learned on eachinnerTRAIN'],
        CPU_gate='Onlyproposalqualification: selectedmodel improves meanJSD/accuracyMAE>=5percent jointly and eachnonworse vsvisualReLU,all3foldJSDimprove,positiveallclassrecall/abovechanceargmax,CE5percentbetterthannoimageanduntrainednewlink,positiveq95 andHzdomain. ActualfullWang controls/choiceguards must stillpass before any humanfitclaim.',
        acceptance='No CPUprobability decoder is a Wangresult. Any nativepromotion requires an explicitlynewcapsule/link/source/controls andpairedcomparison againstprotectedbest; never fool visual-onlyguards.',
        source_sha256={n:sha(ROOT/n) for n in sources},prior_costs=bind(BASE/'log_gain_local_costs_03.json'),
        max_simultaneous_single_thread_fitters=2,attempt_watchdog_seconds=120.,new_neural_jobs=0,new_human_fits=0,held_outcomes_used=False,goal_complete=False)
    write_json(REG,value);return value


def inputs():
    reg=read(REG)
    for name,h in reg['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Prospective registered source changed: '+name)
    for name in ('existing_feature_plan','protocol','existing_TRAIN_feature_review'):
        if bind(reg[name]['path'])!=reg[name]:raise ValueError('Frozen input proof changed')
    if read(reg['existing_TRAIN_feature_review']['path'])['status']!='verified':raise ValueError('Verified frozenfeatures required')
    plan=read(reg['existing_feature_plan']['path']); f=plan['features'];ctx=next(c for c in plan['contexts'] if c['name']=='source_0')
    for key in ('phi','clean_phi','prior','visual_probabilities','fixed_visual_mapping','spike_cache_proof'):
        if bind(f[key]['path'])!=f[key]:raise ValueError('Frozen feature identity changed')
    if bind(ctx['targets']['path'])!=ctx['targets']:raise ValueError('Original ownTRAIN targets changed')
    protocol=read(reg['protocol']['path']);fold=protocol['tasks']['4class']['folds']['source'][0]
    if sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:raise ValueError('Original human source changed')
    own=own_rows(protocol['dataset']['trials_path'],'4class',fold)
    with np.load(ctx['targets']['path'],allow_pickle=False) as z:full,tr,va=z['full'].copy(),z['inner_train'].copy(),z['inner_valid'].copy()
    np.testing.assert_allclose(target(own,f['samples'],4),full,rtol=0,atol=1e-15)
    split=assignment(own,'source',4)
    for i in range(3):
        np.testing.assert_allclose(target([r for r in own if split[r['source_id']]!=i],f['samples'],4),tr[i],rtol=0,atol=1e-15)
        np.testing.assert_allclose(target([r for r in own if split[r['source_id']]==i],f['samples'],4),va[i],rtol=0,atol=1e-15)
    return reg,f,ctx,full,tr,va


def ce(e,counts,lengths):
    ids=np.flatnonzero(counts.sum(1)>0);s=(e[ids]*lengths[None,:,None]).sum(1)
    p=(s+1e-9)/(s.sum(1,keepdims=True)+4e-9)
    return -float(np.sum(counts[ids]*np.log(p))/counts.sum())


def qualify(records,alpha,final_domain):
    valid=[r for r in records if r['alpha']==alpha and r['status']=='converged']
    if len(valid)!=3:return False
    avg=lambda name,key:float(np.mean([r[name][key] for r in valid]))
    old,new=[avg('baseline','choice_jsd'),avg('baseline','accuracy_mae')],[avg('diagnostic','choice_jsd'),avg('diagnostic','accuracy_mae')]
    gains=[1-n/o for n,o in zip(new,old)]
    return bool(min(gains)>=-1e-12 and np.mean(gains)>=.05 and all(r['diagnostic']['choice_jsd']<r['baseline']['choice_jsd'] for r in valid)
        and all(r['diagnostic']['argmax_balanced_accuracy']>.25 and min(r['diagnostic']['recall'])>0 for r in valid)
        and np.mean([r['validation_CE'] for r in valid])<=.95*min(np.mean([r['noimage_CE'] for r in valid]),np.mean([r['untrained_link_CE'] for r in valid]))
        and np.isfinite(final_domain) and 0<=final_domain<=1.)


def run(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve active/terminal attempts; neverduplicate')
    reg,f,ctx,full,tr,va=inputs(); output.mkdir(parents=True)
    phi=np.load(f['phi']['path'],mmap_mode='r',allow_pickle=False);clean=np.load(f['clean_phi']['path'],mmap_mode='r',allow_pickle=False)
    prior=np.load(f['prior']['path'],allow_pickle=False);baseline=np.load(f['visual_probabilities']['path'],allow_pickle=False)
    labels=np.array([s['label'] for s in f['samples']]);noise=np.array([s['noise_level'] for s in f['samples']]);dt=np.array(f['lengths_s'])
    controls=smooth.evidence(phi,prior);initial_CE=[];records=[];cpu,tick=time.process_time(),time.monotonic()
    state=dict(schema='smooth_spike_link_CPU_progress_v30',status='running',pid=os.getpid(),task='4class',context='source_0',registration=bind(REG),completed_attempts=0)
    def progress(**kw):
        state.update(kw,updated_at=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-tick)
        write_json(output/'progress.json',state);print('SMOOTH_LINK '+json.dumps(kw),flush=True)
    with state_lock(output/'result.json'),reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):
        for inner in range(3):
            noimage=np.zeros_like(baseline)
            for level in sorted(set(noise)):
                take=noise==level;prob=tr[inner,take].sum(0);prob=prob/prob.sum()
                noimage[take,:4]=prob
            ni=ce(noimage[:,:4,None].transpose(0,2,1),va[inner],np.array([1.]))
            for alpha in ALPHAS:
                progress(phase='fitting',inner=inner,alpha=alpha)
                record,w=smooth.fit(phi,tr[inner],prior,alpha,dt,seconds=120.,progress=lambda v:progress(inner=inner,alpha=alpha,**v))
                path=output/f'inner{inner}_alpha{alpha:g}_weights.npy';np.save(path,w)
                record.update(inner=inner,weights=bind(path))
                if record['status']=='converged':
                    e=smooth.evidence(phi,w)
                    record.update(validation_CE=ce(e,va[inner],dt),untrained_link_CE=ce(controls,va[inner],dt),noimage_CE=ni,
                        baseline=choice_summary(va[inner],baseline,labels,noise),
                        diagnostic=choice_summary(va[inner],diagnostic_probabilities(e,dt),labels,noise))
                records.append(record);write_json(output/'attempts.json',dict(records=records));progress(completed_attempts=len(records))
        eligible={a:float(np.mean([r['validation_CE'] for r in records if r['alpha']==a])) for a in ALPHAS
                  if sum(r['alpha']==a and r['status']=='converged' for r in records)==3}
        result=dict(schema='smooth_spike_link_ownTRAIN_control_v30',status='invalid_all_regularizers',registration=bind(REG),attempts=records,
                    eligible_alphas=eligible,CPU_proposal_gate_qualified=False,held_human_outcomes_read=False,new_native_paths=0,new_observer_fits=0,
                    protected_best_replaced=False,human_fit_accepted=False,goal_complete=False)
        if eligible:
            minimum=min(eligible.values());alpha=max(a for a,v in eligible.items() if v<=minimum+1e-12)
            progress(phase='final_ownTRAIN_fit',alpha=alpha)
            fitted,w=smooth.fit(phi,full,prior,alpha,dt,seconds=120.,progress=lambda v:progress(alpha=alpha,**v))
            path=output/'final_weights.npy';np.save(path,w);result.update(selected_alpha=alpha,final_attempt=fitted,final_weights=bind(path),status='invalid_final_fit')
            if fitted['status']=='converged':
                ids=np.flatnonzero(full.sum(1)>0); clean_e=smooth.evidence(clean,w);train_e=smooth.evidence(phi[ids],w)
                maximum=float(max(clean_e.max(),train_e.max())*40*f['native_gain']/f['baseline_scale95']*.0001)
                path=output/'final_ownTRAIN_evidence.npz';np.savez_compressed(path,evidence=train_e,indices=ids)
                result.update(status='TRAIN_head_locked',maximum_ownTRAIN_Poisson_step_probability=maximum,
                    clean_visual_TRAIN_positive_evidence_q95_diagnostic_only=float(np.quantile(clean_e[clean_e>0],.95)),
                    actual_native_q95_unchanged=f['baseline_scale95'],ownTRAIN_evidence=bind(path),
                    CPU_proposal_gate_qualified=qualify(records,alpha,maximum))
        result.update(actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
                      prior_costs=reg['prior_costs'],all_invalid_iterates_preserved=True)
        write_json(output/'result.json',result);progress(status='terminal',phase=result['status'],CPU_proposal_gate_qualified=result['CPU_proposal_gate_qualified'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    result=register() if a.register else run(a.output)
    print(json.dumps(dict(status=result['status'],proposal_qualified=result.get('CPU_proposal_gate_qualified'))))
