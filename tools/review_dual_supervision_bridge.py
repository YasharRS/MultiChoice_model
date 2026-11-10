"""Independently replay a registered K4/source0 dual-loss TRAIN screen.

This reviewer does not import the producer loss, optimizer, target builder or
selector. Outer-held target archives are never opened.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
import csv, hashlib, json, math, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def bind(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def checked(spec):
    assert bind(spec['path']) == spec, spec['path']
    return Path(spec['path'])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def signature(rows):
    fields = ('trial_id','subject_id','source_id','true_label_vision','choice_vision','noise_level',
              'decision_time_s','reaction_time_s','confidence_0_100','valid_choice','valid_DT','valid_RT','valid_C')
    return fingerprint([tuple(None if isinstance(r[f],float) and not math.isfinite(r[f]) else r[f] for f in fields)
                        for r in sorted(rows,key=lambda r:r['trial_id'])])


def own_rows(protocol, permitted):
    path = protocol['dataset']['trials_path']
    assert bind(path)['sha256'] == protocol['dataset']['trials_sha256']
    kept = []
    with Path(path).open(encoding='utf-8',newline='') as stream:
        for raw in csv.DictReader(stream):
            # Parse outcomes only after the task and source identity filter.
            if raw['task'] != '4class' or raw['source_id'] not in permitted:
                continue
            row = dict(raw)
            for f in ('decision_time_s','reaction_time_s','confidence_0_100','noise_level'):
                row[f] = float(row[f]) if row[f] else float('nan')
            for f in ('true_label_vision','choice_vision'):
                row[f] = int(row[f]) if row[f] else -1
            for f in ('valid_choice','valid_DT','valid_RT','valid_C'):
                assert row[f] in ('True','False')
                row[f] = row[f] == 'True'
            kept.append(row)
    return kept


def counts(rows, samples):
    good = [r for r in rows if r['valid_choice'] and 0 <= r['choice_vision'] < 4
            and r.get('source_context_valid','True') in ('True','true','1',True)]
    tree = defaultdict(lambda:defaultdict(Counter))
    for row in good:
        tree[(row['noise_level'],row['true_label_vision'])][row['subject_id']][row['source_id']] += 1
    index = {(r['source_id'],float(r['noise_level'])):i for i,r in enumerate(samples)}
    result = np.zeros((len(samples),4))
    for row in good:
        branch = tree[(row['noise_level'],row['true_label_vision'])]
        sources = branch[row['subject_id']]
        weight = 1./(len(tree)*len(branch)*len(sources)*sources[row['source_id']])
        at = index[(row['source_id'],row['noise_level'])]
        assert samples[at]['label'] == row['true_label_vision']
        result[at,row['choice_vision']] += weight
    np.testing.assert_allclose(result.sum(),1.,atol=1e-12,rtol=0)
    return result


def ce_and_gradient(weights, phi, targets, lengths):
    ids = np.flatnonzero(targets.sum(1)>0)
    normalized = targets[ids]/targets.sum()
    value = 0.
    gradient = np.zeros_like(weights)
    near, total = 0, 0
    for start in range(0,len(ids),64):
        x = np.asarray(phi[ids[start:start+64]])
        c = normalized[start:start+64]
        raw = np.einsum('ntf,fk->ntk',x,weights,optimize=True)
        strength = np.einsum('ntk,t->nk',np.maximum(raw,0.),lengths,optimize=True)
        denominator = strength.sum(1)+4e-9
        value -= float(np.sum(c*(np.log(strength+1e-9)-np.log(denominator[:,None]))))
        slope = c.sum(1)[:,None]/denominator[:,None]-c/(strength+1e-9)
        gradient += np.einsum('ntf,ntk,nk,t->fk',x,raw>0,slope,lengths,optimize=True)
        near += int(np.count_nonzero(np.abs(raw)<1e-8)); total += raw.size
    return value,gradient,dict(near_ReLU_kinks=near,preactivations=total)


def objective(weights, phi, human, clean, visual, prior, mixing, lengths):
    h,hg,hm = ce_and_gradient(weights,phi,human,lengths)
    v,vg,vm = ce_and_gradient(weights,clean,visual,lengths)
    delta = weights-prior
    penalty = .01*float(np.sum(delta*delta))
    gradient = hg+mixing*vg+.02*delta
    return dict(loss=h+mixing*v+penalty,human_CE=h,visual_CE=v,prior_penalty=penalty,
                gradient_inf=float(np.max(np.abs(gradient))),human_activation=hm,visual_activation=vm)


def probabilities(phi, weights, lengths):
    raw = np.einsum('ntf,fk->ntk',phi,weights,optimize=True)
    totals = np.einsum('ntk,t->nk',np.maximum(raw,0.),lengths,optimize=True)
    p = np.zeros((len(phi),6))
    for i,s in enumerate(totals):
        if not s.sum():p[i,-1]=1.
        elif np.count_nonzero(s==s.max())>1:p[i,-2]=1.
        else:p[i,:4]=s/s.sum()
    return p


def metrics(targets,p,samples):
    mass = targets.sum(1)
    labels = np.array([r['label'] for r in samples]);noises=np.array([r['noise_level'] for r in samples])
    groups = sorted({(noises[i],labels[i]) for i in np.flatnonzero(mass)})
    jsd,acc = [],[]
    for noise,label in groups:
        ids = (mass>0)&(labels==label)&(noises==noise)
        h = np.pad(targets[ids].sum(0)/mass[ids].sum(),(0,2))
        m = np.sum(p[ids]*mass[ids,None],axis=0)/mass[ids].sum()
        middle=.5*(h+m);v=0.
        for a in (h,m):
            positive=a>0
            v+=.5*float(np.sum(a[positive]*np.log(a[positive]/middle[positive])))/np.log(2)
        jsd.append(v);acc.append(abs(h[label]-m[label]))
    winner=p.argmax(1)
    recall=[float(np.average(winner[(mass>0)&(labels==c)]==c,weights=mass[(mass>0)&(labels==c)])) for c in range(4)]
    return dict(choice_jsd=float(np.mean(jsd)),accuracy_mae=float(np.mean(acc)),
                argmax_balanced_accuracy=float(np.mean(recall)),recall=recall)


def review(registration, fits):
    registration, fits = Path(registration).resolve(), Path(fits).resolve()
    tick=time.perf_counter();cpu=time.process_time()
    reg=read(registration);run=read(fits/'run.json')
    assert run['registration']==bind(registration) and run['status']=='CPU_screen_complete'
    assert 9 <= len(run['attempts']) <= 11 and not run['ready_for_native_preparation']
    assert reg['contexts']==['source_0'] and reg['lambdas']==[0,.25,1] and reg['alpha']==.01
    assert reg['optimizer_options']==dict(maxiter=2000,maxls=50,ftol=1e-14,gtol=1e-7)
    assert reg['acceptance_gradient_inf']==1e-4 and reg['held_outcomes_used'] is False
    for name,digest in reg['source_sha256'].items():assert bind(ROOT/name)['sha256']==digest
    checked(reg['prior_costs']);inspection=read(checked(reg['input_inspection']))
    assert run['inspection']==reg['input_inspection'] and run['prior_costs']==reg['prior_costs']
    prepared=read(checked(reg['prepared_manifest']));plan=read(checked(inspection['worker_plan']))
    old=read(checked(inspection['feature_TRAIN_review']))
    assert old['status']=='verified' and old['prepared']==reg['prepared_manifest'] and old['contexts_verified']==20
    assert plan['features']==inspection['features'] and plan['task']=='4class'
    features=plan['features'];assert features['classes']==['car','cow','cup','pear']
    assert features['case_identity']['checkpoint_sha256']=='295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b'
    for field in ('phi','clean_phi','prior','visual_probabilities','fixed_visual_mapping','fixed_basis_manifest','spike_cache_proof'):
        checked(features[field])
    phi=np.load(features['phi']['path'],mmap_mode='r',allow_pickle=False)
    clean=np.load(features['clean_phi']['path'],mmap_mode='r',allow_pickle=False)
    prior=np.load(features['prior']['path'],allow_pickle=False)
    assert phi.shape==(720,30,256) and clean.shape==(1496,30,256) and prior.shape==(256,4)
    assert all(a.dtype==np.float64 for a in (phi,clean,prior))
    meta=read(checked(inspection['clean_visual_samples']))
    ids=[i for i,r in enumerate(meta) if r['noise_level']==0.]
    labels=np.array([meta[i]['label'] for i in ids]);support=np.bincount(labels,minlength=4)
    assert fingerprint(ids)==inspection['clean_visual_indices_sha256'] and fingerprint(labels.tolist())==inspection['clean_visual_labels_sha256']
    assert support.tolist()==[374]*4 and all(meta[i]['split']=='train_augmented' for i in ids)
    visual=np.zeros((1496,4));visual[np.arange(1496),labels]=1./(4*support[labels])
    np.testing.assert_allclose(visual.sum(0),np.full(4,.25),rtol=0,atol=1e-14)
    lengths=np.array(features['lengths_s'])
    np.testing.assert_allclose(lengths,np.diff(np.rint(np.linspace(50.,1050.,31)/.1)*.1)/1000,atol=1e-15,rtol=0)
    protocol=read(checked(prepared['protocol']))
    outer=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    assert not set(outer['train_ids'])&set(outer['validation_ids'])
    own=own_rows(protocol,set(outer['train_ids']))
    ctx=next(c for c in plan['contexts'] if c['name']=='source_0')
    assert signature(own)==ctx['train_signature']==outer['train_signature'] and len(own)==11200
    with np.load(checked(ctx['targets']),allow_pickle=False) as z:
        full,tr,va=z['full'],z['inner_train'],z['inner_valid']
    np.testing.assert_allclose(counts(own,features['samples']),full,atol=1e-15,rtol=0)
    assigned={}
    for label in range(4):
        members={r['source_id'] for r in own if r['true_label_vision']==label}
        members=sorted(members,key=lambda s:hashlib.sha256(('human-spike-bridge|seed0|source|'+s).encode()).hexdigest())
        assigned.update({s:i%3 for i,s in enumerate(members)})
    for fold in range(3):
        a=[r for r in own if assigned[r['source_id']]!=fold];b=[r for r in own if assigned[r['source_id']]==fold]
        assert signature(a)==ctx['inner_partitions'][fold]['train_signature']
        assert signature(b)==ctx['inner_partitions'][fold]['validation_signature']
        np.testing.assert_allclose(counts(a,features['samples']),tr[fold],atol=1e-15,rtol=0)
        np.testing.assert_allclose(counts(b,features['samples']),va[fold],atol=1e-15,rtol=0)
    records=[];accepted=[];invalid=[];replayed=[];all_diagnostics={};validation={}
    for key,payload in run['attempts'].items():
        record=read(checked(payload['record']))
        assert record['initial_weights']=='exact_visual_prior' and record['normalized_loss_terms']
        assert record['solver_options']==reg['optimizer_options'] and record['accepted_gradient_limit']==1e-4
        assert not record['held_outcomes_used'] and not record['Wang_simulated']
        human=full if record['stage']=='final' else tr[record['inner_fold']]
        if record['status']=='deadline':
            assert payload['model'] is None and 'validation_human_CE' not in record and 'diagnostic' not in record
            first=objective(prior,phi,human,clean,visual,prior,record['mixing'],lengths)
            np.testing.assert_allclose(first['loss'],record['initial_loss'],rtol=1e-10,atol=1e-12)
            records.append(record);invalid.append(key)
            replayed.append(dict(key=key,record=payload['record'],status='deadline',
                classification='attempt_watchdog_no_terminal_weights',initial_loss=first['loss'],
                acceptance_verified=True,valid_behavioral_score_assigned=False))
            continue
        with np.load(checked(payload['model']),allow_pickle=False) as z:weights=z['weights']
        assert weights.shape==(256,4) and np.isfinite(weights).all()
        actual=objective(weights,phi,human,clean,visual,prior,record['mixing'],lengths)
        first=objective(prior,phi,human,clean,visual,prior,record['mixing'],lengths)
        for field in ('loss','gradient_inf','human_CE','visual_CE','prior_penalty'):
            np.testing.assert_allclose(actual[field],record[field],rtol=1e-8,atol=2e-10)
        np.testing.assert_allclose(first['loss'],record['initial_loss'],rtol=1e-10,atol=1e-12)
        valid=bool(record['solver_success'] and actual['loss']<=first['loss']+1e-12 and actual['gradient_inf']<=1e-4)
        assert valid==(record['status']=='converged')
        row=dict(key=key,record=payload['record'],model=payload['model'],status=record['status'],
                 mixing=record['mixing'],stage=record['stage'],inner_fold=record['inner_fold'],
                 independent=actual,initial_loss=first['loss'],solver_success=record['solver_success'],
                 iterations=record['iterations'],message=record['message'],acceptance_verified=True)
        if valid:
            accepted.append(key)
            if record['stage']=='inner':
                target=va[record['inner_fold']]
                ce,_,_=ce_and_gradient(weights,phi,target,lengths)
                np.testing.assert_allclose(ce,record['validation_human_CE'],atol=1e-12,rtol=1e-10)
                diagnostic=metrics(target,probabilities(phi,weights,lengths),features['samples'])
                for field in diagnostic:np.testing.assert_allclose(diagnostic[field],record['diagnostic'][field],atol=1e-12,rtol=1e-10)
                validation[record['mixing'],record['inner_fold']]=ce
                all_diagnostics[record['mixing'],record['inner_fold']]=diagnostic
                row['validation_human_CE']=ce
        else:
            assert 'validation_human_CE' not in record and 'diagnostic' not in record
            invalid.append(key)
            row['classification']='iteration_limit' if not record['solver_success'] else 'ftol_stop_above_original_gradient_guard'
            row['valid_behavioral_score_assigned']=False
        records.append(record);replayed.append(row)
        print('REVIEWED '+key+' '+record['status'],flush=True)
    eligible={m:float(np.mean([validation[m,i] for i in range(3)])) for m in (0.,.25,1.) if all((m,i) in validation for i in range(3))}
    selected=max(m for m,v in eligible.items() if v<=min(eligible.values())+1e-12) if eligible else None
    assert len(run['contexts'])==1
    context=run['contexts'][0]
    assert selected==context['selected_mixing']
    assert set(context['inner_human_CE'])=={str(m) for m in eligible}
    for mixing,value in eligible.items():
        np.testing.assert_allclose(value,context['inner_human_CE'][str(mixing)],atol=1e-12,rtol=0)
    baseline_p=np.load(features['visual_probabilities']['path'],allow_pickle=False)
    independent_p=probabilities(phi,prior,lengths)
    np.testing.assert_allclose(baseline_p,independent_p,atol=1e-12,rtol=0)
    summaries={}
    pools={'visual':[metrics(va[i],baseline_p,features['samples']) for i in range(3)]}
    if selected is not None:pools['selected']=[all_diagnostics[selected,i] for i in range(3)]
    for name,items in pools.items():
        summaries[name]={field:np.mean([item[field] for item in items],axis=0).tolist() for field in items[0]}
        if selected is not None:
            reported=context['inner_diagnostic' if name=='selected' else 'visual_inner_diagnostic']
            for field in reported:np.testing.assert_allclose(reported[field],summaries[name][field],atol=1e-12,rtol=0)
    expected_finals=set() if selected is None else {str(m) for m in {0.,selected}}
    assert set(context['finals'])==expected_finals and len(records)==9+len(expected_finals)
    final_checks={}
    for mixing,final in context['finals'].items():
        corresponding=[r for r in records if r['stage']=='final' and r['mixing']==float(mixing)]
        assert len(corresponding)==1 and final['status']==corresponding[0]['status']
        if final['status']!='converged':
            assert not final['ownTRAIN_gate_qualified'] and 'evidence' not in final
            final_checks[mixing]=dict(status=final['status'],gate=False)
            continue
        checked(final['evidence'])
        with np.load(final['evidence']['path'],allow_pickle=False) as z:all_e,weights=z['evidence'],z['weights']
        np.testing.assert_allclose(all_e,np.maximum(np.einsum('ntf,fk->ntk',phi,weights,optimize=True),0.),atol=1e-12,rtol=1e-12)
        maximum=max(all_e.max(),np.maximum(np.einsum('ntf,fk->ntk',clean,weights,optimize=True),0.).max())*40*features['native_gain']/features['baseline_scale95']*.0001
        assert final['frozen_visual_TRAIN_q95']==features['baseline_scale95']
        np.testing.assert_allclose(maximum,final['maximum_Poisson_step_probability'],atol=1e-14,rtol=1e-12)
        gate=bool(float(mixing)==selected and summaries['selected']['choice_jsd']<summaries['visual']['choice_jsd']-1e-12
            and summaries['selected']['accuracy_mae']<summaries['visual']['accuracy_mae']-1e-12
            and summaries['selected']['argmax_balanced_accuracy']>.25 and min(summaries['selected']['recall'])>0
            and 0<=maximum<=1)
        assert final['ownTRAIN_gate_qualified']==gate
        final_checks[mixing]=dict(status=final['status'],gate=gate,maximum_Poisson_step_probability=float(maximum))
    cpu_charge=sum(r['process_seconds'] for r in records)
    np.testing.assert_allclose(cpu_charge,run['charged_process_seconds'],atol=1e-12,rtol=0)
    return dict(schema='independent_dual_supervision_TRAIN_review_v1',status='verified',
        registration=bind(registration),producer_run=bind(fits/'run.json'),source=bind(__file__),
        prior_feature_review=inspection['feature_TRAIN_review'],protocol=prepared['protocol'],
        provenance='Frozen identities, basis, feature bytes, clean label order and original ownTRAIN partitions rehashed; ownTRAIN counts rebuilt independently',
        ownTRAIN_rows=len(own),visual_TRAIN_images=len(clean),visual_class_support=support.tolist(),
        separately_normalized_human_and_visual_mass=1.,original_gradient_guard=1e-4,
        attempts_verified=len(replayed),accepted_fits=len(accepted),invalid_fits=len(invalid),attempts=replayed,
        eligible_mixing_values=list(eligible),selected_mixing=selected,inner_diagnostics=summaries,final_checks=final_checks,
        valid_dual_partial_CE_deltas_vs_lambda0=[dict(mixing=m,inner_fold=i,delta=validation[m,i]-validation[0.,i])
            for m in (.25,1.) for i in range(3) if (m,i) in validation and (0.,i) in validation],
        result='Original selection, convergence exclusions, diagnostic scores and frozen rate scales independently reproduced. No additional fitting or model promotion performed.',
        raw_humans_uploaded=False,outer_held_targets_opened=False,outer_held_outcomes_scored=False,
        source_rows_filtered_before_outcome_parsing=True,new_fits=0,new_native_paths=0,calibrations_fitted=0,
        producer_charge_process_seconds=cpu_charge,review_process_seconds=time.process_time()-cpu,
        review_wall_seconds=time.perf_counter()-tick,created_at=datetime.now(timezone.utc).isoformat(),
        human_fit_accepted=False,goal_complete=False)



def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits',type=Path,required=True)
    parser.add_argument('--registration',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    output=args.output.resolve()
    if output.exists():
        raise FileExistsError('Preserve every independent verification record')
    output.mkdir(parents=True)
    try:
        result=review(args.registration,args.fits)
    except Exception as exc:
        with (output/'verification_failure_01.json').open('x',encoding='utf-8') as stream:
            json.dump(dict(status='failed',error=type(exc).__name__+': '+str(exc),source=bind(__file__)),stream,indent=2)
        raise
    with (output/'TRAIN_verification.json').open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps({key:result[key] for key in ('status','attempts_verified','accepted_fits','invalid_fits','selected_mixing','producer_charge_process_seconds','review_process_seconds')}))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
