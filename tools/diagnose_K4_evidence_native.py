"""TRAIN-only frozen K4 evidence/native fidelity, no fitting or held scoring."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
from datetime import datetime, timezone
import argparse,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.kaggle_parallel_vision import write_json
from tools.review_drive_time_native_choices import binding,bound
from tools.fit_pooled_observation import read_native
from tools.check_native_precision_metrics import frequencies,native_metrics
from tools.check_drive_matched_native_metrics import metrics
from bridge.drive_time_capsule import DriveTimeEvidenceCapsule
LOCAL=ROOT.parent/'work/pooled_human_fit_20261101'
REG=ROOT/'research/K4_EVIDENCE_NATIVE_DIAGNOSIS_20261103.json'


def fractions(e, bins=30):
    e=np.asarray(e,dtype=float)
    if e.ndim!=3 or e.shape[1]!=30 or not np.isfinite(e).all() or (e<0).any() or bins not in (1,3,8,15,30):
        raise ValueError('Actual finite nonnegative ordered evidence required')
    widths=np.diff(np.rint(np.linspace(50,1050,31)/.1)*.1)
    z=np.sum(e[:,:bins]*widths[None,:bins,None],axis=1);mass=z.sum(axis=1)
    p=np.zeros((len(z),z.shape[1]+2));positive=mass>0
    p[positive,:z.shape[1]]=z[positive]/mass[positive,None];p[~positive,-1]=1.
    return p


def register():
    if REG.exists(): raise FileExistsError('Keep original diagnosis registration')
    result=dict(schema='registered_K4_TRAIN_evidence_native_fidelity_diagnostic_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),source=binding(__file__),
        R3_review=binding(LOCAL/'native_precision_R3_TRAIN_review_01.json'),
        independent_R3_audit=binding(LOCAL/'native_precision_R3_TRAIN_independent_check_01.json'),
        precision_registration=binding(ROOT/'research/NATIVE_PRECISION_CHOICE_REVIEW_20261103.json'),
        prior_ledger=binding(LOCAL/'native_coverage_inputs_01/preparation.json'),
        question='For five rejected frozen K4 full-family source heads, compare actual native R3 with direct nonnegative evidence before Wang on exactly the same ownTRAIN pilot images.',
        analytic_control='Time-width-weighted class evidence fractions at fixed1/3/8/15/30 prefixes. Zero evidence maps to explicit no-evidence/timeout category, never fake sensory drive. Analytic fractions are a diagnostic, not measured native probabilities or a newly fitted behavioral model.',
        native_control='Exact independently verified actual3repeats/image; report sampling/analytic difference, not evidence that marginal analytic scores prove no-Wang superiority.',
        timing='L is native seconds from stimulus onset; decision-within-input fractions and prefix/full winner agreement diagnostic only, never human DT/RT.',
        scope='No held outcomes, no new fit, no gain/timing selection, no upload. Read only original ownTRAIN count files and frozen evidence/native endpoints.',
        new_fits=0,new_native_paths=0,held_human_outcomes_read=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,result);return result


def diagnose(output):
    output=Path(output).resolve();tick,cpu=time.monotonic(),time.process_time()
    if output.exists(): raise FileExistsError('Preserve every diagnostic result')
    reg=read(REG)
    if binding(__file__)!=reg['source']: raise ValueError('Preregistered diagnostic changed')
    review=bound(reg['R3_review']); audit=bound(reg['independent_R3_audit'])
    if review['status']!='verified' or audit['status']!='verified':raise ValueError('Independent R3 review required')
    precision=bound(reg['precision_registration']);design=bound(precision['design'])
    prepared=bound(design['capsule_preparation']);mref=prepared['tasks']['4class']['capsule_manifest'];m=bound(mref)
    cap=DriveTimeEvidenceCapsule(Path(mref['path']).parent,mref['sha256'],'4class',m['identity']['checkpoint_sha256'])
    inputs=bound(precision['inputs']);task=bound(inputs['tasks']['4class']);samples=task['features']['samples']
    protocol=bound(precision['protocol']);jobs=bound(precision['native_jobs'])
    policy=next(j['decision_readout'] for j in jobs['jobs'] if j['tasks']==['4class'])
    records=[]
    for rec in [r for r in review['records'] if r['task']=='4class']:
        name=rec['context']+'__full';spec=next(c for c in task['contexts'] if c['name']==rec['context'])
        fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==spec['fold'])
        if spec['train_signature']!=fold['train_signature'] or rec['ownTRAIN_signature']!=spec['train_signature']:raise ValueError('Original TRAIN partition changed')
        bound(spec['targets']) if str(spec['targets']['path']).endswith('.json') else None
        if sha(spec['targets']['path'])!=spec['targets']['sha256']:raise ValueError('TRAIN targets changed')
        with np.load(spec['targets']['path'],allow_pickle=False) as z: counts=z['full'].copy()
        rows=[]
        for b in [rec['cached_R1'],*rec['extensions']]:
            if sha(b['path'])!=b['sha256']: raise ValueError('Native endpoint changed')
            rows.extend(read_native(b['path']))
        ids=sorted({r['index'] for r in rows});mass=counts.sum(axis=1)
        if any(mass[i]<=0 or samples[i]['source_id'] not in fold['train_ids'] for i in ids):raise ValueError('A held outcome entered diagnostic')
        if any(mass[i]!=0 for i,s in enumerate(samples) if s['source_id'] not in fold['train_ids']):raise ValueError('Held counts leaked into TRAIN targets')
        p,_,_=frequencies(rows,ids,samples,4,policy)
        e=cap.arrays[name]['test_noisy'];analytic={str(b):metrics(counts,fractions(e,b),samples,ids) for b in (1,3,8,15,30)}
        native=native_metrics(counts,p,samples,ids)
        if abs(native['choice_jsd']-rec['candidate']['choice_jsd'])>1e-12:raise ValueError('Native score changed')
        total=fractions(e);winners=np.argmax(total[:,:4],axis=1);decisions=[r for r in rows if r['choice']>=0]
        lat=np.array([r['L_s'] for r in decisions],dtype=float)
        if not np.isfinite(lat).all() or (lat<0).any():raise ValueError('Invalid actual neural decision time')
        item=dict(context=rec['context'],ownTRAIN_signature=spec['train_signature'],images=len(ids),actual_native_paths=len(rows),
            direct_fraction_prefixes=analytic,actual_native_R3=native,
            neural_latency_median_ms=float(np.median(lat)*1000),
            neural_decision_fraction_within_input_window=float(np.mean(lat<1.)),
            native_choice_agreement_with_full_evidence_winner=float(np.mean([r['choice']==winners[r['index']] for r in decisions])),
            human_accuracy=float(np.mean([np.average(counts[[i for i in ids if samples[i]['label']==c],c]/mass[[i for i in ids if samples[i]['label']==c]],weights=mass[[i for i in ids if samples[i]['label']==c]]) for c in range(4)])),
            native_class_fractions=np.mean(p[ids,:4],axis=0).tolist(),analytic_class_fractions=np.mean(total[ids,:4],axis=0).tolist(),
            zero_evidence_images=int(np.count_nonzero(total[ids,-1])),native_timing_not_human=True)
        records.append(item)
    if len(records)!=5:raise ValueError('All five rejected contexts required')
    summary=dict(mean_direct_full_evidence_JSD=float(np.mean([r['direct_fraction_prefixes']['30']['choice_jsd'] for r in records])),
        mean_native_R3_JSD=float(np.mean([r['actual_native_R3']['choice_jsd'] for r in records])),
        mean_human_accuracy=float(np.mean([r['human_accuracy'] for r in records])),
        mean_native_expected_accuracy=float(np.mean([r['actual_native_R3']['native_expected_balanced_accuracy'] for r in records])))
    result=dict(schema='K4_TRAIN_evidence_native_fidelity_diagnostic_v1',status='verified_diagnostic_not_model_selection',
        registration=binding(REG),created_at=datetime.now(timezone.utc).isoformat(),records=records,summary=summary,
        limitation='Analytic direct decoder has no finite native sampling noise and is not a fitted/validated replacement for Wang. Differences diagnose transfer, not causal biological claims or accepted human fit.',
        new_fits=0,new_native_paths=0,held_human_outcomes_read=False,human_raw_rows_read=False,
        prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();r=register() if a.register else diagnose(a.output)
    print({k:r[k] for k in ('schema','status','summary') if k in r})
