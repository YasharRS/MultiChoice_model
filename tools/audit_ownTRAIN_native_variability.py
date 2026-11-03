"""Audit same-image choice variability in existing, ownTRAIN native measurements."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from datetime import datetime,timezone
from functools import lru_cache
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from tools.native_step_behavior_inputs import bind,bound,reference_inputs
from tools.review_native_residual_observers import direct_probabilities,direct_scores
from tools.fit_pooled_observation import read_native
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import normalized_rows,endpoint_valid
from behavioral.research.wang_bo_observation import own_pilot_rows
from tools.review_native_residual_rank1 import observed_counts
from tools.kaggle_parallel_vision import write_json

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
REG=ROOT/'research/OWNTRAIN_NATIVE_VARIABILITY_AUDIT_20261103_v29_03.json'


def pair_disagreement(counts):
    counts=np.asarray(counts)
    if counts.ndim!=2 or not np.isfinite(counts).all() or (counts<0).any() or (counts!=np.floor(counts)).any():
        raise ValueError('Actual nonnegative integer response counts required')
    n=counts.sum(axis=1)
    if (n<2).any():raise ValueError('Do not impute missing pair support')
    return 1.-np.sum(counts*(counts-1),axis=1)/(n*(n-1))


def balanced(values,ids,samples,k):
    groups={(float(samples[i]['noise_level']),int(samples[i]['label'])) for i in ids}
    if len(groups)!=5*k:raise ValueError('Every original class/noise group required')
    return float(np.mean([np.mean([values[j] for j,i in enumerate(ids) if (float(samples[i]['noise_level']),int(samples[i]['label']))==g]) for g in sorted(groups)]))


def raw_counts(rows,samples,k):
    """Recount distinct observed people; weighted target masses are not counts."""
    lookup={(r['source_id'],float(r['noise_level'])):i for i,r in enumerate(samples)}
    if len(lookup)!=len(samples):raise ValueError('Unique source/noise alignment required')
    counts=np.zeros((len(samples),k),dtype=np.int64);seen=set()
    for row in normalized_rows(rows,k):
        if not endpoint_valid(row,'choice'):continue
        key=row['subject_id'],row['source_id'],float(row['noise_level'])
        if key in seen:raise ValueError('Distinct people/image responses required; do not silently pool repeated subject trials')
        seen.add(key);i=lookup[row['source_id'],float(row['noise_level'])]
        if samples[i]['label']!=row['true_label_vision']:raise ValueError('Human class order changed')
        counts[i,row['choice_vision']]+=1
    return counts


def is_native_excluded(model):
    if model['status']!='ineligible_native_controls':return False
    # The independent adaptive review seals byte-exact common initial records,
    # which intentionally contain no owned-f1 view. Neither kind is scored.
    owned=model.get('owned_native_view')
    if owned is not None and owned['readout_eligible']:raise ValueError('Native exclusion provenance differs')
    return True


def register():
    if REG.exists():raise FileExistsError('Preserve the prospective diagnostic scope')
    adaptive=ROOT/'research/WANG_BO_ADAPTIVE_REVIEW_20261103_v29.json';seal=read(adaptive)
    step=ROOT/'research/NATIVE_STEP_RANK1_BEHAVIORAL_POLICY_20261103_v29.json';policy=read(step)
    sources=('tools/audit_ownTRAIN_native_variability.py','tools/native_step_behavior_inputs.py',
        'tools/review_native_residual_observers.py','tools/fit_pooled_observation.py','tools/fit_wang_bo_observers.py',
        'behavioral/research/pooled_protocol.py','behavioral/research/pooled_observation.py',
        'behavioral/research/wang_bo_observation.py','tools/review_native_residual_rank1.py')
    r=dict(schema='prospective_saved_ownTRAIN_native_variability_audit_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json'),adaptive_stage_seal=bind(adaptive),
        adaptive_TRAIN_review=seal['TRAIN_review'],CPU_target_review=policy['CPU_source_review'],
        reference_geometry=policy['original_observer_geometry'],
        reference_support_preflight=bind(BASE/'native_step_observer_reference_preflight_01.json'),
        source_sha256={n:sha(ROOT/n) for n in sources},
        scope='Only ten original source ownTRAIN contexts, fixed twelve-source/class pilot, original W0 reference/initial/f1 physical candidates. Exclude native-control-ineligible points. Raw human rows read locally and immediately restricted to the original ownTRAIN signatures; no new native-step outcomes, held scores, observers, GP or SNN fit. No human data upload.',
        question='Do any already measured physical Wang points restore within-image response diversity without merely creating unresolved decisions? Identify a justified sensitivity question, not a new fit winner.',
        estimator='Per image, probability that two distinct actual responses disagree: 1-sum n_k(n_k-1)/(N(N-1)); compare actual neural R3 and frozen human TRAIN counts. Equal class/noise weighting. All-choice and unique-only support distinguished; no fabricated choices.',
        interpretation='Between-person human differences are not repetitions of one biological brain. A mismatch does not identify sensory noise, intrinsic noise or heterogeneity uniquely. Overlapping contexts are descriptive, not independent replicates.',
        preserved_prior_failure=bind(BASE/'ownTRAIN_native_variability_failure_02/failure.json'),
        earlier_preserved_failure=bind(BASE/'ownTRAIN_native_variability_failure_01/failure.json'),
        repair='Recount actual integer observations from ownTRAIN local rows for pair statistics. Independently reconstruct balanced fractional masses and match saved targets exactly for the original choice objective. Never round normalized learning targets into fake counts.',
        model_selection_performed=False,new_fits=0,new_native_paths=0,held_outcomes_used=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,r);return r


def run(output):
    output=Path(output).resolve();cpu,tick=time.process_time(),time.monotonic();reg=read(REG)
    if output.exists():raise FileExistsError('Preserve each diagnostic attempt')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered diagnostic source changed')
    review=bound(reg['adaptive_TRAIN_review']);ledger=bound(review['observer_ledger'])
    if review['status'] not in ('verified','verified_available_invalid_preserved') or review['held_evaluation_performed']:
        raise ValueError('Original independently verified ownTRAIN measurements required')
    geometry=bound(reg['reference_geometry']);proof=bound(reg['reference_support_preflight'])
    CPU=bound(bound(reg['CPU_target_review'])['inputs'])
    if proof['status']!='verified_reference_support_native_bank_pending' or len(proof['checks'])!=10:
        raise ValueError('Actual human ownTRAIN target provenance not verified')
    @lru_cache(maxsize=None)
    def endpoints(path,digest):
        if bind(path)['sha256']!=digest:raise ValueError('Verified actual native endpoint changed')
        return read_native(path)
    records=[];excluded=[]
    for attempt in ledger['attempts']:
        task=attempt['task'];k=int(task[0]);saved=bound(attempt['result'])
        protocol,pilot,samples,_=reference_inputs(geometry,task);task_CPU=bound(CPU['tasks'][task])
        humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        for context in saved['contexts']:
            if context['grouping']!='source':continue
            name=context['name'];target=next(c for c in task_CPU['contexts'] if c['name']==name)
            if target['TRAIN_proof']!=context['TRAIN_proof']:raise ValueError('Cross-context human target leakage')
            if bind(target['targets']['path'])!=target['targets']:raise ValueError('Frozen ownTRAIN targets changed')
            with np.load(target['targets']['path'],allow_pickle=False) as a:owned_counts=a['full'].copy()
            if owned_counts.shape!=(len(pilot),k):raise ValueError('Original pilot count alignment changed')
            sources=set(target['TRAIN_proof']['source_ids']);ids=[i for i in pilot if samples[i]['source_id'] in sources]
            fold=next(f for f in protocol['tasks'][task]['folds']['source'] if 'source_'+str(f['fold'])==name)
            train,TRAIN_proof=own_pilot_rows(humans,fold,'source',{samples[i]['source_id'] for i in pilot})
            if TRAIN_proof!=context['TRAIN_proof']:raise ValueError('Raw human rows differ from original ownTRAIN signature')
            weighted=observed_counts(train,samples,k)
            np.testing.assert_array_equal(weighted[pilot],owned_counts,
                err_msg='Original weighted human-learning/choice targets must remain unchanged')
            counts=raw_counts(train,samples,k)
            if np.any(owned_counts[[j for j,i in enumerate(pilot) if i not in set(ids)]]):
                raise ValueError('Outer-held human target entered the diagnostic')
            human_pair=pair_disagreement(counts[ids]);human=balanced(human_pair,ids,samples,k)
            ref_lookup=None
            for arm,model in context['models'].items():
                owned=model.get('owned_native_view')
                if is_native_excluded(model):
                    excluded.append(dict(task=task,context=name,arm=arm,reason='independently_ineligible_native_controls',
                        provenance='owned_f1_record' if owned else 'byte_exact_common_initial_record',
                        independent_TRAIN_review=reg['adaptive_TRAIN_review']));continue
                if owned and (not owned['readout_eligible'] or owned['context']!=name or owned['pilot_TRAIN_signature']!=target['TRAIN_proof']['pilot_TRAIN_signature']):
                    raise ValueError('Owned physical point or ownTRAIN context changed')
                e=model['native_endpoint'];raw=endpoints(e['path'],e['sha256'])
                rows=[r for r in raw if r['index'] in set(ids) and r['repeat'] in (0,1,2)]
                p,lookup=direct_probabilities(rows,ids,samples,k)
                if arm=='reference':ref_lookup=lookup
                if ref_lookup is None:raise ValueError('Exact paired reference must precede candidates')
                if any(any(row[f]!=ref_lookup[key][f] for f in ('slot','index','repeat','source_id','label','noise_level','native_seed')) for key,row in lookup.items()):
                    raise ValueError('Actual neural stream pairing changed')
                actual=np.rint(3*p[ids]).astype(np.int64)
                if not np.all(actual.sum(axis=1)==3):raise ValueError('Actual three neural repetitions required')
                neural_pair=balanced(pair_disagreement(actual),ids,samples,k)
                score,guard=direct_scores(weighted,p,samples,ids)
                if model.get('v29_objective'):
                    for field in ('choice_jsd','accuracy_mae'):
                        np.testing.assert_allclose(score[field],model['v29_objective']['raw'][field],rtol=0,atol=1e-12)
                unique=actual[:,:k].sum(axis=1);support=unique>=2
                conditional=(balanced(np.asarray([pair_disagreement(actual[j:j+1,:k])[0] if support[j] else np.nan for j in range(len(ids))]),ids,samples,k)
                    if support.all() else None)
                records.append(dict(task=task,context=name,arm=arm,TRAIN_proof=context['TRAIN_proof'],
                    candidate=model['candidate'],native_endpoint=e,images=len(ids),native_paths=len(rows),
                    original_human_rows=len(train),observed_valid_integer_human_responses=int(counts.sum()),
                    excluded_invalid_choice_or_source_rows=len(train)-int(counts.sum()),
                    human_pair_disagreement=human,native_pair_disagreement=neural_pair,pair_difference=neural_pair-human,
                    all_three_same_fraction=balanced((actual.max(axis=1)==3).astype(float),ids,samples,k),
                    unique_pair_support_images=int(support.sum()),unique_only_pair_disagreement=conditional,
                    unique_only_aggregate_missing_support_not_imputed=not bool(support.all()),
                    choice_jsd=score['choice_jsd'],accuracy_mae=score['accuracy_mae'],
                    max_response_bias=guard['max_response_bias'],tie_fraction=guard['tie_fraction'],timeout_fraction=guard['timeout_fraction']))
    owners={(r['task'],r['context']) for r in records}
    if owners!={(t,'source_'+str(i)) for t in ('3class','4class') for i in range(5)} or len(records)+len(excluded)!=100:
        raise ValueError('Complete ten-context nine-common-plus-one-owned point scope required')
    summaries={}
    for task in ('3class','4class'):
        view=[r for r in records if r['task']==task];reference=[r for r in view if r['arm']=='reference']
        summaries[task]=dict(source_contexts=5,valid_context_point_views=len(view),excluded_native_views=sum(r['task']==task for r in excluded),
            all_valid_views_lower_pair_diversity_than_human=all(r['pair_difference']<0 for r in view),
            paired_reference_descriptive_overlapping_fold_means={n:float(np.mean([r[n] for r in reference])) for n in ('human_pair_disagreement','native_pair_disagreement','choice_jsd','accuracy_mae')},
            measured_diversity_range=[float(min(r['native_pair_disagreement'] for r in view)),float(max(r['native_pair_disagreement'] for r in view))])
    value=dict(schema='saved_ownTRAIN_native_choice_variability_audit_v29',status='audited_existing_actual_paths_not_new_fit',
        registration=bind(REG),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        records=records,excluded=excluded,tasks=summaries,prior_local_ledger=bind(BASE/'native_step_preparation_closure_01.json'),
        preserved_prior_failure=reg['preserved_prior_failure'],raw_human_rows_read_locally=True,raw_human_uploaded=False,
        all_prior_costs_retained=True,source=bind(__file__),model_selection_performed=False,new_fits=0,new_native_paths=0,
        held_outcomes_used=False,human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    write_json(output,value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.register:r=register()
    else:
        from tools.cpu_fit_slots import reserve
        with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=60):r=run(a.output)
    print(json.dumps({n:r[n] for n in ('schema','status','actual_process_seconds','tasks') if n in r}))
