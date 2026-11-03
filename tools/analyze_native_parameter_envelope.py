"""OwnTRAIN reachability bounds for common native probes plus each own GP point.

No new fitting, simulation, reporter calibration, GP scalar, or held scoring.
This optimistic empirical relaxation cannot prove unmeasured settings fail.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.wang_bo_observation import own_pilot_rows
from behavioral.research.human_spike_bridge import human_counts
from behavioral.research.native_parameter_envelope import bounds
from tools.wang_bo_adaptive_observer_inputs import checked_inputs,context_arms
from tools.check_native_precision_metrics import frequencies
from tools.native_step_behavior_inputs import choice_scores


def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Registered empirical-bank input changed')
    return read(spec['path'])


def run(registration,output):
    cpu,tick=time.process_time(),time.monotonic();reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered envelope source changed')
    adaptive_reg=bound(reg['adaptive_registration']);reference_ledger=bound(reg['reference_ledger'])
    seal=bound(reg['reference_TRAIN_review'])
    if seal['status']!='verified' or seal['observer_ledger']!=reg['reference_ledger'] or seal['held_evaluation_performed']:
        raise ValueError('Original independently sealed reference required')
    bound(reg['adaptive_bank']);goal=bound(reg['goal'])
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Retain every envelope diagnostic')
    output.mkdir();records=[]
    for task in ('3class','4class'):
        protocol,pilot,samples,initial,adaptive,bank=checked_inputs(adaptive_reg,task,reg['adaptive_bank']['path'])
        all_human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        if len(all_human)!={'3class':10800,'4class':14400}[task] or len({r['subject_id'] for r in all_human})!=20:
            raise ValueError('Original complete cohort required')
        old=bound(next(a['result'] for a in reference_ledger['attempts'] if a['task']==task))
        capsule=bound(goal['tasks'][task]['capsule_manifest']);classes=capsule['classes'];k=len(classes)
        sources={samples[i]['source_id'] for i in pilot}
        cache={};reference_lookup=None
        for grouping in ('source','subject'):
            for fold in protocol['tasks'][task]['folds'][grouping]:
                name=grouping+'_'+str(fold['fold']);train,proof=own_pilot_rows(all_human,fold,grouping,sources)
                prior=next(c for c in old['contexts'] if c['name']==name)
                if proof!=prior['TRAIN_proof']:raise ValueError('OwnTRAIN support differs from original reference')
                arms,owned,view=context_arms(bank,adaptive,task,name,proof,initial)
                use=[i for i in pilot if samples[i]['source_id'] in set(proof['source_ids'])]
                counts=human_counts(train,samples,k);matrices=[];eligible=[];rejected=[];common=None
                for arm,info in arms.items():
                    if not info['eligible']:
                        rejected.append(arm);continue
                    key=info['endpoint']['sha256']
                    if key not in cache:
                        probability,lookup,_=frequencies(info['rows'],pilot,samples,k,goal['tasks'][task]['readout'])
                        cache[key]=(probability,lookup)
                    probability,lookup=cache[key]
                    if arm=='reference':reference_lookup=lookup
                    if reference_lookup is None:raise ValueError('Reference must precede candidate comparisons')
                    for cell,row in lookup.items():
                        if any(row[n]!=reference_lookup[cell][n] for n in ('index','repeat','source_id','label','noise_level','slot','native_seed')):
                            raise ValueError('Native point/reference streams or stimuli changed')
                    value=choice_scores(counts,probability,samples,use)
                    h=np.asarray(value['human_matrix']);m=np.asarray(value['model_matrix'])
                    if common is None:common=value
                    np.testing.assert_array_equal(h,np.asarray(common['human_matrix']))
                    if value['groups']!=common['groups']:raise ValueError('Point class/noise groups differ')
                    eligible.append(arm);matrices.append(m)
                if 'reference' not in eligible or any(n not in initial and n!=owned for n in eligible+rejected):
                    raise ValueError('Foreign adaptive ownership or missing reference')
                model=bound(prior['models']['reference']['TRAIN_result'])
                before=model['calibrations']['parametric']['training']
                for field,new in (('human_response_matrix',common['human_matrix']),('native_response_matrix',matrices[eligible.index('reference')])):
                    np.testing.assert_allclose(before[field],new,rtol=0,atol=1e-12)
                labels=[g[1] for g in common['groups']];value=bounds(common['human_matrix'],np.asarray(matrices),labels)
                margins=fold['human_human_margins']
                record=dict(task=task,context=name,grouping=grouping,fold=fold['fold'],classes=classes,
                    TRAIN_proof=proof,eligible_arms=eligible,excluded_native_ineligible=rejected,
                    own_logical_adaptive_candidate=owned,owned_view=view,
                    groups=common['groups'],human_matrix=common['human_matrix'],model_matrices=[x.tolist() for x in matrices],
                    native_endpoints={a:arms[a]['endpoint'] for a in eligible},
                    bounds=value,original_TRAIN_margins=margins,
                    empirical_box_excludes_JSD_margin=value['choice_JSD_lower_bound']>margins['choice_jsd'],
                    empirical_box_excludes_accuracy_margin=value['accuracy_MAE_lower_bound']>margins['accuracy'],
                    no_physical_parameter_or_global_mixture_selected=True,
                    held_evaluation_performed=False,new_fits=0,human_fit_accepted=False)
                records.append(record)
                (output/'progress.json').write_text(json.dumps(dict(task=task,context=name,contexts_complete=len(records)))+'\n')
        print('NATIVE_ENVELOPE '+json.dumps(dict(task=task,contexts=10)),flush=True)
    if len(records)!=20:raise ValueError('All original five source plus five subject contexts required')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12.6,7.3),sharex=True,sharey='col')
    for ti,task in enumerate(('3class','4class')):
        rows=[r for r in records if r['task']==task and r['grouping']=='source'];x=np.arange(5)
        for col,(metric,margin,point_metric,title) in enumerate((
            ('choice_JSD_lower_bound','choice_jsd','point_choice_JSD','Response-distribution error / margin'),
            ('accuracy_MAE_lower_bound','accuracy','point_accuracy_MAE','Accuracy error / margin'))):
            lower=[r['bounds'][metric]/r['original_TRAIN_margins'][margin] for r in rows]
            actual=[r['bounds'][point_metric][r['eligible_arms'].index('reference')]/r['original_TRAIN_margins'][margin] for r in rows]
            axes[ti,col].plot(x,actual,'o-',label='Measured reference')
            axes[ti,col].plot(x,lower,'s-',label='Optimistic box lower bound')
            axes[ti,col].axhline(1,color='#555555',ls='--',lw=1)
            axes[ti,col].set_ylim(bottom=0);axes[ti,col].set_title(title);axes[ti,col].set_ylabel(task[0]+' choices\nRatio to original TRAIN human margin')
        axes[ti,2].bar(x,[len(r['eligible_arms']) for r in rows],color='#6a7893')
        axes[ti,2].set_title('Eligible measured parameter settings');axes[ti,2].set_ylabel('Number, including reference');axes[ti,2].set_ylim(bottom=0)
        for ax in axes[ti]:ax.set_xticks(x);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    for ax in axes[1]:ax.set_xlabel('OwnTRAIN source context (overlapping)')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Empirical Wang parameter-bank reachability: ownTRAIN diagnostic',fontsize=13)
    fig.text(.5,.012,'R3 measured frequencies only; each context sees common probes + its own GP point. Independent coordinate freedom is optimistic.\nA low bound is not an achievable fit; a high bound is not proof that unmeasured settings or true neural probabilities fail.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.95));fig.savefig(output/'source_envelope.png',dpi=160);fig.savefig(output/'source_envelope.pdf');plt.close(fig)
    result=dict(schema='empirical_native_parameter_envelope_TRAIN_v29',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='producer_diagnostic_independent_review_pending',registration=bind(registration),records=records,
        scope='Common8Sobol+reference+matchingownGPf1 only; invalid native controls excluded. Human-trained heads, legacyR1 and partial variance canaries are different scopes, not pooled.',
        finite_R3_noise_caveat='Exact bound on recorded empirical response matrices, not a confidence bound on true neural probabilities.',
        no_new_models_selected=True,feeds_GP_history=False,held_evaluation_performed=False,new_fits=0,new_native_paths=0,
        process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,Wang_added_value_established=False,goal_complete=False)
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=run(a.registration,a.output);print(json.dumps(dict(status=r['status'],contexts=len(r['records']),process_seconds=r['process_seconds'])))
