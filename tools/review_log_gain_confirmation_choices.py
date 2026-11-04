"""Independent scalar ownTRAIN recount, actual-path draw and unchanged gates."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.log_gain_native_api import read,bind
from tools.log_gain_confirmation_choices import inputs,REG
from tools.review_population_gain import original_rows,matrix,loss,close,compare_matrix
from tools.review_native_aware_choices_repair01 import scalar_metrics
from behavioral.research.pooled_protocol import training_signature
from tools.kaggle_parallel_vision import write_json


def review(producer_path,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent choice review')
    cpu,tick=time.process_time(),time.monotonic();saved=read(producer_path)
    if saved['status']!='TRAIN_choice_screen_complete' or saved['policy']!=bind(REG):raise ValueError('Exact terminal registered comparison required')
    reg,design,protocol,fold,_,rows,comp=inputs(saved['native_union']['path'])
    if bind(saved['native_union']['path'])!=saved['native_union']:raise ValueError('Verified union changed')
    original=original_rows(protocol,'3class',set(fold['train_ids']),fold)
    if len(original)!=8400 or training_signature(original)!=saved['original_TRAIN_signature']:raise ValueError('Independent original8400TRAIN observations differ')
    low={(r['index'],r['repeat']):r for r in rows['low']};high={(r['index'],r['repeat']):r for r in rows['high']}
    actual=set()
    for selected in rows['variable_gain']:
        i,r=selected['index'],selected['repeat']
        u=int(hashlib.sha256(('seed0|log-gain-equal-path-control|'+str(i)+'|'+str(r)).encode()).hexdigest()[:16],16)/float(2**64)
        fraction=.5 if u<.5 else 2.;expected=(low if fraction==.5 else high)[i,r]
        copy=dict(selected)
        if copy.pop('selected_gain_fraction')!=fraction or copy.pop('locked_population_alpha')!=1. or copy.pop('actual_component_path_selected') is not True:
            raise ValueError('Frozen stochastic law or actual path flag differs')
        if copy!=expected:raise ValueError('A selected actual choice/latency/gap/metadata was fabricated or changed')
        p=selected['physical_native_path'];key=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
        if key in actual:raise ValueError('One physical path counted more than once')
        actual.add(key)
    if len(actual)!=1260:raise ValueError('All420images/actualR3 required')
    margins=fold['human_human_margins'];allhuman=matrix(original,True,3)
    noimage={g:[sum(allhuman[(g[0],label)][col] for label in range(3))/3 for col in range(5)] for g in allhuman}
    scopes={}
    for scope,sources in [('full_420',set(fold['train_ids'])),('complement_270',comp)]:
        target=[r for r in original if r['source_id'] in sources];human=matrix(target,True,3)
        record=saved['scopes'][scope];compare_matrix(record['human_response_matrix'],human);models={}
        if record['human_rows']!=len(target) or record['sources']!=len(sources):raise ValueError('Full/complement source coverage differs')
        for name in reg['models']:
            subset=[r for r in rows[name] if r['source_id'] in sources];pred=matrix(subset,False,3)
            candidate=scalar_metrics(human,pred,3);objective=loss(human,pred,3,margins)
            for n,x in candidate.items():close(x,record['models'][name]['metrics'][n],'Independently balanced metric differs')
            close(objective,record['models'][name]['choice_loss'],'Original normalized choice objective differs')
            compare_matrix(record['models'][name]['response_matrix'],pred)
            if record['models'][name]['actual_native_paths']!=len(subset):raise ValueError('Unequal or fabricated native sample count')
            models[name]=dict(metrics=candidate,choice_loss=objective)
        compare_matrix(record['noimage']['response_matrix'],noimage)
        close(loss(human,noimage,3,margins),record['noimage']['choice_loss'],'Matched no-image objective differs')
        for n,x in scalar_metrics(human,noimage,3).items():close(x,record['noimage']['metrics'][n],'No-image separate metric differs')
        a=matrix([r for r in rows['low'] if r['source_id'] in sources],False,3)
        b=matrix([r for r in rows['high'] if r['source_id'] in sources],False,3)
        marginal={g:[(x+y)/2 for x,y in zip(a[g],b[g])] for g in a}
        compare_matrix(record['secondary_analytic_marginal']['response_matrix'],marginal)
        close(loss(human,marginal,3,margins),record['secondary_analytic_marginal']['choice_loss'],'Secondary marginal differs')
        scopes[scope]=dict(models=models)
    def qualify(model,reference):
        checks={}
        for scope,data in scopes.items():
            a,b=data['models'][model],data['models'][reference]
            guards={g:a['metrics'][g]<=b['metrics'][g]+1e-12 for g in reg['choice_guards']}
            gain=1-a['choice_loss']/b['choice_loss'] if b['choice_loss']>0 else 0.
            checks[scope]=dict(choice_guards=guards,choice_loss_improvement=gain,eligible=bool(all(guards.values()) and gain>=.05))
        return dict(scopes=checks,eligible=all(v['eligible'] for v in checks.values()))
    eligibility={n:qualify(n,'reference') for n in ('constant_mean','variable_gain')}
    variance=qualify('variable_gain','constant_mean')
    for name,reviewed in [('qualification',eligibility),('variance_added_value',variance)]:
        entries=reviewed.items() if name=='qualification' else [('variance',reviewed)]
        for model,entry in entries:
            producer=saved[name][model] if name=='qualification' else saved[name]
            if entry['eligible']!=producer['eligible']:raise ValueError('Original readiness or variance criterion differs')
            for scope,v in entry['scopes'].items():
                close(v['choice_loss_improvement'],producer['scopes'][scope]['choice_loss_improvement'],'Improvement differs')
                if v['choice_guards']!=producer['scopes'][scope]['choice_guards'] or v['eligible']!=producer['scopes'][scope]['eligible']:
                    raise ValueError('Five separate guards were relaxed')
    eligible=[n for n,v in eligibility.items() if v['eligible']]
    selected=min(eligible,key=lambda n:(scopes['full_420']['models'][n]['choice_loss'],('constant_mean','variable_gain').index(n))) if eligible else 'reference'
    if selected!=saved['selected_by_ownTRAIN'] or (selected!='reference')!=saved['eligible_for_matched_observers']:raise ValueError('Input selection/report gate changed')
    result=dict(schema='independent_locked_log_gain_fullTRAIN_choice_review_v30',status='verified',recorded_at=datetime.now(timezone.utc).isoformat(),
        producer=bind(producer_path),policy=saved['policy'],native_union=saved['native_union'],scopes=scopes,qualification=eligibility,
        selected_by_ownTRAIN=selected,variance_added_value=variance,eligible_for_matched_observers=selected!='reference',
        original_TRAIN_rows_recounted=8400,actual_selected_physical_paths_verified=1260,new_human_fits=0,new_native_paths=0,
        held_human_outcomes_read=False,independent_new_head_or_population_validation=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--producer',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.producer,a.output);print(json.dumps(dict(status=r['status'],selected=r['selected_by_ownTRAIN'])))
