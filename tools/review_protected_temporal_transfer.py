"""Scalar recount of temporal integrals, original TRAIN targets and native clocks."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.protected_kinetic_api import read,bind
from tools.screen_protected_kinetic_choices import inputs,bound
from tools.review_population_gain import original_rows,matrix,compare_matrix,close,loss
from tools.review_native_aware_choices_repair01 import scalar_metrics
from tools.kaggle_parallel_vision import write_json


def review(producer,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve independent audit')
    cpu,tick=time.process_time(),time.monotonic();saved=read(producer);reg=bound(saved['registration'])
    _,scope,protocol,fold,_,_,native,_=inputs(saved['native_bank']['path'])
    original=bound(reg['choice_screen'])
    human_rows=original_rows(protocol,'3class',set(original['pilot_source_ids']),fold)
    human=matrix(human_rows,True,3);compare_matrix(saved['human_response_matrix'],human)
    spec=scope['original_capsule'];manifest=bound(spec);head=manifest['contexts']['source_0']
    path=Path(spec['path']).parent/head['evidence_path']
    if bind(path)['sha256']!=head['evidence_sha256']:raise ValueError('Actual raw evidence changed')
    with np.load(path,allow_pickle=False) as z:
        raw=z['evidence'][scope['image_indices']].copy();labels=z['labels'][scope['image_indices']];noise=z['noise'][scope['image_indices']]
    if bind(saved['arrays']['path'])!=saved['arrays']:raise ValueError('Diagnostic arrays changed')
    with np.load(saved['arrays']['path'],allow_pickle=False) as z:
        np.testing.assert_array_equal(raw,z['raw'])
        actual=raw*.25+raw.mean(2,keepdims=True)*.75
        np.testing.assert_array_equal(actual,z['actual'])
        np.testing.assert_array_equal(z['image_indices'],scope['image_indices'])
    # Rebuild rounded edges with integer ticks; no producer integration helper.
    edges=[round(500+10000*j/30) for j in range(31)]
    for row in saved['prefixes']:
        e=raw if row['evidence']=='uncompressed_c1' else actual
        end=edges[row['prefix']];pooled={g:[0.]*5 for g in human};counts={g:0 for g in human}
        for i,x in enumerate(e):
            values=[sum(float(x[j,k])*max(0,min(end,edges[j+1])-edges[j]) for j in range(30)) for k in range(3)]
            top=max(values);total=sum(values);q=[0.]*5
            if total==0:q[4]=1.
            elif row['diagnostic']=='normalized_evidence_expected_mass':q[:3]=[v/total for v in values]
            elif values.count(top)>1:q[3]=1.
            else:q[values.index(top)]=1.
            g=float(noise[i]),int(labels[i]);counts[g]+=1
            for k in range(5):pooled[g][k]+=q[k]
        pooled={g:[v/counts[g] for v in q] for g,q in pooled.items()}
        compare_matrix(row['response_matrix'],pooled)
        for k,v in scalar_metrics(human,pooled,3).items():close(v,row['metrics'][k],'Independent prefix metric differs')
        close(loss(human,pooled,3,fold['human_human_margins']),row['choice_loss'],'Prefix objective differs')
    paths=bound(saved['path_diagnostics']);summaries={};lookup={i:j for j,i in enumerate(scope['image_indices'])}
    for name,rows in native.items():
        floor=0;changed=0;both=0;disagree=0;final_valid=0;latencies=[]
        for r,p in zip(rows,paths[name]):
            if any(r[k]!=p[k] for k in ('index','repeat','slot','source_id','label','noise_level','choice','L_s','gap_hz')):raise ValueError('Native diagnostic identity changed')
            x=actual[lookup[r['index']]];l=r['L_s']
            def arg_at(elapsed):
                stop=500+elapsed*10
                values=[sum(float(x[j,k])*max(0,min(stop,edges[j+1])-edges[j]) for j in range(30)) for k in range(3)]
                return values.index(max(values)) if max(values)>0 and values.count(max(values))==1 else -1
            final=arg_at(1000.);early=arg_at(l*1000) if l is not None else None
            atfloor=l is not None and abs(l-.3)<=.00005
            if p['at_availability_floor']!=atfloor or p['input_winner_full']!=final or p['input_winner_at_decision']!=early:raise ValueError('Independent actual clock/input winner differs')
            floor+=atfloor
            if l is not None:
                latencies.append(l*1000)
                if final>=0:final_valid+=1;disagree+=r['choice']!=final
                if early>=0 and final>=0:both+=1;changed+=early!=final
        reported=saved['native_transfer'][name]
        close(floor/len(rows),reported['floor_fraction'],'Floor fraction differs')
        close(changed/both,reported['cumulative_input_winner_change_fraction'],'Winner change differs')
        close(disagree/final_valid,reported['native_disagrees_with_full_input_fraction'],'Native/input difference differs')
        np.testing.assert_allclose(np.quantile(latencies,[0,.1,.25,.5,.75,.9,1]),reported['L_ms_quantiles'],rtol=0,atol=1e-9)
        summaries[name]=dict(paths=len(rows),floor_paths=floor,input_winner_change_paths=changed,disagrees_with_full_input=disagree)
    result=dict(schema='independent_scalar_protected_temporal_transfer_review_v30',status='verified_diagnostic_not_fit',producer=bind(producer),
        raw_evidence_bound_to_capsule=True,original_TRAIN_human_rows_recounted=len(human_rows),prefix_controls_recounted=len(saved['prefixes']),
        actual_native_diagnostic_counts=summaries,new_fits=0,new_neural_paths=0,held_outcomes_read=False,
        new_readout_selected=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--producer',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=review(a.producer,a.output);print(json.dumps(r['actual_native_diagnostic_counts']))
