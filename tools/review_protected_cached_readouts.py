"""Independent integer-count contiguous-run replay for protected readout probes."""
from pathlib import Path
from collections import defaultdict
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.probe_protected_cached_readouts import load_inputs,REG,bound,bind,read
from tools.review_population_gain import original_rows,matrix,compare_matrix,close,loss
from tools.review_native_aware_choices_repair01 import scalar_metrics
from tools.kaggle_parallel_vision import write_json


def decode(counts,clock,policy):
    """Use integer spike sums, no producer rate/order or policy functions."""
    cumulative=np.cumsum(counts,axis=1,dtype=np.int64)
    sums=cumulative.copy();sums[:,500:]-=cumulative[:,:-500]
    top=sums.max(0);runner=np.sort(sums,axis=0)[-2];winner=sums.argmax(0)
    ok=(top>policy['threshold_hz']*12)&((top-runner)>policy['margin_hz']*12)&(clock>=50+1000*policy['gate_fraction'])
    labels=np.where(ok,winner,-1);edges=np.flatnonzero(np.r_[True,labels[1:]!=labels[:-1],True])
    for start,end in zip(edges[:-1],edges[1:]):
        if labels[start]<0 or clock[end-1]-clock[start]+1e-9<policy['dwell_ms']:continue
        at=start+int(np.flatnonzero(clock[start:end]-clock[start]+1e-9>=policy['dwell_ms'])[0])
        return dict(choice=int(labels[start]),tie=False,timeout=False,L_s=float((clock[at]-50)/1000),gap_hz=float((top[at]-runner[at])/12))
    return dict(choice=-1,tie=False,timeout=True,L_s=None,gap_hz=None)


def review(producer,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every raw-readout review')
    cpu,tick=time.process_time(),time.monotonic();saved=read(producer)
    reg,inv,job,scope,protocol,fold,pilot,old=load_inputs()
    if saved['registration']!=bind(REG) or set(saved['views'])!=set(reg['policies']):raise ValueError('All prospective readout probes required')
    source_ids={r['source_id'] for r in old};human=matrix(original_rows(protocol,'3class',source_ids,fold),True,3)
    views={};grouped=defaultdict(dict)
    for name,entry in saved['views'].items():
        if entry['policy']!=reg['policies'][name] or bind(entry['endpoint']['path'])!=entry['endpoint']:raise ValueError('Prospective policy/endpoint changed')
        rows=[json.loads(line) for line in Path(entry['endpoint']['path']).read_text().splitlines()]
        if {(r['index'],r['repeat']) for r in rows}!={(r['index'],r['repeat']) for r in old} or len(rows)!=405:raise ValueError('Actual path coverage differs')
        bykey={(r['index'],r['repeat']):r for r in old}
        for row in rows:
            original=bykey[row['index'],row['repeat']]
            if any(row[k]!=original[k] for k in ('task','index','repeat','slot','source_id','label','noise_level','native_seed','physical_native_path','setting')):raise ValueError('Original path identity changed')
            grouped[row['batch']].setdefault(name,[]).append(row)
        views[name]=dict(rows=rows,background=[],preferred=[])
    control_batches={b['index']:b for b in job['native_plan']['batches'] if b['setting']['id']=='incumbent-K3-source0-baseline' and b['phase'] in ('background_control','rotating_control')}
    for batch in sorted(set(grouped)|set(control_batches)):
        prefix=f'human_outputs/batches/batch_{batch:04d}/';meta=inv.json(prefix+'batch.json');inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as z:counts=z['pool_counts'];clock=z['time_ms']
        for name,entry in saved['views'].items():
            if batch in control_batches:
                for slot,item in enumerate(meta['items']):
                    if item is None:continue
                    r=decode(counts[slot],clock,entry['policy'])
                    if meta['phase']=='background_control':views[name]['background'].append(r)
                    elif item['control']=='preferred':views[name]['preferred'].append(dict(r,preferred=item['preferred']))
            else:
                for row in grouped[batch][name]:
                    result=decode(counts[row['slot']],clock,entry['policy'])
                    for k,v in result.items():
                        if isinstance(v,float):
                            if row[k] is None or abs(v-row[k])>1e-10:raise ValueError('Independent causal readout differs')
                        elif v!=row[k]:raise ValueError('Independent causal choice/status differs')
    checked={}
    for name,data in views.items():
        entry=saved['views'][name];bg=sum(r['choice']>=0 or r['tie'] for r in data['background']);preferred=data['preferred']
        correct=[r['choice']==r['preferred'] for r in preferred]
        recall=[sum(r['choice']==c for r in preferred if r['preferred']==c)/sum(r['preferred']==c for r in preferred) for c in range(3)]
        unique=sum(r['choice']>=0 for r in preferred)/len(preferred);accuracy=sum(correct)/len(correct)
        eligible=bg<=1 and len(data['background'])==20 and unique>=.5 and accuracy>1/3 and all(r>0 for r in recall)
        if bg!=entry['background_crossings'] or eligible!=entry['nominal_eligible']:raise ValueError('Nominal acceptance differs')
        for key,value in dict(unique_fraction=unique,preferred_accuracy=accuracy).items():close(value,entry['preferred_control'][key],'Nominal response differs')
        if eligible:
            m=matrix(data['rows'],False,3);measured=scalar_metrics(human,m,3)
            for k,v in measured.items():close(v,entry['metrics'][k],'Original TRAIN choice metric differs')
            close(loss(human,m,3,fold['human_human_margins']),entry['choice_loss'],'Original normalized choice loss differs')
            guards={k:measured[k]<=saved['views']['reference']['metrics'][k]+1e-12 for k in measured}
            if guards!=entry['choice_readiness']['guards']:raise ValueError('Every original choice guard required')
        elif entry['metrics'] is not None or entry['choice_loss'] is not None:raise ValueError('Invalid nominal view has a human-fit score')
        checked[name]=dict(nominal_eligible=eligible,actual_paths_replayed=405,
            choice_guards=entry['choice_readiness'],choice_loss=entry['choice_loss'])
    result=dict(schema='independent_protected_cached_causal_readout_review_v30',status='verified_TRAIN_sensitivity_not_model_selection',producer=bind(producer),
        views=checked,original_pilot_human_rows_recounted=2700,new_neural_paths=0,new_fits=0,new_observer_fits=0,
        held_outcomes_read=False,model_selected=False,best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--producer',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=review(a.producer,a.output);print(json.dumps(dict(status=r['status'],views=r['views'])))
