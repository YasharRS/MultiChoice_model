"""Independent scalar pair enumeration for the saved ownTRAIN variability audit."""
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import argparse,json,math,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.pooled_observation import normalized_rows,endpoint_valid
from behavioral.research.wang_bo_observation import own_pilot_rows
from tools.native_step_behavior_inputs import bind,bound,reference_inputs
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def review(audit_path,output):
    cpu,tick=time.process_time(),time.monotonic();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every scalar review')
    audit=read(audit_path);reg=bound(audit['registration']);geometry=bound(reg['reference_geometry'])
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered diagnostic source changed')
    previous=bound(reg['adaptive_TRAIN_review']);ledger=bound(previous['observer_ledger']);checked=[];max_error=0.
    if audit['held_outcomes_used'] or audit['new_fits'] or audit['new_native_paths']:raise ValueError('TRAIN diagnostic only')
    for attempt in ledger['attempts']:
        task=attempt['task'];k=int(task[0]);saved=bound(attempt['result'])
        protocol,pilot,samples,_=reference_inputs(geometry,task)
        humans=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
        for context in saved['contexts']:
            if context['grouping']!='source':continue
            name=context['name'];fold=next(f for f in protocol['tasks'][task]['folds']['source'] if 'source_'+str(f['fold'])==name)
            train,proof=own_pilot_rows(humans,fold,'source',{samples[i]['source_id'] for i in pilot})
            if proof!=context['TRAIN_proof']:raise ValueError('OwnTRAIN scope changed')
            ids=[i for i in pilot if samples[i]['source_id'] in set(proof['source_ids'])]
            by_image=defaultdict(list);index={(s['source_id'],float(s['noise_level'])):i for i,s in enumerate(samples)}
            for row in normalized_rows(train,k):
                if endpoint_valid(row,'choice'):by_image[index[row['source_id'],float(row['noise_level'])]].append(int(row['choice_vision']))
            def pair(values):
                if len(values)<2:raise ValueError('Missing pair support cannot be imputed')
                return sum(a!=b for a,b in combinations(values,2))/math.comb(len(values),2)
            def balanced(values):
                groups=defaultdict(list)
                for i,value in zip(ids,values):groups[float(samples[i]['noise_level']),int(samples[i]['label'])].append(value)
                if len(groups)!=5*k:raise ValueError('Missing original class/noise group')
                return sum(sum(v)/len(v) for v in groups.values())/len(groups)
            human=balanced([pair(by_image[i]) for i in ids])
            for arm,model in context['models'].items():
                listed=[r for r in audit['records'] if (r['task'],r['context'],r['arm'])==(task,name,arm)]
                excluded=[r for r in audit['excluded'] if (r['task'],r['context'],r['arm'])==(task,name,arm)]
                if model['status']=='ineligible_native_controls':
                    if listed or len(excluded)!=1:raise ValueError('Ineligible native result scored')
                    continue
                if len(listed)!=1 or excluded:raise ValueError('Actual owned point missing/duplicated')
                record=listed[0];endpoint=model['native_endpoint']
                if record['TRAIN_proof']!=proof or record['candidate']!=model['candidate'] or record['native_endpoint']!=endpoint or bind(endpoint['path'])!=endpoint:
                    raise ValueError('Wrong physical model, source proof or raw endpoint')
                neural=defaultdict(list);seen=set()
                for row in read_native(endpoint['path']):
                    i,r=row['index'],row['repeat']
                    if i not in set(ids) or r not in (0,1,2):continue
                    if (i,r) in seen:raise ValueError('Neural repetition duplicated')
                    seen.add((i,r))
                    if row['source_id']!=samples[i]['source_id'] or row['label']!=samples[i]['label'] or row['noise_level']!=samples[i]['noise_level']:
                        raise ValueError('Stimulus identity changed')
                    if int(row['choice']>=0)+int(row['tie'])+int(row['timeout'])!=1:raise ValueError('Choice states not disjoint')
                    neural[i].append(row['choice'] if row['choice']>=0 else k if row['tie'] else k+1)
                if seen!={(i,r) for i in ids for r in (0,1,2)}:raise ValueError('Actual R3 coverage missing')
                expected=dict(human_pair_disagreement=human,native_pair_disagreement=balanced([pair(neural[i]) for i in ids]),
                    all_three_same_fraction=balanced([float(len(set(neural[i]))==1) for i in ids]))
                expected['pair_difference']=expected['native_pair_disagreement']-human
                for field,value in expected.items():
                    error=abs(value-record[field]);max_error=max(max_error,error)
                    if not math.isfinite(value) or error>1e-12:raise ValueError('Independent actual pair enumeration differs')
                if record['observed_valid_integer_human_responses']!=sum(len(v) for v in by_image.values()):raise ValueError('Raw human counts changed')
                checked.append(dict(task=task,context=name,arm=arm,images=len(ids),neural_pairs=3*len(ids),
                    human_pairs=sum(math.comb(len(by_image[i]),2) for i in ids),replayed=expected))
    if len(checked)!=57 or len(audit['records'])!=57 or len(audit['excluded'])!=43:raise ValueError('Exact independently eligible original source-point scope required')
    value=dict(schema='independent_scalar_ownTRAIN_variability_review_v29',status='verified',audit=bind(audit_path),
        checked=checked,maximum_arithmetic_error=max_error,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        source=bind(__file__),new_fits=0,new_native_paths=0,held_outcomes_used=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=review(a.audit,a.output)
    print(json.dumps(dict(status=r['status'],checked=len(r['checked']),maximum_arithmetic_error=r['maximum_arithmetic_error'],actual_process_seconds=r['actual_process_seconds'])))
