"""Independent scalar/count replay of the finite ownTRAIN envelope diagnostic."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse,json,math,sys,time
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.goal32_native_objective import bound,bind,own_rows
from tools.kaggle_parallel_vision import write_json


def jsd(a,b):
    total=0.
    for x,y in zip(a,b):
        mid=(x+y)/2
        if x:total+=.5*x*math.log2(x/mid)
        if y:total+=.5*y*math.log2(y/mid)
    return total


def pooled(rows,k,human):
    cells=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for r in rows:
        if human:
            if r.get('source_context_valid','True') not in (True,'True','true','1'):continue
            if not r['valid_choice']:continue
        label=int(r['true_label_vision'] if human else r['label'])
        response=int(r['choice_vision'] if human else r['choice'])
        if response<0:response=k if r['tie'] else k+1
        if not 0<=response<k+2:raise ValueError('Unexpected response')
        cells[(float(r['noise_level']),label)][r['subject_id'] if human else 'native'][r['source_id']][response]+=1
    result={}
    for group,people in cells.items():
        out=[0.]*(k+2)
        for sources in people.values():
            for counts in sources.values():
                for response,count in counts.items():out[response]+=count/(sum(counts.values())*len(sources)*len(people))
        result[group]=out
    return result


def review(path,output):
    if Path(output).exists():raise FileExistsError('Preserve reviews')
    cpu,tick=time.process_time(),time.monotonic();value=bound(bind(path));reg=bound(value['registration'])
    contract=bound(reg['objective']);protocol=bound(contract['protocol']);dataset=protocol['dataset']
    if bind(dataset['trials_path'])['sha256']!=dataset['trials_sha256']:raise ValueError('Original human bytes changed')
    tasks=[]
    for item in value['rows']:
        task=item['task'];k=int(task[0]);fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        train=own_rows(dataset['trials_path'],task,fold);human=pooled(train,k,True)
        groups=[tuple(g) for g in item['groups']]
        if set(human)!=set(groups):raise ValueError('Incomplete human conditions')
        maximum_error=0.;sampled=[];jsds=[];accs=[]
        for point in item['points']:
            score=bound(point['measurement']);endpoint=score['candidate_endpoint']
            if bind(endpoint['path'])!=endpoint or not score['native_controls_eligible']:raise ValueError('Invalid preserved physical path')
            # Identity is filtered before native outcomes enter a TRAIN cell.
            sources=set(fold['train_ids']);rows=[];seen=set()
            for line in Path(endpoint['path']).read_text().splitlines():
                row=json.loads(line)
                if row['source_id'] not in sources:continue
                if row['index'] in seen or row['repeat']!=0:raise ValueError('Exact R1 required')
                seen.add(row['index']);rows.append(row)
            native=pooled(rows,k,False)
            if set(native)!=set(human) or len(rows)*20!=len(train):raise ValueError('Missing original support')
            sampled.append([native[g] for g in groups])
            jsds.append([jsd(human[g],native[g]) for g in groups])
            accs.append([abs(human[g][g[1]]-native[g][g[1]]) for g in groups])
        e=item['envelope']
        checks={'sampled_point_choice_JSD':[sum(x)/len(x) for x in jsds],
            'sampled_point_accuracy_MAE':[sum(x)/len(x) for x in accs],
            'cell_human_accuracy':[human[g][g[1]] for g in groups],
            'cell_accuracy_min':[min(x[i][g[1]] for x in sampled) for i,g in enumerate(groups)],
            'cell_accuracy_max':[max(x[i][g[1]] for x in sampled) for i,g in enumerate(groups)],
            'separate_cell_oracle_choice_JSD':[sum(map(min,zip(*jsds)))/len(groups)],
            'separate_cell_oracle_accuracy_MAE':[sum(map(min,zip(*accs)))/len(groups)]}
        for name,actual in checks.items():
            expected=e[name] if isinstance(e[name],list) else [e[name]]
            if len(expected)!=len(actual):raise ValueError('Envelope shape changed')
            for a,b in zip(expected,actual):maximum_error=max(maximum_error,abs(a-b))
        if maximum_error>1e-12:raise ValueError('Scalar independent replay mismatch')
        tasks.append(dict(task=task,actual_points=len(sampled),human_rows=len(train),maximum_scalar_replay_error=maximum_error))
    result=dict(schema='independent_scalar_choice_envelope_review_v1',status='verified',producer=bind(path),source=bind(__file__),tasks=tasks,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,held_human_outcomes_read=False,new_fits=0,new_native_paths=0,
        no_global_model_impossibility_claim=True,human_fit_accepted=False,goal_complete=False)
    write_json(Path(output),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();v=review(a.input,a.output);print(json.dumps(dict(status=v['status'],tasks=v['tasks'])))
