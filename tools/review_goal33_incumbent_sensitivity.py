"""Independent scalar/count influence and metadata-derived latency-floor audit."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.research.goal32_native_objective import bound,bind,own_rows
from tools.review_goal33_choice_envelope import pooled
from tools.review_native_aware_choices_repair01 import scalar_metrics
from tools.kaggle_parallel_vision import write_json


def review(producer,floor_report,output):
    if Path(output).exists():raise FileExistsError('Preserve independent reviews')
    cpu,tick=time.process_time(),time.monotonic();saved=bound(bind(producer));floor=bound(bind(floor_report));reg=bound(saved['registration'])
    score=bound(reg['measurement']);obj=bound(reg['objective']);protocol=bound(obj['protocol'])
    fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0);dataset=protocol['dataset']
    if bind(dataset['trials_path'])['sha256']!=dataset['trials_sha256']:raise ValueError('Original human bytes changed')
    train=own_rows(dataset['trials_path'],'3class',fold);sources=set(fold['train_ids']);arms={}
    for arm,spec in (('candidate',score['candidate_endpoint']),('reference',score['reference_endpoint'])):
        if bind(spec['path'])!=spec:raise ValueError('Original native paths changed')
        arms[arm]={r['index']:r for r in map(json.loads,Path(spec['path']).read_text().splitlines()) if r['source_id'] in sources}
    if set(arms['candidate'])!=set(arms['reference']) or len(arms['candidate'])!=420 or len(train)!=8400:
        raise ValueError('Original complete paired source0 TRAIN support required')
    first=next(iter(arms['candidate'].values()));earliest=(first['readout_gate_fraction']*first['setting']['window_ms']+first['readout_dwell_ms'])/1000
    if earliest!=floor['neural_readout_floor_s']:raise ValueError('Metadata-derived floor disagrees')
    changed=0;floor_counts={};per_arm={}
    for arm,rows in arms.items():
        floor_counts[arm]=sum(r['choice']>=0 and abs(r['L_s']-earliest)<=1e-12 for r in rows.values())
        if floor_counts[arm]!=floor['arms'][arm]['at_floor']:raise ValueError('Clock-floor recount differs')
        per_arm[arm]=scalar_metrics(pooled(train,3,True),pooled(list(rows.values()),3,False),3)
    for index,row in arms['candidate'].items():
        other=arms['reference'][index]
        if any(row[k]!=other[k] for k in ('source_id','label','noise_level','slot','native_seed','repeat','input_mean_hz')):
            raise ValueError('Paired physical input ownership changed')
        changed+=any(row[k]!=other[k] for k in ('choice','tie','timeout'))
    if changed!=saved['changed_outcomes'] or 420-changed!=saved['unchanged_outcomes']:raise ValueError('Changed-decision recount differs')
    expected={r['temporarily_omitted_source']:r['candidate_minus_reference'] for r in saved['influence_records']}
    if set(expected)!=sources:raise ValueError('Influence diagnostic dropped a source')
    maximum_error=0.
    for source in sorted(sources):
        h=pooled([r for r in train if r['source_id']!=source],3,True);values={}
        for arm,rows in arms.items():
            values[arm]=scalar_metrics(h,pooled([r for r in rows.values() if r['source_id']!=source],3,False),3)
        for n in values['candidate']:
            maximum_error=max(maximum_error,abs(expected[source][n]-(values['candidate'][n]-values['reference'][n])))
    if maximum_error>1e-12:raise ValueError('Independent scalar source-influence replay differs')
    result=dict(schema='independent_fixed_K3_paired_influence_and_floor_v1',status='verified',producer=bind(producer),floor_report=bind(floor_report),source=bind(__file__),
        original_TRAIN_signature=fold['train_signature'],human_rows=8400,paired_actual_paths=420,changed_decisions=changed,
        metadata_floor_seconds=earliest,actual_paths_at_floor=floor_counts,source_influence_replays=len(sources),
        maximum_scalar_replay_error=maximum_error,new_fits=0,new_native_paths=0,held_human_outcomes_read=False,
        selection_bias_corrected=False,neural_stream_variance_estimated=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(Path(output),result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('producer','floor-report','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();v=review(a.producer,a.floor_report,a.output);print(json.dumps({k:v[k] for k in ('status','changed_decisions','source_influence_replays','maximum_scalar_replay_error')}))
