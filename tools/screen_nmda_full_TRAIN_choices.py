"""Full original source0 ownTRAIN choices after independent paired native union."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.nmda_train_confirmation_api import read,bind,sha
from tools.screen_nmda_charge_choices import own_rows,bound,GUARDS
from tools.assemble_nmda_full_TRAIN_confirmation import canonical_setting
from behavioral.research.pooled_observation import make_target
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.case_locked_readout import require_row_policy
from behavioral.pilot.observation import make_native
from tools.propose_wang_bo_contexts import metrics
from tools.kaggle_parallel_vision import write_json

COMPARISONS=(('K3_H75','K3_H100'),)


def inputs(registration,bank_path):
    reg=read(registration)
    for name,h in reg['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Registered behavioral code changed: '+name)
    if tuple(reg['choice_guards'])!=GUARDS or reg['nonworse_tolerance']!=1e-12:raise ValueError('Original guards changed')
    design=bound(reg['design']);manifest=bound(reg['jobs_manifest']);protocol=bound(reg['protocol'])
    dataset=protocol['dataset']
    if sha(dataset['trials_path'])!=dataset['trials_sha256']:raise ValueError('Original25200 observations changed')
    bank=read(bank_path)
    if (bank['schema']!='independent_full_ownTRAIN_NMDA_cached_complement_union_v29'
            or bank['status']!='verified' or bank['registration']!=reg['design']
            or bank['native_data_paths']!=2520 or bank['new_native_paths']!=1710
            or bank['reused_cached_paths']!=810 or len(bank['candidates'])!=2):
        raise ValueError('Independent complete2520-path paired ownTRAIN union required')
    complement=bound(bank['complement_bank'])
    if (complement['status']!='verified' or complement['jobs_manifest']!=reg['jobs_manifest']
            or complement['native_data_paths']!=1710):raise ValueError('Wrong complementary native proof')
    fold=next(f for f in protocol['tasks']['3class']['folds']['source'] if f['fold']==0)
    train=own_rows(dataset['trials_path'],'3class',fold)
    if len(train)!=8400 or fold['train_signature']!=design['original_source0_TRAIN_signature']:
        raise ValueError('Original full ownTRAIN scope changed')
    ids=design['all_full_TRAIN_image_indices'];job=manifest['jobs'][0];rows={};cells={}
    for entry in bank['candidates']:
        key='K3_H'+entry['point']
        if key not in ('K3_H100','K3_H75') or key in rows or entry['image_indices']!=ids:
            raise ValueError('Exactly two registered full-support point entries required')
        if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Bound actual union endpoints changed')
        rr=[json.loads(line) for line in Path(entry['endpoint_path']).read_text(encoding='utf-8').splitlines() if line.strip()]
        streams={};physical=set()
        for r in rr:
            index,repeat=r['index'],r['repeat'];identity=index,repeat
            if (identity in streams or index not in ids or repeat not in range(3)
                    or r['task']!='3class' or r['split']!='test_noisy'
                    or canonical_setting(r['setting'])!=canonical_setting(entry['candidate'])
                    or r['comparison_point']!=entry['point']):raise ValueError('Foreign or duplicated full-TRAIN model/path')
            if r['choice']>=0:
                if r['choice']>=3 or r['tie'] or r['timeout']:raise ValueError('Invalid native decision')
            elif r['choice']!=-1 or bool(r['tie'])==bool(r['timeout']):raise ValueError('Tie/timeout must stay separate')
            p=r['physical_native_path'];pk=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
            if pk in physical or p['version']!=1 or p['seed']!=job['native_seed'] or p['slot']!=r['slot']:
                raise ValueError('Duplicated or changed physical path')
            physical.add(pk);require_row_policy(r,job['decision_readout'])
            streams[identity]=tuple(r[n] for n in ('slot','source_id','label','noise_level','native_seed'))
        if (set(streams)!={(i,r) for i in ids for r in range(3)}
                or any(len({streams[i,r][0] for r in range(3)})!=3 for i in ids)
                or {r['source_id'] for r in rr}!=set(fold['train_ids'])):
            raise ValueError('Every original training source and actualR3 stream required')
        rows[key]=rr;cells[key]=dict(task='3class',entry=entry,endpoint=bind(entry['endpoint_path']),streams=streams)
    if cells['K3_H100']['streams']!=cells['K3_H75']['streams']:raise ValueError('Paired sensory streams differ')
    context=dict(fold=fold,train=train,ids=ids,pilot_TRAIN_signature=training_signature(train),source_ids=sorted(fold['train_ids']))
    return reg,bank,cells,rows,{'3class':context}


def screen(registration,bank_path,output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every full-TRAIN comparison')
    cpu,tick=time.process_time(),time.monotonic();reg,bank,cells,rows,contexts=inputs(registration,bank_path)
    context=contexts['3class'];target=make_target(context['train'],3,norms=context['fold']['norms'])
    measured={key:metrics(rows[key],3,target.matrix) for key in cells}
    matrices={key:dict(human_response_matrix=target.matrix.tolist(),model_response_matrix=make_native(rows[key],3).matrix.tolist()) for key in cells}
    guards={g:measured['K3_H75'][g]<=measured['K3_H100'][g]+1e-12 for g in GUARDS}
    eligible=all(c['entry']['readout_eligible'] for c in cells.values())
    case=dict(task='3class',context='source_0',cell='K3_H75',reference_cell='K3_H100',
        candidate=cells['K3_H75']['entry']['candidate'],candidate_endpoint=cells['K3_H75']['endpoint'],
        reference_endpoint=cells['K3_H100']['endpoint'],image_indices=context['ids'],pilot_source_ids=context['source_ids'],
        pilot_TRAIN_signature=context['pilot_TRAIN_signature'],original_ownTRAIN_signature=context['fold']['train_signature'],
        original_human_human_margins=context['fold']['human_human_margins'],
        candidate_metrics=measured['K3_H75'],reference_metrics=measured['K3_H100'],choice_guards=guards,
        native_controls_eligible=eligible,eligible_for_matched_TRAIN_observer_calibration=eligible and all(guards.values()))
    result=dict(schema='full_original_ownTRAIN_NMDA_choice_screen_v29',status='TRAIN_choice_screen_complete',
        registration=bind(registration),native_bank=bind(bank_path),cases=[case],all_cells=measured,response_matrices=matrices,
        full_original_ownTRAIN=True,people=20,human_TRAIN_rows=8400,images=420,actual_neural_repeats=3,
        observer_fits=0,held_human_outcomes_read=False,Wang_added_value_established=False,
        best_replaced=False,human_fit_accepted=False,goal_complete=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('registration','bank','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=screen(a.registration,a.bank,a.output)
    print(json.dumps(dict(status=r['status'],qualified=r['cases'][0]['eligible_for_matched_TRAIN_observer_calibration'])))
