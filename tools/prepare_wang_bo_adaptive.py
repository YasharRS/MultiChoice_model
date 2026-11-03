"""Verify own-context proposals and register a deduplicated six-account wave."""
from pathlib import Path
from datetime import datetime,timezone
import json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.wang_bo_adaptive_plan import physical_groups,make_plan,CONTEXTS
from behavioral.research.wang_bo_plan import BOUNDS
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.kaggle_parallel_vision import write_json
from decision.extended import ExtendedCircuit

BASE=ROOT.parent/'work/pooled_human_fit_20261103_v29'
INITIAL='20261031t201300z-wang-bo-init-20261103t005211z'
REG=ROOT/'research/WANG_BO_FACTORED_NATIVE_DESIGN_20261103_v29.json'
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def bound(b):
    if bind(b['path'])!=b:raise ValueError('Immutable proposal/evidence changed')
    return read(b['path'])

def prepare():
    output=BASE/'adaptive_inputs_01';source=BASE/'Wang_BO_factored_ownTRAIN_GP_proposals_01/proposals.json'
    if output.exists() or REG.exists():raise FileExistsError('Preserve adaptive wave preparation')
    proposals=read(source);registration=bound(proposals['registration']);goal=read(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json');review=bound(proposals['TRAIN_review'])
    for n,d in registration['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Bound factorized proposal source changed')
    if (proposals['schema']!='ownTRAIN_Wang_GP_factored_proposals_v29' or proposals['native_submissions']!=0
        or proposals['held_evaluation_performed'] or review['observer_ledger']!=proposals['observer_ledger']):raise ValueError('Sealed ownTRAIN only proposal bank required')
    fits=Path(proposals['observer_ledger']['path']).parent;ledger=bound(proposals['observer_ledger']);logical={};groups={};proofs=[]
    for task,spec in goal['tasks'].items():
        attempt=next(a for a in ledger['attempts'] if a['task']==task);contexts=bound(attempt['result'])['contexts'];known={c['name']:c for c in contexts}
        entries=[p for p in proposals['proposals'] if p['task']==task]
        if sorted(e['context'] for e in entries)!=sorted(CONTEXTS):raise ValueError('All original10contexts/task required')
        logical[task]=[]
        for e in entries:
            if e['status']!='one_ownTRAIN_proposal_requires_native_measurement' or len(e['new_proposals'])!=1 or e['other_context_outcomes_used'] or e['held_evaluation_performed']:raise ValueError('One independently proposed own-context setting required')
            p=e['new_proposals'][0];ctx=e['context'];actual=known[ctx]['TRAIN_proof']
            if p['proposal_origin']!=ctx or p['original_ownTRAIN_signature']!=actual['original_ownTRAIN_signature'] or p['pilot_TRAIN_signature']!=actual['pilot_TRAIN_signature']:raise ValueError('Proposal borrowed another context')
            unit=p['unit_point'];v=[lo+x*(hi-lo) for x,(lo,hi) in zip(unit,BOUNDS)];ref=spec['reference_candidate']
            expected=dict(ref,id=p['candidate']['id'],gain=ref['gain']*2**v[0],contrast=v[1],circuit=ExtendedCircuit.from_dict(dict(ref['circuit'],w_plus=v[2],inhibition_scale=v[3])).to_dict())
            if len(unit)!=4 or any(not 0<=x<=1 for x in unit) or p['candidate']!=expected or not p['surrogate_values_are_not_results']:raise ValueError('Unregistered extra parameter or surrogate result')
            logical[task].append(dict(context=ctx,candidate=p['candidate'],original_ownTRAIN_signature=p['original_ownTRAIN_signature'],pilot_TRAIN_signature=p['pilot_TRAIN_signature']))
            proofs.append(dict(task=task,context=ctx,original_ownTRAIN_signature=p['original_ownTRAIN_signature'],pilot_TRAIN_signature=p['pilot_TRAIN_signature'],parameters_only_no_raw_human_upload=True))
        groups[task]=physical_groups(task,logical[task])
    initial=read(ROOT/'dist/kaggle_parallel_vision'/INITIAL/'jobs_manifest.json');plans=[];tasks={};output.mkdir()
    for task,spec in goal['tasks'].items():
        b=spec['capsule_manifest'];cap=FrozenCaseEvidenceCapsule(Path(b['path']).parent,b['sha256'],task,spec['identity']['checkpoint_sha256']);sizes={}
        for j in [j for j in initial['jobs'] if j['tasks']==[task]]:
            inv=read(ROOT.parent/'work/kaggle_parallel_vision'/INITIAL/'artifact_inventory'/(j['job']+'.json'))
            for f in inv['files']:
                if f['name'].startswith('human_outputs/batches/batch_'):
                    key=j['job'],'/'.join(f['name'].split('/')[:3]);sizes[key]=sizes.get(key,0)+f['downloaded_bytes']
        tasks[task]=dict(capsule_manifest=b,identity=spec['identity'],reference=spec['reference_candidate'],publication_max_batch_bytes=max(sizes.values()),physical_settings=len(groups[task]),logical_contexts=10)
        for a in [a for a in goal['allocation'] if a['task']==task]:
            p=make_plan(cap,task,spec['reference_candidate'],groups[task],a['shard_index']);path=output/(task+'_shard'+str(a['shard_index'])+'.json');write_json(path,p)
            plans.append(dict(a,plan=bind(path),canonical_batches=len(p['batches']),native_data_paths=p['coverage']['native_data_paths'],logical_context_path_views=p['coverage']['logical_context_path_views'],publication_max_batch_bytes=max(sizes.values())))
    physical=sum(p['native_data_paths'] for p in plans);views=sum(p['logical_context_path_views'] for p in plans)
    design=dict(schema='native_ownTRAIN_factored_Wang_GP_design_v29',status='registered_before_native_measurement',recorded_at=datetime.now(timezone.utc).isoformat(),
        goal=bind(ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json'),proposals=bind(source),proposal_registration=proposals['registration'],TRAIN_review=proposals['TRAIN_review'],
        source_scope_proofs=proofs,physical_groups=groups,allocation=goal['allocation'],prior_GPU_costs=bind(BASE/'account_costs_after_Wang_BO_initial_01.json'),prior_local_ledger=bind(source),
        native_repeats_per_image=3,source_images_per_class=12,all5noise_versions=True,physical_native_paths=physical,logical_context_path_views=views,
        physical_settings=sum(len(v) for v in groups.values()),logical_suggestions=20,saved_physical_paths_by_exact_deduplication=views-physical,
        deduplication='Only bit-identical physical model/evidence/window/stream settings independently selected by each logical owner share simulation. All owner restrictions remain; never use another context adaptive point without an independent same-setting proposal.',
        objective=goal['objective'],validation=goal['validation'],unchanged=['SNN','visual-only connector','q95','native2000neurons','dt.1msEulerfloat64','NMDA/delay/refractory','inputclock','readout'],
        changed_parameters=['gain','contrast','w_plus','inhibition_scale'],human_outcomes_included=False,human_supervised_connector=False,
        actual_neural_measurement_required=True,full_presented_coverage=False,final_R10_confirmation=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,design);result=dict(status='verified_not_uploaded_not_submitted',design=bind(REG),proposals=bind(source),plans=plans,tasks=tasks,native_data_paths=physical,logical_context_path_views=views,new_remote_jobs=0,new_human_fits=0)
    write_json(output/'preparation.json',result);return result

if __name__=='__main__':
    r=prepare();print(json.dumps(dict(status=r['status'],physical_paths=r['native_data_paths'],logical_views=r['logical_context_path_views'],batches=[p['canonical_batches'] for p in r['plans']])))
