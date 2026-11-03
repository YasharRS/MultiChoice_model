"""Register eight native parameter points/task; no targets, upload or fitting."""
from pathlib import Path
from datetime import datetime,timezone
import json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha
from behavioral.research.wang_bo_plan import make_plan,initial_candidates,UNIT_POINTS,BOUNDS,PARAMETERS
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from tools.build_shared_variability_jobs import checked_reference,REFERENCE
from tools.kaggle_parallel_vision import write_json

def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))

def prepare():
    goalpath=ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json';g=read(goalpath)
    if g['status']!='active':raise ValueError('Explicit resumed Goal required')
    local=ROOT.parent/'work/pooled_human_fit_20261103_v29';folder=local/'initial_inputs_01'
    regpath=ROOT/'research/WANG_BO_INITIAL_DESIGN_20261103_v29.json'
    if folder.exists() or regpath.exists():raise FileExistsError('Preserve immutable plans/design')
    folder.mkdir();plans=[];taskinfo={}
    for task,s in g['tasks'].items():
        ref=s['capsule_manifest'];cap=FrozenCaseEvidenceCapsule(Path(ref['path']).parent,ref['sha256'],task,s['identity']['checkpoint_sha256'])
        parent=checked_reference(task)[0]
        inv=read(ROOT.parent/'work/kaggle_parallel_vision'/REFERENCE/'artifact_inventory'/(parent['job']+'.json'))
        sizes={}
        for f in inv['files']:
            name=f['name']
            if name.startswith('human_outputs/batches/batch_'):
                prefix='/'.join(name.split('/')[:3]);sizes[prefix]=sizes.get(prefix,0)+f['downloaded_bytes']
        if not sizes:raise ValueError('Actual prior published-size evidence required')
        taskinfo[task]=dict(capsule_manifest=ref,identity=s['identity'],reference=s['reference_candidate'],
            publication_max_batch_bytes=max(sizes.values()),initial_points=initial_candidates(s['reference_candidate']))
        for a in [x for x in g['allocation'] if x['task']==task]:
            plan=make_plan(cap,task,s['reference_candidate'],a['shard_index'])
            path=folder/(task+'_shard'+str(a['shard_index'])+'.json');write_json(path,plan)
            plans.append(dict(a,plan=bind(path),canonical_batches=len(plan['batches']),native_data_paths=plan['coverage']['native_data_paths'],
                candidate_ids=plan['coverage']['candidate_ids'],publication_max_batch_bytes=max(sizes.values())))
    design=dict(schema='native_Wang_BO_initial_design_v29',status='registered_before_new_native_outcomes',
        recorded_at=datetime.now(timezone.utc).isoformat(),goal=bind(goalpath),
        parameter_order=list(PARAMETERS),bounds=[list(b) for b in BOUNDS],unit_points=[list(u) for u in UNIT_POINTS],
        initial_design='scipy.stats.qmc.Sobol(4,scramble=True,seed=0).random_base2(3); explicit serialized points avoid runtime RNG API differences.',
        points_per_task=8,actual_neural_repeats_per_image=3,source_images_per_class=12,
        source_selection='SHA256(Wang-BO-v29|seed0|source_id), independently within each visual class; all5noise versions.',
        parameter_changes=['gain','contrast','w_plus','inhibition_scale'],
        unchanged=['SNN','physical_thresholds','preprocessing','visual_TRAIN_connector','q95','NMDA_tau','background','excitatory_tau','selective_recurrence','input_clock','readout'],
        objective=g['objective'],validation=g['validation'],allocation=g['allocation'],
        added_value_design=g['mandatory_Wang_added_value'],protected_incumbents=g['protected_incumbents'],
        prior_GPU_costs=g['prior_GPU_costs'],prior_local_ledger=g['prior_local_ledger'],
        ownTRAIN_GP_history_per_context=True,old_losses_not_GP_training_data=True,
        threshold_eligibility='At most1/20 spontaneous background decisions and valid rotating-preference control per actual point; failed scientific points retained, no retry-as-infrastructure.',
        neural_sampling='Three actual reference streams/image; control/replay/padding never extra data; different images/conditions reuse streams and uncertainty must retain that clustering.',
        full_presented_coverage=False,final_R10_confirmation=False,
        human_outcomes_included=False,human_supervised_connector=False,new_fit_scores=0,new_remote_jobs=0,
        independent_initial_plan_tests_required=True,independent_assembled_preflight_required=True)
    write_json(regpath,design)
    result=dict(status='verified_not_uploaded_not_submitted',design=bind(regpath),tasks=taskinfo,plans=plans,
        native_data_paths=sum(p['native_data_paths'] for p in plans),new_remote_jobs=0,new_human_fits=0)
    write_json(folder/'preparation.json',result);return result

if __name__=='__main__':
    r=prepare();print(json.dumps(dict(status=r['status'],native_data_paths=r['native_data_paths'],batches=[x['canonical_batches'] for x in r['plans']])))
