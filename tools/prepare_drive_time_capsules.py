"""Package independently qualified connector evidence, never human targets."""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time,shutil
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.drive_time_capsule import DriveTimeEvidenceCapsule,SCHEMA,ANCHOR
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.kaggle_parallel_vision import write_json


def prepare(registration,output):
    tick=time.monotonic();cpu=time.process_time();registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every prepared capsule')
    reg=read(registration);require(reg['TRAIN_review']);review=read(reg['TRAIN_review']['path']);require(review['fit_plan']);fitplan=read(review['fit_plan']['path']);require(fitplan['inputs']);inputs=read(fitplan['inputs']['path'])
    if review['status']!='verified' or not review['all80_last_iterates_checked']:raise ValueError('All matched TRAIN results must be reviewed')
    if shutil.disk_usage(ROOT.anchor).free<reg['capsule_forecast_bytes']+reg['save_reserve_bytes']:raise OSError('Capsules plus save reserve do not fit')
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered transport source changed')
    output.mkdir();tasks={}
    for task,pspec in inputs['tasks'].items():
        require(pspec);plan=read(pspec['path']);f=plan['features'];k=len(f['classes']);taskout=output/task;taskout.mkdir();human=taskout/'human_evidence';human.mkdir()
        require(f['fixed_basis_manifest']);source=Path(f['fixed_basis_manifest']['path']).parent;reference=read(source/'manifest.json')
        # Every original logical path is retained; link only unchanged frozen
        # files inside the workspace after validating the reference manifest.
        base=taskout/'evidence_inputs';base.mkdir()
        if not source.resolve().is_relative_to(ROOT.parent/'work'):raise ValueError('Frozen reference must remain inside work')
        for p in source.rglob('*'):
            if not p.is_file():continue
            dest=base/p.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True)
            before=sha(p);os.link(p,dest)
            if sha(dest)!=before or not os.path.samefile(p,dest):raise ValueError('Frozen transport bytes changed')
        phi=np.load(f['phi']['path'],mmap_mode='r');require(plan['protocol']);protocol=read(plan['protocol']['path']);contexts={}
        for record in review['records']:
            if record['task']!=task or not record['native_probe_eligible']:continue
            require(record['result']);fitted=read(record['result']['path']);require(fitted['model']);require(fitted['evidence'])
            with np.load(fitted['model']['path']) as z:w=z['weights']
            with np.load(fitted['evidence']['path']) as z:e=z['evidence']
            np.testing.assert_allclose(e,np.maximum(phi.reshape(-1,256)@w,0).reshape(len(phi),30,k),rtol=0,atol=1e-10)
            context,family=record['context'],record['family'];name=context+'__'+family;folder=human/name;folder.mkdir();np.save(folder/'head.npy',w)
            np.savez_compressed(folder/'evidence.npz',evidence=e,labels=np.array([s['label'] for s in f['samples']]),noise=np.array([s['noise_level'] for s in f['samples']]),source_ids=np.array([s['source_id'] for s in f['samples']]))
            grouping,index=context.split('_');fold=protocol['tasks'][task]['folds'][grouping][int(index)]
            allowed=fold['train_ids'] if grouping=='source' else sorted({s['source_id'] for s in f['samples']})
            contexts[name]=dict(context=context,objective_family=family,mapping_sha256=sha(folder/'head.npy'),head_path=name+'/head.npy',evidence_sha256=sha(folder/'evidence.npz'),evidence_path=name+'/evidence.npz',
                source_model_sha256=fitted['model']['sha256'],source_result_sha256=record['result']['sha256'],ownTRAIN_signature_sha256=fitted['ownTRAIN_signature'],
                independently_TRAIN_probe_qualified=True,held_responses_used_for_learning=False,allowed_TRAIN_source_ids=allowed,bias=False,output='relu_causal_linear_head',
                positive_scale95=f['baseline_scale95'],scale_anchor=ANCHOR,new_head_clean95_DIAGNOSTIC_NOT_USED=fitted['new_head_clean95_DIAGNOSTIC_NOT_USED'],normalized_probabilities_are_sensory_input=False)
        manifest=dict(schema=SCHEMA,task=task,classes=f['classes'],identity=reference['identity'],reference_directory='evidence_inputs',reference_manifest_sha256=sha(base/'manifest.json'),contexts=contexts,
            scale_anchor=ANCHOR,fixed_visual_positive_scale95=f['baseline_scale95'],human_supervision_used=True,raw_human_records_included=False,human_response_targets_included=False,SNN_training=False,probabilities_are_sensory_input=False,
            scope='Explicitly human-TRAIN-trained connector; held images forward-evaluated without their response targets. Native pilot is only ownTRAIN selected images; no final human acceptance.')
        write_json(human/'manifest.json',manifest);cap=DriveTimeEvidenceCapsule(human,sha(human/'manifest.json'),task,f['case_identity']['checkpoint_sha256'])
        if set(cap.human_contexts)!=set(contexts):raise ValueError('Qualified head coverage differs')
        tasks[task]=dict(manifest=binding(human/'manifest.json'),contexts=list(contexts),checkpoint_sha256=f['case_identity']['checkpoint_sha256'],original_visual_mapping_sha256=f['fixed_visual_mapping']['sha256'],static_visual_scale95=f['baseline_scale95'])
    result=dict(schema='drive_time_connector_transport_preparation_v1',status='prepared_not_uploaded',registration=binding(registration),TRAIN_review=reg['TRAIN_review'],tasks=tasks,
        raw_human_rows_or_targets_included=False,class_probabilities_included=False,new_fits=0,new_native_paths=0,prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)
    write_json(output/'preparation.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=prepare(a.registration,a.output);print(json.dumps({'status':r['status'],'heads':{t:len(v['contexts']) for t,v in r['tasks'].items()}}))
