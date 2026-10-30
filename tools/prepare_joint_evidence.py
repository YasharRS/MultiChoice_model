"""Lock TRAIN-only connector hypotheses before deriving their cached TEST drive.

Original frozen vision caches are reused. TEST class accuracy and human outcomes
never choose or train a mapper. Several explicit cases can share a model family;
each binds its weight bytes, metadata, causal drive and clean-TRAIN scale.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.activation_data import load_activation_test
from bridge.augmented_evidence import RobustEvidenceModel
from bridge.temporal_evidence import TemporalEvidenceModel
from tools.prepare_activation_evidence import select


def prepare(round_id,source_round,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Joint evidence hypotheses are immutable')
    root=ROOT.parent/'work/iterative_human_fit'/source_round
    base=read(root/'activation_evidence/manifest.json')
    train_proof=Path(base['activation_train_proof']);test_proof=Path(base['activation_test_proof']);train=read(train_proof);test=read(test_proof)
    if any(read(p)['status']!='verified' for p in (train_proof,test_proof)):raise ValueError('Both original TRAIN/TEST feature banks must be verified')
    regional_proof=root/'activation_train_regions/comparison.json'
    if read(regional_proof)['parent_verification_sha256']!=sha(train_proof):raise ValueError('Regional TRAIN proof is not bound to the original event partition')
    proofs={sha(p):p for p in (train_proof,regional_proof)}
    reports={
        '3class':{'reference-global-temporal':root/'activation_connectors/3class/comparison.json',
                  'regional-shared':root/'activation_shared/3class/regional_sum/comparison.json',
                  'regional-temporal':root/'activation_regional_temporal/3class/comparison.json'},
        '4class':{'reference-global-temporal':root/'activation_connectors/4class/comparison.json',
                  'global-shared':root/'activation_shared/4class/global_sum/comparison.json'}}
    chosen={};models={};records={};report_hashes={}
    for task,paths in reports.items():
        chosen[task]={};models[task]={};records[task]={};report_hashes[task]={}
        for name,p in paths.items():
            report=read(p);candidate=select(report);path=Path(candidate['model_path']);meta=read(path.with_suffix('.json'))
            if sha(path)!=candidate['model_sha256'] or sha(path.with_suffix('.json'))!=candidate['metadata_sha256']:raise ValueError('TRAIN-selected model snapshot changed')
            cls=TemporalEvidenceModel if candidate['family']=='linear_temporal' else RobustEvidenceModel
            model=cls.load(path);provenance=model.fit_manifest['provenance'];proof=proofs.get(provenance['proof_sha256'])
            if proof is None or report['binding']['proof_sha256']!=sha(proof):raise ValueError('Unregistered or changed TRAIN source proof')
            entry=read(proof)['tasks'][task]
            if any(provenance[key]!=entry[key] for key in ('checkpoint_sha256','parameter_sha256','profile','activation_settings')) or model.fit_manifest['row_count']!=entry['n']:raise ValueError('Model was not trained on this complete frozen TRAIN source')
            if model.fit_manifest['training_data']!='clean_and_noisy_visual_TRAIN_only' or model.alpha!=candidate['lambda_value']*entry['n']:raise ValueError('Selected mean-loss regularization or TRAIN-only scope differs')
            if model.classes!=tuple(train['tasks'][task]['classes']) or provenance['representation']!=entry['representation'] or provenance['profile']!='gray_background':raise ValueError('Class/representation/activation alignment differs')
            chosen[task][name]=candidate;models[task][name]=model;report_hashes[task][name]=sha(p)
            records[task][name]=dict(report_path=str(p.resolve()),report_sha256=sha(p),train_proof_path=str(proof.resolve()),train_proof_sha256=sha(proof))
    output.mkdir(parents=True)
    selection=dict(schema='locked_activation_case_selection_v1',selection=chosen,training_bindings=records,
        test_used_for_selection=False,human_outcomes_used=False,source_round=source_round,selection_reports=report_hashes,
        scope='Each family hypothesis is chosen by five source-grouped visual TRAIN folds. The original global temporal mapper is retained as reference. Existing TEST features are evaluation inputs, not a new blind test.')
    write(output/'visual_train_selection.json',selection);lock=sha(output/'visual_train_selection.json')
    manifest=dict(schema='prepared_robust_spike_evidence_bank_v1',status='preparing',round_id=round_id,source_round_id=source_round,
        selection_sha256=lock,sensory_family='frozen_gray_activation',activation_train_proof=str(train_proof.resolve()),activation_train_proof_sha256=sha(train_proof),
        activation_test_proof=str(test_proof.resolve()),activation_test_proof_sha256=sha(test_proof),human_data_included=False,wang_simulated=False,test_training=False,
        reference_case='reference-global-temporal',tasks={})
    for task,hypotheses in chosen.items():
        entry=train['tasks'][task];manifest['tasks'][task]=dict(classes=entry['classes'],checkpoint_sha256=entry['checkpoint_sha256'],parameter_sha256=entry['parameter_sha256'],cases={})
        for name,candidate in hypotheses.items():
            model=models[task][name];folder=output/task/name;folder.mkdir(parents=True);source=Path(candidate['model_path'])
            for p in (source,source.with_suffix('.json')):shutil.copyfile(p,folder/('mapping'+p.suffix))
            case=dict(threshold=candidate['threshold'],profile='gray_background',activation_settings=entry['activation_settings'],family=model.family,
                temporal=model.temporal,representation=model.representation,mapping_relative_path=(folder/'mapping.npz').relative_to(output).as_posix(),
                mapping_sha256=sha(source),mapping_metadata_sha256=sha(source.with_suffix('.json')),positive_scale95=model.positive_scale95,
                drive_mode=candidate['mode'],alpha=model.alpha,lambda_value=candidate['lambda_value'],training_scope='clean_and_noisy_visual_TRAIN_only',
                training_binding=records[task][name],activation_test_proof_sha256=sha(test_proof),splits={})
            manifest['tasks'][task]['cases'][name]=case
            for split in ('test_clean','test_noisy'):
                data=load_activation_test(test_proof,task,split,model.representation);rows=data['samples'];x=data['arrays'][model.representation];e=model.transform(x)
                if e.shape!=(len(rows),30,len(model.classes)) or not np.isfinite(e).all() or np.any(e<0):raise ValueError('Invalid causal evidence')
                if model.transform(np.zeros_like(x[:1])).any():raise ValueError('Zero spikes must produce zero additional sensory evidence')
                path=folder/(split+'.npz');np.savez_compressed(path,evidence=e,labels=np.array([r['label'] for r in rows]),noise=np.array([r['noise_level'] for r in rows]),source_ids=np.array([r['source_id'] for r in rows]))
                case['splits'][split]=dict(relative_path=path.relative_to(output).as_posix(),sha256=sha(path),n=len(rows))
            write(output/'manifest.json',manifest)
    if sha(output/'visual_train_selection.json')!=lock:raise ValueError('TEST changed the TRAIN-only connector lock')
    manifest['status']='prepared';write(output/'manifest.json',manifest);return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);p.add_argument('--source-round',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v=prepare(a.round_id,a.source_round,a.output);print(json.dumps(dict(status=v['status'],cases={t:list(e['cases']) for t,e in v['tasks'].items()},human_data_included=False)))
