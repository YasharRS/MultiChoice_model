"""Nominate and export a class-balanced causal memory connector on visual TRAIN.

Reuses the independently reconstructed conditional TRAIN study, its source-fold
Ridge weights and fixed regularization. TEST and human data are never opened.
This is a new development hypothesis after a failed native comparison, not an
unbiased validation estimate or a claimed fit improvement.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from bridge.augmented_data import load_augmented
from bridge.augmented_evidence import RobustEvidenceModel,drive
from bridge.temporal_evidence import TemporalEvidenceModel
from bridge.causal_calibration import raw_sparse,class_scales,calibrate,clean_scale,CausalCalibratedEvidenceModel
from tools.review_causal_train_evidence import independent_statistics,independent_transform


def nominate(candidates,k=3):
    reference=next(c for c in candidates if c.get('reference_input'))
    eligible=[c for c in candidates if c['status']=='complete' and c['mode']=='signed_integrated'
        and c['class_rms_beta']>0 and c['gain8_max_step_probability']<=1
        and c['noisy_balanced_accuracy']>=reference['noisy_balanced_accuracy']-.01
        and min(c['noisy_recall'])>0 and min(c['late_support_recall'])>0]
    if not eligible:raise ValueError('No balanced-memory candidate passes the prespecified visual TRAIN gate')
    return min(eligible,key=lambda c:(-min(c['late_support_recall']),-min(c['noisy_recall']),
        -c['noisy_balanced_accuracy'],c['base_parameters'],c['time_power'],c['class_rms_beta'],c['id']))


def prepare(study,output):
    study,output=Path(study).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Keep new TRAIN hypothesis immutable')
    report_path=study/'3class/comparison.json';proof_path=study/'review_3class/verification.json'
    report,proof=read(report_path),read(proof_path);source_path=Path(report['bank']);source=read(source_path)
    if (report['status']!='complete' or proof['status']!='verified' or proof['source_sha256']!=sha(report_path)
            or report['bank_sha256']!=sha(source_path) or proof['code_sha256']!=sha(ROOT/'tools/review_causal_train_evidence.py')
            or proof['fold_configurations_reconstructed']!=5*len(report['candidates'])
            or any(report[key] for key in ('uses_human_data','uses_test_features','uses_test_labels','snn_training'))):
        raise ValueError('Fully independently reconstructed unchanged visual TRAIN study required')
    output.mkdir(parents=True);started=time.monotonic()
    protocol=dict(schema='balanced_causal_memory_train_v1',task='3class',source_report=str(report_path),source_sha256=sha(report_path),
        independent_review=str(proof_path),independent_review_sha256=sha(proof_path),code_sha256=sha(__file__),
        selection='Signed cumulative memory; nonzero TRAIN class balancing; valid gain8; noisy TRAIN BA no more than1point below reference. Maximize weakest late-support recall, then weakest integrated recall, then integrated BA, fewer parameters and simpler envelope.',
        hypothesis='Combine persistent late evidence with fixed class balancing; evaluate full Wang separately before any promotion.',
        uses_test=False,uses_human=False,snn_training=False,new_ridge_fits=0,conditional_development_validation=True,goal_complete=False)
    write(output/'protocol.json',protocol)
    chosen=nominate(report['candidates']);write(output/'selection.json',dict(protocol,nominee=chosen))
    spec=source['tasks']['3class'];case=spec['cases'][chosen['base_case']];binding=case['training_binding']
    if sha(binding['train_proof_path'])!=binding['train_proof_sha256']:raise ValueError('Visual TRAIN data proof changed')
    data=load_augmented(binding['train_proof_path'],'3class',case['threshold']);base_path=source_path.parent/case['mapping_relative_path']
    if sha(base_path)!=case['mapping_sha256'] or data['provenance']['checkpoint_sha256']!=spec['checkpoint_sha256']:
        raise ValueError('Frozen mapping or SNN checkpoint differs')
    base=(TemporalEvidenceModel if case.get('temporal') else RobustEvidenceModel).load(base_path)
    raw=raw_sparse(base.weights,base.rms,base.temporal,data,np.arange(len(data['rows'])))
    gains,rms=class_scales(drive(raw,chosen['mode']),data['rows'],chosen['class_rms_beta'])
    evidence=calibrate(raw,chosen['mode'],gains,chosen['time_power']);scale=clean_scale(evidence,data['rows'])
    g2,r2,s2=independent_statistics(raw,data['rows'],chosen['mode'],chosen['class_rms_beta'],chosen['time_power'])
    np.testing.assert_allclose(gains,g2,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(rms,r2,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(evidence,independent_transform(raw,chosen['mode'],g2,chosen['time_power']),rtol=1e-12,atol=1e-12)
    if not np.isclose(scale,s2,rtol=1e-12,atol=1e-12):raise ValueError('Independent full TRAIN rate scale differs')
    fit_manifest=dict(base.fit_manifest,drive_mode=chosen['mode'],class_rms_beta=chosen['class_rms_beta'],time_power=chosen['time_power'],
        class_rms=rms.tolist(),base_case=chosen['base_case'],base_mapping_sha256=sha(base_path),base_metadata_sha256=sha(base_path.with_suffix('.json')),
        conditional_cv_protocol_sha256=sha(output/'protocol.json'),normalization_source='All visual TRAIN after conditional source-fold selection; positive95 from clean TRAIN only')
    model=CausalCalibratedEvidenceModel(base.classes,base.representation,base.temporal,base.weights.copy(),base.rms.copy(),gains,scale,fit_manifest,base.alpha)
    model_path=output/'model.npz';model.save(model_path);reloaded=CausalCalibratedEvidenceModel.load(model_path)
    np.testing.assert_array_equal(reloaded.weights,base.weights);np.testing.assert_array_equal(reloaded.rms,base.rms)
    np.testing.assert_allclose(reloaded.sparse_transform(data,np.arange(10)),evidence[:10],atol=1e-12,rtol=1e-12)
    zero=np.zeros((2,30,len(base.classes)));np.testing.assert_array_equal(calibrate(zero,chosen['mode'],gains,chosen['time_power']),zero)
    changed=raw[:10].copy();changed[:,15:]+=1
    np.testing.assert_array_equal(calibrate(changed,chosen['mode'],gains,chosen['time_power'])[:,:15],evidence[:10,:15])
    maxp=float(evidence.max()*320/scale*.0001)
    result=dict(protocol,status='train_locked_not_gpu_evaluated',nominee={key:chosen[key] for key in ('id','base_case','mode','class_rms_beta','time_power','noisy_balanced_accuracy','noisy_recall','late_support_balanced_accuracy','late_support_recall')},
        model=str(model_path),model_sha256=sha(model_path),metadata_sha256=sha(model_path.with_suffix('.json')),selection_sha256=sha(output/'selection.json'),
        class_gains=gains.tolist(),positive_scale95=scale,checkpoint_sha256=spec['checkpoint_sha256'],parameter_sha256=spec['parameter_sha256'],
        training_rows=len(data['rows']),rate_step_probability_gain8=maxp,rate_domain_valid=maxp<=1,independent_normalization_verified=True,
        original_ridge_weights_unchanged=True,causality_verified=True,zero_evidence_verified=True,wall_seconds=time.monotonic()-started,
        interpretation='Only visual TRAIN evidence selected this mapping. Conditional CV reuses prior regularization; native/human improvement remains untested.')
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=600):r=prepare(a.study,a.output)
    print(json.dumps(r))
