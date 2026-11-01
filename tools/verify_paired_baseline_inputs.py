"""Prove equality of refrozen controls for the exact old native input plan.

No neuron simulation, fitting, relabelling or copying of native outcomes.
Arrays and actual per-batch sensory schedules must match byte for byte.
"""
from __future__ import annotations
import argparse,ast,hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.research.connector_gpu import batch_input
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
from bridge.paired_learning_capsule import PairedLearningEvidenceCapsule
from decision.config import WangConfig


def exact(a,b,label):
    a,b=np.asarray(a),np.asarray(b)
    if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():
        raise ValueError('Byte-identical baseline requirement failed: '+label)
    return hashlib.sha256(a.tobytes()).hexdigest()


def input_function_identity(old_source):
    """An unrelated R10 serializer edit cannot change this R1 input function."""
    current=(ROOT/'behavioral/research/connector_gpu.py').read_bytes()
    def body(raw):
        node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='batch_input')
        return ast.dump(node,include_attributes=False)
    a,b=body(old_source),body(current)
    if a!=b:raise ValueError('Original batch_input numeric interpretation changed')
    return dict(old_module_sha256=hashlib.sha256(old_source).hexdigest(),
        current_module_sha256=hashlib.sha256(current).hexdigest(),batch_input_AST_sha256=hashlib.sha256(a.encode()).hexdigest(),
        exact_input_function_equal=True,noninput_module_bytes_are_not_claimed_equal=True)


def compare_plan_inputs(old,new,job):
    plan=job['native_plan'];k=job['n_choices']
    cfg=WangConfig(k,batch_size=20,seed=job.get('native_seed',1729),stim_on_ms=50,
        stim_off_ms=job['stimulus_envelope_ms'])
    rows=[]
    for batch in plan['batches']:
        a=batch_input(old,batch,cfg);b=batch_input(new,batch,cfg)
        if a[1]!=b[1] or a[2]!=b[2] or a[3].to_dict()!=b[3].to_dict():
            raise ValueError('Baseline gain, slot alignment or circuit parameters differ')
        evidence_hash=exact(a[0],b[0],'30bin sensory evidence')
        schedule_hash=exact(a[4],b[4],'actual per-integration-step sensory Hz')
        rows.append(dict(index=batch['index'],setting=batch['setting']['id'],valid_slots=a[2],
            evidence_sha256=evidence_hash,schedule_sha256=schedule_hash))
    return rows


def verify(new_root,jobs_paths,output):
    new_root,output=Path(new_root).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every input-equivalence audit')
    results={}
    for path in jobs_paths:
        path=Path(path).resolve();manifest=read(path)
        if len(manifest['jobs'])!=1:raise ValueError('One explicit original native job per control required')
        job=manifest['jobs'][0];case=job.get('snn_case')
        if case not in ('original','physical_initial') or case in results or job['tasks']!=['3class']:
            raise ValueError('Distinct original and physical-initial K3 controls required')
        if job['native_plan']['stage']!='robust_connector_search':
            raise ValueError('Only the original R1 screen input plan is covered; no R10 readout transfer')
        old_root=Path(job['evidence_origin_manifest']).parent
        a,b=read(old_root/'manifest.json'),read(new_root/case/'manifest.json')
        if a['identity']!=b['identity'] or a['classes']!=b['classes']:
            raise ValueError('SNN checkpoint, physical thresholds or class ordering differs')
        old=FrozenCaseEvidenceCapsule(old_root,sha(old_root/'manifest.json'),'3class',a['identity']['checkpoint_sha256'])
        new=PairedLearningEvidenceCapsule(new_root/case,sha(new_root/case/'manifest.json'),'3class',b['identity']['checkpoint_sha256'])
        arrays={}
        for split in ('test_clean','test_noisy'):
            if old.samples[split]!=new.samples[split]:raise ValueError('Baseline source/label/noise order differs')
            arrays[split]=exact(old.arrays['causal-kernel'][split],new.arrays['causal-kernel'][split],split)
        if sha(job['bundle_path'])!=job['bundle_sha256']:raise ValueError('Original native source changed')
        with zipfile.ZipFile(job['bundle_path']) as z:
            files=json.loads(z.read('source_manifest.json'))['files']
            function_proof=input_function_identity(z.read('behavioral/research/connector_gpu.py'))
        protected=('bridge/schedule.py','behavioral/pilot/protocol.py','behavioral/research/intrinsic_plan.py',
            'decision/inputs.py','decision/config.py','decision/model.py','decision/tunable.py','decision/extended.py')
        if any(files.get(name)!=sha(ROOT/name) for name in protected):
            raise ValueError('Original input/schedule/config interpretation changed')
        batches=compare_plan_inputs(old,new,job)
        results[case]=dict(source_jobs=str(path),source_jobs_sha256=sha(path),ref=job['kernel_slug'],
            native_plan_sha256=job['native_plan']['plan_sha256'],
            old_capsule_sha256=sha(old_root/'manifest.json'),new_capsule_sha256=sha(new_root/case/'manifest.json'),
            protected_interpretation_sha256={name:files[name] for name in protected},
            original_input_function_identity=function_proof,
            full_split_evidence_sha256=arrays,batches=batches,all_native_inputs_byte_equal=True)
    if set(results)!={'original','physical_initial'}:raise ValueError('Both baseline controls must be audited')
    value=dict(schema='paired_refrozen_baseline_exact_native_inputs_v1',status='verified_inputs_for_same_original_plan',
        cases=results,code_sha256=sha(__file__),new_neural_trials=0,new_fits=0,
        native_outputs_transferred=False,human_fit_accepted=False,
        scope='Evidence, gain, actual time-grid rates, circuit arguments and valid slots equal for the exact old plan. Native output integrity remains bound to its original independent audit.')
    output.mkdir(parents=True);write(output/'comparison.json',value);return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('new-root','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--jobs',type=Path,nargs=2,required=True);a=p.parse_args()
    r=verify(a.new_root,a.jobs,a.output);print(json.dumps(dict(status=r['status'],cases=list(r['cases']))),flush=True)
