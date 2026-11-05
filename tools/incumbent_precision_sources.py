"""Derive declared input/plan hooks; retain the executed numerical child exactly."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.class_shared_coupling_source import replace_once,verify as verify_parent
from tools.joint_intrinsic_source import _function


def worker(root):
    s=(Path(root)/'behavioral/research/class_shared_coupling_gpu.py').read_text(encoding='utf-8')
    for suffix in ('input','plan'):
        s=s.replace('behavioral.research.class_shared_coupling_'+suffix,'behavioral.research.incumbent_precision_'+suffix)
    s=s.replace('two_gpu_class_shared_coupling_v33','two_gpu_incumbent_sensory_variance_v34')
    s=s.replace('class_shared_transfer_fixed_intrinsic_v33','fixed_incumbent_mean_matched_precision_v34')
    s=replace_once(s,"varied_sensory_parameters=['mix','gain','temporal_tilt']","varied_sensory_parameters=['sensory_event_scale','compensating_sensory_rate_gain']")
    s=replace_once(s,'from behavioral.research.incumbent_precision_plan import PARENT_PHASE',
        'from behavioral.research.incumbent_precision_plan import PARENT_PHASE,CURRENT_PHASE\nfrom behavioral.research.incumbent_precision_input import verify_current_anchor')
    s=replace_once(s,"    write(Path(folder)/'batch.json',metadata);return metadata",
        "    if batch['phase']==CURRENT_PHASE:\n"
        "        proof=verify_current_anchor(raw,e,gain,job)\n"
        "        path=Path(folder)/'current_input_verification.json';write(path,proof)\n"
        "        metadata['artifacts'][path.name]=dict(bytes=path.stat().st_size,sha256=sha(path))\n"
        "    write(Path(folder)/'batch.json',metadata);return metadata")
    return s.encode()


def validation(root):
    s=(Path(root)/'behavioral/research/class_shared_coupling_validation.py').read_text(encoding='utf-8')
    for suffix in ('gpu','plan'):
        s=s.replace('behavioral.research.class_shared_coupling_'+suffix,'behavioral.research.incumbent_precision_'+suffix)
    return s.encode()


def collector(root):
    s=(Path(root)/'tools/collect_class_shared_coupling.py').read_text(encoding='utf-8')
    for suffix in ('input','plan','validation','contract'):
        s=s.replace('behavioral.research.class_shared_coupling_'+suffix,'behavioral.research.incumbent_precision_'+suffix)
    s=s.replace('load_capsule,reconstruct_plan,DATA_PHASE,PARENT_PHASE','load_capsule,reconstruct_plan,DATA_PHASE,PARENT_PHASE,CURRENT_PHASE')
    s=replace_once(s,"job['class_shared_coupling_design']==design['jobs'][job['job']]","job['incumbent_precision_design']==design['jobs'][job['job']]")
    s=replace_once(s,'rows=[];controls={};parent_proof=None','rows=[];controls={};parent_proof=None;current_proof=None')
    marker='                rates=causal_rates(counts,dt_ms=.1,pool_size=240,window_ms=50.)'
    s=replace_once(s,marker,
        "                if batch['phase']==CURRENT_PHASE:\n"
        "                    ps=job['precision_input_anchor']\n"
        "                    require(sha(inv.get(code+ps['relative_path']))==ps['sha256'],'Current anchor bytes changed')\n"
        "                    with np.load(inv.get(code+ps['relative_path']),allow_pickle=False) as z: fixed={n:z[n] for n in z.files}\n"
        "                    current_proof=dict(status='verified',anchor_sha256=ps['sha256'],checks=compare_fixed_parent(fixed,raw,e,gain),source_ref=ps['ref'],source_version=1,source_batch=ps['batch'],technical_anchor_not_a_scored_new_trial=True)\n"
        "                    require(inv.json(path+'current_input_verification.json')==current_proof,'Current input native replay differs')\n"+marker)
    s=s.replace('sensory_event_precision_changed=False','sensory_event_precision_changed=True')
    s=s.replace('connector_weights_changed=True,intrinsic_parameters_changed=False','connector_weights_changed=False,intrinsic_parameters_changed=False')
    s=s.replace("require(parent_proof is not None,'Actual fixed-parent replay missing')","require(parent_proof is not None and current_proof is not None,'Both actual fixed-parent and current-input replays required')")
    s=s.replace('fixed_parent_anchor=parent_proof,status=', 'fixed_parent_anchor=parent_proof,current_input_anchor=current_proof,status=')
    s=s.replace('verified_class_shared_coupling_full_noisy_R1_v33','verified_incumbent_precision_full_noisy_R1_v34')
    return s.encode()


def verify(root):
    root=Path(root);verify_parent(root)
    for n,fn in [('behavioral/research/incumbent_precision_gpu.py',worker),
                 ('behavioral/research/incumbent_precision_validation.py',validation),
                 ('tools/collect_incumbent_precision.py',collector)]:
        if (root/n).read_bytes()!=fn(root):raise ValueError('Undeclared intervention executor change: '+n)
    old=(root/'behavioral/research/class_shared_coupling_gpu.py').read_text(encoding='utf-8')
    new=worker(root).decode()
    for name in ('worker_environment','validate_counts','verify_old_anchor','merge_worker_results','physical_device','child'):
        if _function(old,name)!=_function(new,name):raise ValueError('Numerical stepping/replay child changed')
    return dict(status='verified_declared_variance_hooks_only',numerical_child_AST_unchanged=True)


def materialize(root):
    root=Path(root)
    for n,fn in [('behavioral/research/incumbent_precision_gpu.py',worker),
                 ('behavioral/research/incumbent_precision_validation.py',validation),
                 ('tools/collect_incumbent_precision.py',collector)]:
        path=root/n;value=fn(root)
        if path.exists() and path.read_bytes()!=value:raise ValueError('Preserve existing different source')
        if not path.exists():path.write_bytes(value)
    return verify(root)


if __name__=='__main__':print(materialize(Path(__file__).resolve().parents[1]))
