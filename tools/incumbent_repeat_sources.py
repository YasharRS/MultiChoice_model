"""Derive only a frozen-model repetition scheduler; keep native child AST exact."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.class_shared_coupling_source import replace_once,verify as verify_parent
from tools.joint_intrinsic_source import _function


def worker(root):
    s=(Path(root)/'behavioral/research/incumbent_precision_gpu.py').read_text(encoding='utf-8')
    for suffix in ('input','plan'):
        s=s.replace('behavioral.research.incumbent_precision_'+suffix,'behavioral.research.incumbent_repeat_'+suffix)
    s=s.replace('two_gpu_incumbent_sensory_variance_v34','two_gpu_incumbent_repeat_confirmation_v34')
    s=s.replace('fixed_incumbent_mean_matched_precision_v34','fixed_incumbent_additional_repeat_v34')
    s=replace_once(s,"job.get('coupling_fitting') is not True","job.get('coupling_fitting') is not False")
    s=replace_once(s,'recurrent_fitting=False,coupling_fitting=True,human_fitting=False',
        'recurrent_fitting=False,coupling_fitting=False,human_fitting=False')
    s=replace_once(s,"varied_sensory_parameters=['sensory_event_scale','compensating_sensory_rate_gain']",
        'varied_sensory_parameters=[]')
    return s.encode()


def validation(root):
    s=(Path(root)/'behavioral/research/incumbent_precision_validation.py').read_text(encoding='utf-8')
    for suffix in ('gpu','plan'):
        s=s.replace('behavioral.research.incumbent_precision_'+suffix,'behavioral.research.incumbent_repeat_'+suffix)
    s=s.replace('One actual original repeat0 path for every presented noisy image required',
        'One actual registered additional-repeat path for every presented noisy image required')
    return s.encode()


def collector(root):
    s=(Path(root)/'tools/collect_incumbent_precision.py').read_text(encoding='utf-8')
    for suffix in ('input','plan','validation','contract'):
        s=s.replace('behavioral.research.incumbent_precision_'+suffix,'behavioral.research.incumbent_repeat_'+suffix)
    s=s.replace("job['incumbent_precision_design']","job['incumbent_repeat_design']")
    s=s.replace("job['precision_input_anchor']","job['repeat_input_anchor']")
    s=s.replace('sensory_event_precision_changed=True','sensory_event_precision_changed=False')
    s=replace_once(s,'native_repeats_per_image=1,readout_eligible=',
        "native_repeats_per_image=1,registered_additional_repeat=plan['additional_repeat'],readout_eligible=")
    s=s.replace('verified_incumbent_precision_full_noisy_R1_v34','verified_incumbent_additional_repeat_bank_v34')
    return s.encode()


def verify(root):
    root=Path(root);verify_parent(root)
    for name,fn in (
        ('behavioral/research/incumbent_repeat_gpu.py',worker),
        ('behavioral/research/incumbent_repeat_validation.py',validation),
        ('tools/collect_incumbent_repeat.py',collector)):
        if (root/name).read_bytes()!=fn(root):raise ValueError('Undeclared repetition adapter change: '+name)
    old=(root/'behavioral/research/class_shared_coupling_gpu.py').read_text(encoding='utf-8');new=worker(root).decode()
    for name in ('worker_environment','validate_counts','verify_old_anchor','merge_worker_results','physical_device','child'):
        if _function(old,name)!=_function(new,name):raise ValueError('Native numerical child changed: '+name)
    return dict(status='verified_frozen_model_repetition_hooks_only',numerical_child_AST_unchanged=True)


def materialize(root):
    root=Path(root)
    for name,fn in (
        ('behavioral/research/incumbent_repeat_gpu.py',worker),
        ('behavioral/research/incumbent_repeat_validation.py',validation),
        ('tools/collect_incumbent_repeat.py',collector)):
        p=root/name;raw=fn(root)
        if p.exists() and p.read_bytes()!=raw:raise ValueError('Preserve existing different adapter')
        if not p.exists():p.write_bytes(raw)
    return verify(root)


if __name__=='__main__':print(materialize(ROOT))
