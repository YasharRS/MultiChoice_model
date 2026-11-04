"""Declare exact worker/review changes for the same-input true-OFF control."""
import ast
from pathlib import Path


def edited(raw,changes):
    result=raw
    for old,new,count in changes:
        if result.count(old)!=count:raise ValueError('Retained source shape changed: '+old)
        result=result.replace(old,new)
    ast.parse(result)
    return result.encode('utf-8')


def worker(root):
    raw=(Path(root)/'behavioral/research/nmda_train_confirmation_gpu.py').read_text(encoding='utf-8')
    old_gate="""        with (folder/'gate.log').open('w') as stream:
            subprocess.run([sys.executable,'-u','-m','decision.nmda_charge_validation','--output',str(temp/'gate'),
                '--reference',payload['validation_dir'],'--k',str(cfg.n_choices)],stdout=stream,stderr=subprocess.STDOUT,
                check=True,timeout=max(1,min(600,deadline-time.monotonic())))
        gate_folder=root/'gpu_validation' if gpu==0 else folder/'gpu_validation'
        shutil.copytree(temp/'gate',gate_folder,ignore=shutil.ignore_patterns('cuda_build'))"""
    new_gate="""        gate_folder=root/'gpu_validation' if gpu==0 else folder/'gpu_validation'
        with (folder/'gate.log').open('w') as stream:
            try:
                gate_result=subprocess.run([sys.executable,'-u','-m','decision.recurrence_ablation_validation_iofix','--output',str(temp/'gate'),
                    '--reference',payload['validation_dir'],'--k',str(cfg.n_choices)],stdout=stream,stderr=subprocess.STDOUT,
                    check=False,timeout=max(1,min(1200,deadline-time.monotonic())))
            finally:
                if (temp/'gate').exists():shutil.copytree(temp/'gate',gate_folder,ignore=shutil.ignore_patterns('cuda_build'))
        if gate_result.returncode:raise RuntimeError('Physical gate failed; all available gate artifacts preserved')"""
    return edited(raw,[
        ('from bridge.nmda_charge_capsule import batch_input','from bridge.recurrence_image_capsule import batch_input',1),
        ('behavioral.research.nmda_train_confirmation_plan','behavioral.research.recurrence_image_plan',2),
        ("BACKEND='two_gpu_NMDA_full_TRAIN_confirmation_v29'","BACKEND='two_gpu_true_recurrence_OFF_frozen_input_v30'",1),
        (old_gate,new_gate,1),
        ('from decision.nmda_charge import build_extended_network',
         'from decision.recurrence_ablation import build_recurrence_network as build_extended_network\n        from decision.standalone_argument_readback import run_verified_argument_transport',1),
        ("            br.device.run(run_args=model.run_args(RateSchedule(schedule),parameters),results_directory='current_results',with_output=False)",
         "            receipt=root/'argument_receipts'/(destination.relative_to(root).as_posix().replace('/','__')+'.json')\n            run_verified_argument_transport(br.device,model.run_args(RateSchedule(schedule),parameters),receipt_path=receipt,results_directory='current_results',with_output=False)",1),
        ("            raw=model.collect();save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit)",
         "            raw=model.collect();metadata=save_batch(destination,batch,raw,e,gain,valid,parameters,capsule,cfg,job,audit)\n            metadata['runtime_argument_receipt']=dict(relative_path=receipt.relative_to(root).as_posix(),sha256=sha(receipt))\n            write(destination/'batch.json',metadata)",1),
        ("'nmda_conductance_runtime_v29'","'true_recurrence_transmission_runtime_v30'",2),
    ])


def validation(root):
    raw=(Path(root)/'behavioral/research/nmda_charge_image_validation.py').read_text(encoding='utf-8')
    return edited(raw,[('behavioral.research.nmda_charge_image_gpu','behavioral.research.recurrence_image_gpu',1),
        ('behavioral.research.nmda_charge_image_plan','behavioral.research.recurrence_image_plan',1),
        ('validation_evidence/nmda_charge/','validation_evidence/recurrence/',1)])


def collector(root):
    raw=(Path(root)/'tools/collect_nmda_charge_images.py').read_text(encoding='utf-8')
    return edited(raw,[
        ('from bridge.nmda_charge_capsule import batch_input','from bridge.recurrence_image_capsule import batch_input',1),
        ('behavioral.research.nmda_charge_image_plan','behavioral.research.recurrence_image_plan',1),
        ('behavioral.research.nmda_charge_image_validation','behavioral.research.recurrence_image_validation',1),
        ('from tools.build_nmda_charge_image_jobs import bind,read,sha,DESIGN',
         'from tools.build_recurrence_image_jobs import bind,read,sha,DESIGN\nfrom tools.review_standalone_readback_v2 import verify_receipt',1),
        ("len(manifest['jobs'])==4,'Four registered task/factorial arms required'",
         "len(manifest['jobs'])==2,'Both registered same-input task arms required'",1),
        ("job['nmda_image_design']","job['recurrence_image_design']",1),
        ("job['nmda_CPU_reference']","job['recurrence_CPU_reference']",4),
        ("'nmda_area_control_full_neuron_gpu_v29'","'true_recurrence_ablation_full_neuron_gpu_v29'",1),
        ("                'All eight original/new physical CPU/CUDA cases required per device')",
         "                'All registered full-neuron recurrence CPU/CUDA cases required per device')\n            ref_prefix=code+job['recurrence_CPU_reference']['relative_directory']+'/'\n            old=inv.json(ref_prefix+'retained/report.json');fixture_spec=old['cases'][str(k)]['files']['fixture.npz']\n            with np.load(inv.get(ref_prefix+'retained/'+fixture_spec['path']),allow_pickle=False) as archive:fixture_rates=archive['rates'].copy()\n            for name,parameters in reference['parameter_cases'].items():\n                verify_receipt(inv,'human_outputs/'+worker['gate_path']+'/'+name+'_arguments.json',parameters,fixture_rates)",1),
        ("            require(meta['model_sha256']==capsule.cases[batch['setting']['evidence_case']]['mapping_sha256'],'Actual selected output head changed')",
         "            require(meta['model_sha256']==capsule.cases[batch['setting']['evidence_case']]['mapping_sha256'],'Actual selected output head changed')\n            receipt=meta['runtime_argument_receipt'];receipt_path='human_outputs/'+receipt['relative_path']\n            require(sha(inv.get(receipt_path))==receipt['sha256'],'Actual parameter receipt changed')\n            verify_receipt(inv,receipt_path,[physical.to_dict()]*20,schedule)",1),
        ("point=plan['point'],","recurrence_off=True,",1),
        ("Wang_parameters_changed=plan['Wang_parameters_changed']","recurrent_transmission_changed=True",1),
        ("'verified_NMDA_area_fixed_image_factorial_R3_v29'","'verified_same_input_true_recurrence_OFF_image_R3_v30'",1),
    ])


def controller(root):
    raw=(Path(root)/'tools/monitor_nmda_charge_images.py').read_text(encoding='utf-8')
    return edited(raw,[('image_controller.json','recurrence_image_controller.json',1),
        ('image_controller_logs','recurrence_image_controller_logs',1),
        ('finite_NMDA_charge_image_controller_v29','finite_recurrence_image_controller_v30',1),
        ('tools/collect_nmda_charge_images.py','tools/collect_recurrence_images.py',1),
        ("status='image_bank_verified'","status='recurrence_image_bank_verified'",1)])


def materialize(root):
    root=Path(root)
    for name,fn in [('behavioral/research/recurrence_image_gpu.py',worker),
                    ('behavioral/research/recurrence_image_validation.py',validation),
                    ('tools/collect_recurrence_images.py',collector),
                    ('tools/monitor_recurrence_images.py',controller)]:
        target=root/name;value=fn(root)
        if target.exists():
            if target.read_bytes()!=value:raise ValueError('Preserve changed scientific source: '+name)
        else:target.write_bytes(value)


if __name__=='__main__':materialize(Path(__file__).resolve().parents[1])
