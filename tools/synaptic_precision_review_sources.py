"""Declared adaptations of the independent receipt, collector and finite monitor."""
import ast
from pathlib import Path


def edited(source,changes):
    result=source
    for old,new,count in changes:
        if result.count(old)!=count:raise ValueError('Retained independent review shape changed: '+old)
        result=result.replace(old,new)
    ast.parse(result)
    return result.encode('utf-8')


def receipt(root):
    raw=(Path(root)/'tools/review_standalone_readback_v2.py').read_text(encoding='utf-8')
    return edited(raw,[("'tau':lambda p:p['excitatory_tau_ms']/1000.,",
        "'tau':lambda p:p['inhibitory_tau_ms' if owner.startswith('wang_i') else 'excitatory_tau_ms']/1000.,\n            'fit_tau_ampa':lambda p:p['ampa_decay_ms']/1000.,\n            'fit_tau_gaba':lambda p:p['gaba_decay_ms']/1000.,\n            'fit_sensory_jump':lambda p:p['sensory_event_scale'],",1)])


def collector(root):
    raw=(Path(root)/'tools/collect_nmda_charge_nominal.py').read_text(encoding='utf-8')
    changes=[
        ('from tools.kaggle_parallel_vision import write_json',
         'from tools.kaggle_parallel_vision import write_json\nfrom tools.review_synaptic_precision_readback import verify_receipt',1),
        ('validation_evidence/nmda_charge','validation_evidence/synaptic_precision',3),
        ("'nmda_area_control_full_neuron_gpu_v29'","'synaptic_precision_full_neuron_gpu_v30'",1),
        ("                    or gate['parameter_cases']!=reference['parameter_cases']\n",'',1),
        ("job['nmda_area_points']","job['nominal_points']",2),
        ("            parity={}\n","            parity={};transport={}\n            fixture=arrays(inv.get(prefix+'validation_evidence/synaptic_precision/'+reference['cases'][str(k)]['files']['fixture.npz']['path']))\n",1),
        ("                parity[name]=compare_snapshots(left,right)",
         "                transport[name]=verify_receipt(inv,folder+'gate/'+name+'_arguments.json',reference['parameter_cases'][name],fixture['rates'])\n                parity[name]=compare_snapshots(left,right)",1),
        ("CPU_CUDA=parity))","CPU_CUDA=parity,actual_argument_readbacks=transport))",1),
        ("            for phase in ('sequential','parallel'):replays[gpu,phase]=arrays(inv.get(folder+phase+'.npz'))",
         "            native_rates=np.zeros((30000,20,k))\n            for slot in range(20):\n                native_rates[500:10500,slot,:]=40*(1.-.256/(k-1))\n                native_rates[500:10500,slot,slot%k]=40*(1.+.256)\n            for phase in ('sequential','parallel'):\n                replays[gpu,phase]=arrays(inv.get(folder+phase+'.npz'))\n                verify_receipt(inv,folder+phase+'_arguments.json',[reference['parameter_cases']['default'][0]]*20,native_rates)",1),
        ("                counts,clock=raw['pool_counts'],raw['time_ms']",
         "                wanted=expected_rates(meta['items'],k)[:,0,:]\n                divisor=meta['parameters']['sensory_event_scale']*meta['parameters']['ampa_decay_ms']/2.\n                physical=np.zeros((30000,20,k));physical[500:10500]=wanted/divisor\n                verify_receipt(inv,p+'arguments.json',[meta['parameters']]*20,physical)\n                counts,clock=raw['pool_counts'],raw['time_ms']",1),
        ("or not np.allclose(raw['stimulus_rates_hz'],expected_rates(meta['items'],k)[:,0,:],rtol=0,atol=1e-12)",
         "or not np.allclose(raw['reference_rates_hz'],wanted,rtol=0,atol=1e-12)\n                        or not np.allclose(raw['physical_rates_hz'],wanted/divisor,rtol=0,atol=1e-12)",1),
        ("'independently_verified_full_Wang_NMDA_charge_nominal_bank_v29'",
         "'independently_verified_full_Wang_synaptic_precision_nominal_bank_v30'",1),
    ]
    return edited(raw,changes)


def controller(root):
    raw=(Path(root)/'tools/monitor_nmda_charge_nominal.py').read_text(encoding='utf-8')
    return edited(raw,[('nominal_controller.json','synaptic_controller.json',1),
        ('nominal_controller_logs','synaptic_controller_logs',1),
        ('finite_NMDA_charge_nominal_controller_v29','finite_synaptic_precision_nominal_controller_v30',1),
        ('tools/collect_nmda_charge_nominal.py','tools/collect_synaptic_precision_nominal.py',1),
        ("status='nominal_bank_verified'","status='synaptic_nominal_bank_verified'",1)])


def materialize(root):
    root=Path(root)
    for name,fn in [('tools/review_synaptic_precision_readback.py',receipt),
                    ('tools/collect_synaptic_precision_nominal.py',collector),
                    ('tools/monitor_synaptic_precision_nominal.py',controller)]:
        target=root/name;value=fn(root)
        if target.exists():
            if target.read_bytes()!=value:raise ValueError('Preserve changed reviewer/controller')
        else:target.write_bytes(value)


if __name__=='__main__':materialize(Path(__file__).resolve().parents[1])
