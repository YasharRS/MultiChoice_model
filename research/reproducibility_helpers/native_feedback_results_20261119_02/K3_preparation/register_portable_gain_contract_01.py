"""Certify the demonstrated one-ULP issue and preserve exact registered gains."""
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path
import struct
import time

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O = B/'output/filtered_wang_fit_20261118_01'
P = Path(__file__).resolve().parent

def pin(path):
    raw=Path(path).read_bytes()
    return dict(path=str(Path(path).resolve()),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))

def read(path):
    return json.loads(Path(path).read_bytes())

def put(path,value):
    with Path(path).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    return pin(path)

def bits(value):
    return int.from_bytes(struct.pack('>d',value),'big')

def main():
    cpu,wall=time.process_time(),time.monotonic()
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,R.parent/'work/native_intrinsic_observer_coordination'):
        directory=P/'exact_environment_diagnostic_01'
        resolution=read(directory/'canonical_resolution_01.json')
        inventory_path=directory/'artifact_inventory/k3-gain-contract-metadata-diagnostic.json'
        inventory=read(inventory_path)
        assert inventory['backup_complete'] and inventory['session_status']=='COMPLETE' and inventory['ref']==resolution['actual_ref']
        for item in inventory['files']:
            receipt=pin(item['local_path'])
            assert receipt['sha256']==item['sha256'] and receipt['bytes']==item['size_bytes']
        items=[item for item in inventory['files'] if item['name']=='wang_fit/contract_diagnostic.json']
        assert len(items)==1
        diagnostic=read(items[0]['local_path'])
        assert diagnostic['numpy_version']=='2.1.3' and diagnostic['checks']['gains'] is False
        assert all(value for key,value in diagnostic['checks'].items() if key!='gains')
        assert diagnostic['parameter_differences']==[] and diagnostic['new_native_DATA_paths']==0
        differences=diagnostic['gain_differences']
        assert len(differences)==1 and differences[0]['path']=='/candidate/multipliers/0'
        change=differences[0]
        assert abs(bits(change['registered'])-bits(change['recomputed']))==1
        D=Path(read(P/'preparation_receipt_01.json')['result']['deployment']['path'])
        failed=read(D)
        specs=failed['request']['class_gain_spec_by_role']
        assert specs['candidate']['multipliers'][0]==change['registered']
        from tools.filtered_wang_native import zero_gain_spec
        constants=[zero_gain_spec(3),specs['reference'],specs['candidate']]
        certificates=[]
        with localcontext() as context:
            context.prec=80
            for number,spec in enumerate(constants):
                for column,(log_gain,fixed) in enumerate(zip(spec['class_log_gains'],spec['multipliers'],strict=True)):
                    correctly_rounded=float(Decimal.from_float(log_gain).exp())
                    assert abs(bits(fixed)-bits(correctly_rounded))<=1
                    certificates.append(dict(spec=number,column=column,registered_hex=fixed.hex(),
                        correctly_rounded_exp_hex=correctly_rounded.hex(),ULP_difference=abs(bits(fixed)-bits(correctly_rounded))))
        registry=put(P/'registered_cowdog24_gains.json',dict(schema='bit_exact_registered_class_gains_v1',
            scientific_proposal=failed['request']['correction_proposal_sha256'],
            fixed_specs=constants,all_other_coordinates_use_original_gain_spec=True,
            registered_values_are_authoritative_not_platform_exp_recomputations=True))
        report=dict(schema='independently_demonstrated_CowDog24_one_ULP_contract_failure_v1',status='cause_verified',
            recorded_at=datetime.now(timezone.utc).isoformat(),source=pin(Path(__file__)),
            failed_deployment=pin(D),diagnostic_resolution=pin(directory/'canonical_resolution_01.json'),
            diagnostic_inventory=pin(inventory_path),diagnostic=pin(items[0]['local_path']),
            exact_compound_validator_predicates=diagnostic['checks'],only_difference=change,ULP_difference=1,
            no_parameter_or_head_or_evidence_or_qualification_difference=True,
            all_failed_available_files_and_diagnostic_files_preserved=True,
            registry=registry,eighty_digit_decimal_exponential_certificates=certificates,
            repair='Return the exact registered dictionaries for these three fixed coordinate vectors. Keep strict dictionary/bit identity and original validation/ranges for all coordinates. Do not use a floating tolerance or change a physical multiplier.',
            existing_live_W0_sources_must_not_be_edited=True,new_registry_is_explicit_new_worker_namespace=True,
            native_simulation_paths=0,billed_GPU_wall_seconds=None,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
        receipt=put(P/'portable_gain_cause_review_01.json',report)
    print(json.dumps(dict(review=receipt,registry=registry,ULP_difference=1,physical_values_changed=False)))

if __name__=='__main__':
    main()
