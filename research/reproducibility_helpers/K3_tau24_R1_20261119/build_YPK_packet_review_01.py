"""Retarget the unchanged concrete-packet reviewer to the requested owner."""
import hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent
B=P.parents[1]
I=B/'output/filtered_wang_fit_20261118_01_independent'
receipt=json.loads((P/'YPK_hedge_preparation_receipt_01.json').read_bytes())
dep=Path(receipt['result']['deployment']['path'])
old=I/'review_K3_half_timing_migration_packet_01.py'
source=old.read_text(encoding='utf8')
source=source.replace('K3_half_tau24_R1_hmohammadi03_01/hmohammadi03/t11-half-time-4050badac219','K3_half_tau24_R1_YPK_01/yasharkhiabanian/'+dep.parent.name)
source=source.replace('hmohammadi03/t11-half-time-4050badac219','yasharkhiabanian/'+dep.parent.name)
source=source.replace('hmohammadi03/t11-wang-v50-ea1d9ea97b32','yasharkhiabanian/t11-wang-v50-ea1d9ea97b32')
source=source.replace('K3_half_timing_migration_packet_review_01.json','K3_half_timing_YPK_packet_review_01.json')
before="    assert study['execution_migration']['backup_profile_compute_authorized'] is True\n"
assert source.count(before)==1
source=source.replace(before,"    auth=checked(study['execution_hedge']['authorization'])\n    assert auth['exact_account']=='yasharkhiabanian' and auth['permitted_additional_submissions']==1 and auth['predecessor_cancel_required'] is False\n")
start=source.index('    result.update(migration_preparation_only=True')
end=source.index("    with out.open('x'",start)
source=source[:start]+"    result.update(hedge_preparation_only=True,source_and_evidence_byte_equal_to_initial_packet=True,only_changed_overlay_files=differences,\n        user_authorized_same_seed_queue_hedge=study['execution_hedge']['authorization'],predecessor_cancel_required=False,\n        pending_fresh_source_readback=True,live_submission_not_admitted=True,duplicate_seed_outputs_are_not_independent_repetitions=True)\n"+source[end:]
dest=I/'review_K3_half_timing_YPK_packet_01.py'
with dest.open('x',encoding='utf8',newline='\n') as f:f.write(source)
compile(source,str(dest),'exec')
print(json.dumps(dict(source=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),deployment=str(dep))))
