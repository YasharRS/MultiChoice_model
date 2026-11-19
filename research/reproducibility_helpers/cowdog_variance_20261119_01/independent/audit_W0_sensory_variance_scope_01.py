"""Inventory actual model identities before considering a new noise parameter."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import subprocess
import sys
import time

GEOMETRY='b8e988eddd8499b63cf0e590e1e3c6041600888cffa4d97cc593ff9d6ae22244'
PROTOCOL='5acc69aa48f031a2f8601f5b62a827df1e32d609c15324c80e22a8ff8450b65f'


def pin(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def nodes(value, trail=''):
    if isinstance(value,dict):
        if all(k in value for k in ('sensory_event_scale','w_plus','nmda_conductance_scale')):
            yield trail,value
        for key,child in value.items():yield from nodes(child,trail+'/'+key)
    elif isinstance(value,list):
        for index,child in enumerate(value):yield from nodes(child,trail+'/'+str(index))


def run(regpath):
    reg=json.loads(regpath.read_bytes());assert pin(__file__)['sha256']==reg['source']['sha256']
    sys.path.insert(0,reg['repo'])
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    cpu,wall=time.process_time(),time.monotonic();destination=Path(reg['output']);assert not destination.exists()
    with numerical_slot(state_lock,Path(reg['coordination_root'])):
        command=['rg','--files',*reg['roots']]
        for pattern in ['*bank*.json','deployment.json','*request*.json','history.json','*registration*.json']:
            command += ['-g',pattern]
        found=subprocess.run(command,capture_output=True,check=True).stdout.decode('utf8').splitlines()
        receipts=[];contexts=[];excluded=[];nonunit=[];old_scope=[]
        for name in sorted(set(found)):
            path=Path(name)
            if any(part.startswith('test_') or 'mock' in part or 'synthetic' in part or '_test_tmp_' in part for part in path.parts):
                continue
            size=path.stat().st_size
            if size>4*1024*1024:
                excluded.append(dict(path=str(path),reason='metadata_over_4MiB',bytes=size));continue
            raw=path.read_bytes()
            if b'"sensory_event_scale"' not in raw:continue
            try:value=json.loads(raw)
            except (UnicodeDecodeError,ValueError):
                excluded.append(dict(path=str(path),reason='JSON_decode_failed'));continue
            parameters=list(nodes(value))
            if not parameters:continue
            receipt=dict(path=str(path.resolve()),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
            receipts.append(receipt)
            compatible=GEOMETRY.encode() in raw and PROTOCOL.encode() in raw
            unique={json.dumps(p,sort_keys=True,allow_nan=False) for _,p in parameters}
            record=dict(file=receipt,geometry_4000_and_500ms_protocol_tokens=compatible,
                parameter_dicts=len(parameters),unique_parameter_sets=len(unique),
                sensory_event_scales=sorted({p['sensory_event_scale'] for _,p in parameters}),
                submitted_version=value.get('submission',{}).get('version_number') if isinstance(value,dict) else None,
                native_controls_eligible=value.get('native_controls_eligible') if isinstance(value,dict) else None)
            if compatible:contexts.append(record)
            for trail,parameter in parameters:
                if parameter['sensory_event_scale']!=1:
                    item=dict(file=receipt,JSON_pointer=trail,parameters=parameter,
                        compatible_geometry_protocol_tokens=compatible)
                    (nonunit if compatible else old_scope).append(item)
        result=dict(schema='W0_4000_500ms_sensory_variance_cached_scope_audit_v1',status='passed',
            recorded_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),registration=pin(regpath),
            search_roots=reg['roots'],searched_filename_patterns=command[3+len(reg['roots']):],
            candidate_JSON_paths=len(set(found)),metadata_with_physical_parameter_vectors=len(receipts),
            exact_geometry_protocol_contexts=contexts,matching_nonunit_event_scale_nodes=nonunit,
            other_geometry_or_protocol_nonunit_nodes=old_scope,metadata_exclusions=excluded,
            inspected_file_receipts=receipts,prepared_or_predicted_nodes_are_not_native_measurements=True,
            token_scope_match_alone_does_not_prove_same_head_or_actual_execution=True,
            archive_recomputation_or_repetition_authorized_by_this_audit=False,
            proposed_model_not_run=True,no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
    destination.mkdir()
    with (destination/'report.json').open('x',encoding='utf8',newline='\n') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(metadata_with_vectors=len(receipts),matched_scope_contexts=len(contexts),
        matching_nonunit_nodes=len(nonunit),other_scope_nonunit_nodes=len(old_scope),CPU_seconds=result['process_CPU_seconds'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--registration',type=Path,required=True)
    run(parser.parse_args().registration)
