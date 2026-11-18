from pathlib import Path
import json,traceback
SOURCE=Path(__file__).with_name('preflight_next_R3_pair_02.py')
code=SOURCE.read_text(encoding='utf8')
needle="        state=deploy.kaggle.status_request(client,job,int(version))"
assert code.count(needle)==1
code=code.replace(needle,"""        try:
            state=deploy.kaggle.status_request(client,job,int(version))
        except Exception as error:
            status=deploy.kaggle.http_code(error)
            if status not in (403,404):
                raise
            unaddressable.append(dict(ref=ref,version=int(version),http_status=status,
                status='unknown_old_catalog_session',reason=deploy.kaggle.safe_message(str(error))))
            continue""",1)
needle="    expected={}"
assert code.count(needle)==1
code=code.replace(needle,"""    gpu_quota=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
    reserved_value=getattr(gpu_quota,'time_reserved',None)
    reserved_seconds=reserved_value.total_seconds() if reserved_value is not None else None
    result['official_occupancy']=dict(time_reserved_seconds=reserved_seconds,
        has_ever_run=getattr(gpu_quota,'has_ever_run',None),
        source='official_gpu_quota_statistics.time_reserved; old unavailable catalog sessions remain UNKNOWN')
    expected={}""",1)
code=code.replace("assert remaining>=a.quote, 'Measured conservative wall quote exceeds actual remaining quota'",
    "assert remaining>=a.quote+(reserved_seconds if reserved_seconds is not None else 0), 'Quote plus official reserved GPU time exceeds remaining quota'",1)
code=code.replace("reserved_seconds=0.","reserved_seconds=reserved_seconds, reservation_missing_was_not_asserted_zero=reserved_seconds is None",1)
code=code.replace('Every addressable listed owned run is terminal. Blank-ref entries remain unknown; this is not an all-account absence proof.',
    'Readable owned sessions are checked; forbidden/missing old catalog sessions and blank refs stay UNKNOWN. Exact new ref is absent, private input and remaining/reserved GPU quota are freshly verified. This is not global notebook absence.',1)
code=code.replace("schema='next_paired_R3_exact_operational_preflight_v1'","schema='new_compute_owner_focused_R1_operational_preflight_v1'",1)
try:
    exec(compile(code,str(Path(__file__).resolve())+'::old_catalog_status_unknown_not_terminal','exec'),globals())
except Exception as exc:
    failure=dict(schema='new_compute_owner_preflight_failure_v1',error_type=type(exc).__name__,
        http_status=getattr(getattr(exc,'response',None),'status_code',None),
        source_locations=[dict(file=Path(x.filename).name,line=x.lineno,function=x.name) for x in traceback.extract_tb(exc.__traceback__)],
        native_submissions=0,signed_urls_recorded=False)
    target=Path(__file__).with_name('new_compute_preflight_failure_'+__import__('datetime').datetime.now().strftime('%H%M%S%f')+'.json')
    target.write_text(json.dumps(failure,indent=2),encoding='utf8')
    print(json.dumps(dict(status='preflight_needs_review',receipt=str(target),http_status=failure['http_status'],error_type=type(exc).__name__)))
    raise SystemExit(2)
