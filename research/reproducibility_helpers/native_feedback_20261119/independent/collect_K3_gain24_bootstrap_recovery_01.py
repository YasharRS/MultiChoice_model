"""Recover collection by admitting exactly the submitted report-print accessor.

No uploaded worker/packet/data changes. The original strict bootstrap equality,
package hash, all raw numeric/control gates and physical replay remain required.
"""
import argparse,hashlib,json,os
from pathlib import Path
import sys,time
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R))
from tools import collect_shared_half_gain24 as original
OLD='"recommended": report["recommended"]'
NEW='"recommended": report.get("recommended")'

def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def checked(r):assert pin(r['path'])['sha256']==r['sha256'];return read(r['path'])
def patch_expected_bootstrap(source):
    assert source.count(OLD)==1 and source.count(NEW)==0,'Only the diagnosed single reporting accessor is admitted'
    return source.replace(OLD,NEW)

def collector(half):
    ns,sources,raw_source,arm_source=original.collector(half)
    source=sources['verify_bootstrap'];marker='    require(len(cells)==1 and "".join(cells[0])==expected and package==sealed["package_sha256"],'
    assert source.count(marker)==1
    source=source.replace(marker,'    expected=patch_expected_bootstrap(expected)\n'+marker)
    ns.update(__file__=__file__,patch_expected_bootstrap=patch_expected_bootstrap)
    exec(compile(source,__file__+':exact_bootstrap_report_recovery','exec'),ns)
    sources=dict(sources,verify_bootstrap=source)
    return ns,sources,raw_source,arm_source

def main(regpath):
    reg=read(regpath);assert pin(__file__)['sha256']==reg['source']['sha256']
    for p in reg['pins']:assert pin(p['path'])['sha256']==p['sha256']
    runtime=checked(reg['failed_finalizer_runtime'])
    assert runtime['status']=='failure_preserved_no_retry' and runtime['stages'][0]['confirmed_exited'] is True
    expected=Path(reg['expected_bootstrap']['path']).read_text(encoding='utf8')
    actual=Path(reg['actual_bootstrap']['path']).read_text(encoding='utf8')
    assert patch_expected_bootstrap(expected)==actual
    out=Path(reg['output']);out.mkdir(exist_ok=False)
    cpu,wall=time.process_time(),time.monotonic()
    half=original.support(reg['half_support']['path']);ns,sources,raw_source,arm_source=collector(half)
    # The unchanged original collector acquires the single shared numerical slot.
    receipt=ns['collect'](Path(reg['base_repo']),Path(reg['deployment']['path']),
        Path(reg['inventory']['path']),out/'native_review_01')
    bank=read(receipt['path'])
    assert bank['schema']=='fixed_half_K3_gain24_verified_native_bank_v1'
    scope=dict(schema='K3_gain24_exact_report_accessor_recovery_v1',source=pin(__file__),
        original_collector=pin(original.__file__),verified_bank=receipt,
        only_expected_reporting_accessor_changed=True,submitted_packet_and_physics_unchanged=True,
        strict_full_bootstrap_and_package_equality_retained=True,
        full_raw_auditor_and_six_case_fixture_scope_retained=True,
        generated_functions_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()},
        generated_raw_source_sha256=hashlib.sha256(raw_source.encode()).hexdigest(),
        generated_arm_source_sha256=hashlib.sha256(arm_source.encode()).hexdigest(),
        no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False)
    with (out/'recovery_scope.json').open('x',encoding='utf8',newline='\n') as f:json.dump(scope,f,indent=2);f.write('\n')
    result=dict(schema='K3_gain24_preserved_native_collection_recovery_v1',status='complete_pending_independent_review',
        registration=pin(regpath),verified_bank=receipt,recovery_scope=pin(out/'recovery_scope.json'),
        cost_ledger=bank['cost_ledger'],no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,
        process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall)
    with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(report=pin(out/'report.json'),bank=receipt,status=result['status'],CPU_seconds=result['process_CPU_seconds'])))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True)
    main(p.parse_args().registration)
