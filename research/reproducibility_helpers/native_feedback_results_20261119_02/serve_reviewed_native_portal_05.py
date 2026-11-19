"""Retained-observer portal with independently verified terminal coverage."""
from copy import deepcopy
import argparse,hashlib,json
from pathlib import Path
from http.server import ThreadingHTTPServer
from tools.serve_native_observer_portal import refresh as live_refresh
from tools.kaggle_research_portal import PortalHandler,PortalState
from tools import kaggle_research_portal as portal_http
portal_http.ASSETS = set(portal_http.ASSETS) | {"k3_tau24_review.html","k3_tau24_R1_pooled.svg","k3_tau24_R1_by_class.svg"}

def read(p):return json.loads(Path(p).read_bytes())
def checked(p):
    data=Path(p['path']).read_bytes();assert hashlib.sha256(data).hexdigest()==p['sha256']
    return json.loads(data)
def refresh(baseline,configuration,gate):
    state=live_refresh(baseline,configuration,gate)
    for spec in configuration.get('independently_reviewed_terminal_jobs',[]):
        report=checked(spec['review']);bank=checked(report['verified_bank'])
        inventory=checked(bank['inventory']);deployment=checked(bank['deployment'])
        assert report['status']=='passed' and report['all_inventory_files_rehashed'] is True
        assert inventory['backup_complete'] and inventory['session_status']=='COMPLETE'
        assert inventory['ref']==deployment['job']['kernel_slug']==spec['ref'] and inventory['version_number']==1
        assert report['native_proof_counts']==dict(DATA=162,control=12)
        assert all(r['actual_paths']==1620 and r['repeat_ids']==[0,1,2] for r in report['records'])
        for account in state['accounts']:
            for row in account.get('jobs',[]):
                if row['ref']==spec['ref']:
                    assert row['status']=='COMPLETE'
                    row['batches']=dict(done=162,total=162,percent=100.,source='independent_terminal_raw_coverage_review')
                    row['stage']='540 images x 3 actual repeats per arm; independent audit passed; fit not accepted'
                    row['scientific_review']=dict(source=spec['review'],accepted=False,
                        dual_reference_qualified=report['bridge_dual_reference_qualified'])
    for spec in configuration.get('independently_reviewed_R1_jobs',[]):
        report=checked(spec['review']);bank=checked(report['verified_bank']);inventory=checked(bank['inventory']);deployment=checked(bank['deployment'])
        assert report['status']=='passed' and report['all_402_files_rehashed'] is True
        assert report['independent_proof_counts']==dict(DATA=72,control=4) and report['images']==720
        assert inventory['session_status']=='COMPLETE' and inventory['backup_complete'] and inventory['ref']==spec['ref']==deployment['job']['kernel_slug']
        for account in state['accounts']:
            for row in account.get('jobs',[]):
                if row['ref']==spec['ref']:
                    assert row['status']=='COMPLETE'
                    row['batches']=dict(done=72,total=72,percent=100.,source='independently_reviewed_terminal_coverage')
                    row['stage']='بررسی مستقل کامل؛ بهبود هزینه صفر؛ کنترل بایاس رد شد.'
                    row['scientific_review']=dict(source=spec['review'],accepted=False,J_reduction_percent=report['J_reduction_percent'],failed_guards=report['failed_guards'])
    for spec in configuration.get('independently_reviewed_timing_R1_jobs',[]):
        report=checked(spec['review']);bank=checked(report['verified_bank']);inventory=checked(bank['inventory']);deployment=checked(bank['deployment'])
        assert report['status']=='passed' and report['files_rehashed']==358 and report['DATA_paths']==1080
        assert report['full_raw_auditor_replayed_per_role'] and report['independent_reference_array_comparison']['array_comparisons']==351
        assert inventory['session_status']=='COMPLETE' and inventory['backup_complete'] and inventory['ref']==spec['ref']==deployment['job']['kernel_slug']
        failed=[key for key,value in report['comparisons']['paired_working_reference']['guard_deltas'].items() if value>1e-12]
        for account in state['accounts']:
            for row in account.get('jobs',[]):
                if row['ref']==spec['ref']:
                    assert row['status']=='COMPLETE'
                    row['batches']=dict(done=54,total=54,percent=100.,source='independent_full_native_R1_review')
                    row['stage']='بررسی مستقل: هزینه۷٫۹٪ کمتر؛ بایاس، تساوی و بی‌تصمیمی بدتر. ارتقا نیافت.'
                    row['scientific_review']=dict(source=spec['review'],accepted=False,J_reduction_percent=report['reduction_J_percent'],failed_guards=failed,actual_R1_only=True)
    for spec in configuration.get('independently_reviewed_gain24_R1_jobs', []):
        report=checked(spec['review']);bank=checked(report['verified_bank'])
        inventory=checked(bank['inventory']);deployment=checked(bank['deployment'])
        assert report['status']=='passed' and report['files_rehashed']==370
        assert report['images_per_arm']==540 and report['DATA_paths']==1080 and report['repeats']==[0]
        assert report['full_raw_auditor_replayed_per_role'] and report['independent_reference_array_comparison']['array_comparisons']==351
        assert inventory['session_status']=='COMPLETE' and inventory['backup_complete']
        assert inventory['ref']==spec['ref']==deployment['job']['kernel_slug'] and inventory['version_number']==1
        for account in state['accounts']:
            for row in account.get('jobs', []):
                if row['ref']==spec['ref']:
                    assert row['status']=='COMPLETE'
                    row['batches']=dict(done=54,total=54,percent=100.,source='independent_full_native_R1_coverage_review')
                    row['stage']='کامل و بررسی‌شده؛ هزینه۱۲٫۸٪ بدتر؛ ارتقا نیافت.'
                    row['scientific_review']=dict(review=spec['review'],accepted=False,
                        J_reduction_percent=report['reduction_J_percent'],
                        all_five_choice_guards_passed=False,actual_R1_only=True)
    return state

def main():
    p=argparse.ArgumentParser()
    for name in ('directory','baseline','cache','configuration','API-gate'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--port',type=int,default=8766);a=p.parse_args();baseline=read(a.baseline);config=read(a.configuration)
    refresh(baseline,config,a.API_gate) # Validate all proofs before binding the port.
    a.cache.parent.mkdir(parents=True,exist_ok=True)
    # Only the local UI feed is reloadable; every scientific record and exact
    # deployment is still checked against its declared immutable fingerprint.
    state=PortalState(lambda:refresh(read(a.baseline),read(a.configuration),a.API_gate),20,a.cache)
    with ThreadingHTTPServer(('127.0.0.1',a.port),PortalHandler) as server:
        server.static_root=a.directory.resolve();server.portal_state=state
        print('Local reviewed native portal http://127.0.0.1:8766/?view=live',flush=True)
        state.start()
        try:server.serve_forever()
        finally:state.close()
if __name__=='__main__':main()
