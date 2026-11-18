"""Fresh exact watcher: sparse status-only queue polls, full published backups."""
import argparse,hashlib,importlib.util,inspect,json
from pathlib import Path
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
P=Path(__file__).resolve().parent

def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def load(name,path,expected):
    assert pin(path)['sha256']==expected,'Pinned observer source changed'
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def build():
    original=load('_pinned_original_fresh_timing_watch',R/'tools/watch_fixed_half_head_timing.py','ac598920bf9f70137ae1cf7d361e233db48e73c0662f50c9f23122e0140011c6')
    sparse=load('_pinned_sparse_timing_status',P/'resume_timing_observer_queue_aware_02.py','11f7b5456e1f512f30578271bbe35c58b215414b7056bd71d3466829dfd70e14')
    source=inspect.getsource(original.observe_until_terminal)
    old='                watch = deploy.observe(deployment)';assert source.count(old)==1
    source=source.replace(old,'                watch = queue_observe(deploy,deployment)',1)
    old='            time.sleep(60)\n        state.update(status="operational_wait_ended"';assert source.count(old)==1
    source=source.replace(old,'            time.sleep(180 if watch["status"]=="QUEUED" else 60)\n        state.update(status="operational_wait_ended"',1)
    namespace=dict(vars(original),__file__=__file__,queue_observe=sparse.queue_aware_observe)
    exec(compile(source,__file__+':exact_original_with_sparse_queue','exec'),namespace)
    return namespace['observe_until_terminal'],source
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--deployment',type=Path);p.add_argument('--output',type=Path);p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    fn,source=build()
    if a.validate_only:print(json.dumps(dict(status='compiled_no_API_no_observer_started',generated_sha256=hashlib.sha256(source.encode()).hexdigest(),source=pin(__file__))));return
    assert a.deployment is not None and a.output is not None
    fn(a.deployment,a.output)
if __name__=='__main__':main()
