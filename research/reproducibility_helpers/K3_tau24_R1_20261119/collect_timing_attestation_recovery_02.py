"""One attestation-path repair, preserving every numerical/physical gate."""
import argparse,hashlib,inspect,json,sys
from pathlib import Path
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
sys.path.insert(0,str(R))
from tools import collect_fixed_half_head_timing as original

def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def read(p):return json.loads(Path(p).read_bytes())
def collector(half):
    plan=B/'output/filtered_wang_fit_20261118_01/K3_half_tau24_finalization_plan_01.json'
    assert pin(plan)['sha256']=='df2aa8165494a0a2634b69909f605470c3a0c41ed90bd652c3cb1ea62cd001ec'
    frozen=next(p for p in read(plan)['bindings'] if Path(p['path']).resolve()==Path(original.__file__).resolve())
    assert pin(original.__file__)==frozen
    ns,sources,raw_source=original.collector(half)
    old='attestation_path=Path(deployment).with_name("official_start_attestation.json")'
    new='attestation_path=Path(deployment).with_name("official_runtime_attestation_02.json")'
    source=sources['intake'];assert source.count(old)==1
    source=source.replace(old,new,1);sources['intake']=source
    exec(compile(source,__file__+':unchanged_intake_new_official_receipt','exec'),ns)
    checked_intake=ns['intake']
    def intake(base_repo,deployment):
        context=checked_intake(base_repo,deployment)
        proof=read(context['attestation']['path'])
        assert proof['official_exact_server_metadata_fetched'] is True and proof['enable_tpu'] is False
        assert pin(Path(deployment).with_name('official_start_attestation.json'))==proof['original_attestation_preserved']
        return context
    ns['intake']=intake
    return ns,sources,raw_source

def collect(base_repo,deployment,inventory,output,half_support):
    source=inspect.getsource(original.collect)
    namespace=dict(vars(original),collector=collector,__file__=__file__)
    exec(compile(source,__file__+':unchanged_collect','exec'),namespace)
    return namespace['collect'](base_repo,deployment,inventory,output,half_support)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base-repo','deployment','inventory','output','half-support'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();print(json.dumps(collect(a.base_repo,a.deployment,a.inventory,a.output,a.half_support)))
