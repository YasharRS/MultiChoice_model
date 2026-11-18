"""Adapt the reviewed raw/scalar audit to the declared shared-gain intervention."""
import hashlib,json
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def replace(source,old,new,count=1):
    assert source.count(old)==count,(old,source.count(old));return source.replace(old,new)
def main():
    previous=I/'review_actual_K3_half_tau24_R1_02.py';source=previous.read_text()
    changes=[
      ("FINAL=O/'K3_half_tau24_collector_recovery_02'","FINAL=O/'K3_gain24_collector_recovery_01'",1),
      ("completion['native_bank']","completion['verified_bank']",2),
      ("'fixed_half_K3_timing_verified_native_bank_v1'","'fixed_half_K3_gain24_verified_native_bank_v1'",1),
      ('arminarabi/t11-half-time-3506f7696cec','yasharkhiabanian/t11-gain24-7f6d2b8da15b',1),
      ('574ca126651bc7b52e430cf87cfe6927dc8283ca00bd1fad15f9287ef738c57f','dc53e3b5b4b2cee7e1b4e56b3a8dbfa9d16723e9b0a0b8edf86d8b9b5bbad964',1),
      ("assert {k for k in params['reference'] if params['reference'][k]!=params['candidate'][k]}=={'excitatory_tau_ms'}",
       "assert params['reference']==params['candidate']",1),
      ("assert (params['reference']['excitatory_tau_ms'],params['candidate']['excitatory_tau_ms'])==(20.,24.)",
       "assert (params['reference']['excitatory_tau_ms'],params['candidate']['excitatory_tau_ms'])==(24.,24.)\n            from tools.shared_half_gain24_native import class_gain_specs\n            assert sealed['request']['class_gain_spec_by_role']==class_gain_specs()",1),
      ('ns,_,_=collected.collector(half)','ns,_,_,_=collected.collector(half)',1),
      ("ctx['preparation']['study'])['parent_R3_independent_review']","ctx['preparation']['study'])['parent_tau24_independent_review']",1),
      ("            comparisons={}\n","            tau20=helper.manual_score(target,refs['half_tau20']['rows'],OFFSET)\n            helper.compare_score(tau20,checked(bank['archived_half_tau20_R0_score']))\n            comparisons={}\n",1),
      ('archived_original_neutral_R0=point_comparison(actual[role],neutral))',
       'archived_original_neutral_R0=point_comparison(actual[role],neutral),\n                    same_half_tau20_R0=point_comparison(actual[role],tau20))',1),
      ('independent_actual_K3_tau20_tau24_R1_review_v1','independent_actual_K3_gain24_shared_strength_R1_review_v1',1),
      ('physical_parameters_by_role=params,reference=working,candidate=candidate,original_neutral_R0=neutral,comparisons=cp,',
       "physical_parameters_by_role=params,class_gain_specs_by_role=sealed['request']['class_gain_spec_by_role'],reference=working,candidate=candidate,original_neutral_R0=neutral,same_half_tau20_R0=tau20,comparisons=cp,",1),
    ]
    for old,new,count in changes:source=replace(source,old,new,count)
    source=source.replace('Independent raw/scalar review of the completed 20/24ms native intervention.',
                          'Independent raw/scalar review of the fixed-tau24 shared-strength intervention.')
    path=I/'review_actual_K3_gain24_R1_01.py';compile(source,str(path),'exec')
    with path.open('x',encoding='utf8',newline='\n') as f:f.write(source)
    oldreport=read(O/'K3_half_tau24_independent_review_02/report.json');oldreg=read(oldreport['registration']['path'])
    completed=O/'K3_gain24_collector_recovery_01/report.json';bank=read(read(completed)['verified_bank']['path'])
    reg=dict(schema='K3_gain24_independent_native_R1_review_registration_v1',source=pin(path),
        launcher=pin(I/'run_registered_readonly_diagnostic_01.py'),lifecycle=oldreg['lifecycle'],
        pins=[pin(completed),pin(read(completed)['verified_bank']['path']),pin(I/'collect_K3_gain24_bootstrap_recovery_01.py'),
              oldreg['scalar_helper'],oldreg['half_support'],bank['deployment'],bank['inventory']],
        collector_recovery=pin(I/'collect_K3_gain24_bootstrap_recovery_01.py'),scalar_helper=oldreg['scalar_helper'],
        half_support=oldreg['half_support'],approved_repo=oldreg['approved_repo'],
        output=str(O/'K3_gain24_independent_review_01'),coordination_root=oldreg['coordination_root'],
        numerical_python=oldreg['numerical_python'],local_readonly_diagnostic_only=True,
        no_new_parameter_or_mapping_selection=True,worker_acquires_numerical_slot=True,
        maximum_global_single_thread_workers=2,threads_per_worker=1,worker_watchdog_seconds=180,accepted=False,
        reused_independent_reviewer_source=pin(previous),required_reference_comparisons=3)
    regpath=P/'independent_review_registration_01.json'
    with regpath.open('x',encoding='utf8',newline='\n') as f:json.dump(reg,f,indent=2);f.write('\n')
    print(json.dumps(dict(source=pin(path),registration=pin(regpath))))
if __name__=='__main__':main()
