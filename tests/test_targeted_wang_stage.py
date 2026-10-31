import ast,base64,zlib,json
from tools.prepare_targeted_wang_stage import candidates,replace_job


def test_intrinsic_contrasts_change_real_parameters_and_keep_input_and_other_dynamics_fixed():
    rows=candidates('frozen');reference=rows[0]['circuit']
    assert len(rows)==5 and all(r['gain']==8 and r['contrast']==1 and r['window_ms']==1000 for r in rows)
    assert rows[1]['circuit']['w_plus']==1.5 and rows[2]['circuit']['inhibition_scale']==1.1 and rows[3]['circuit']['tau_nmda_ms']==125
    assert all(r['circuit']['background_scale']==reference['background_scale'] and r['circuit']['selective_recurrence_scale']==reference['selective_recurrence_scale'] and r['circuit']['excitatory_tau_ms']==reference['excitatory_tau_ms'] for r in rows)
    assert rows[4]['circuit']['w_plus']==1.5 and rows[4]['circuit']['inhibition_scale']==1.1 and rows[4]['circuit']['tau_nmda_ms']==125


def test_notebook_job_rebinding_preserves_bootstrap_and_worker_code():
    source='import json,zlib,base64\nJOB={}\nmarker="immutable source"\n'
    result=replace_job(source,{'native_plan':{'batches':[1,2,3]}});scope={};exec(result,scope)
    assert scope['JOB']=={'native_plan':{'batches':[1,2,3]}} and scope['marker']=='immutable source'
    assert ast.dump(ast.parse(result).body[-1])==ast.dump(ast.parse(source).body[-1])
