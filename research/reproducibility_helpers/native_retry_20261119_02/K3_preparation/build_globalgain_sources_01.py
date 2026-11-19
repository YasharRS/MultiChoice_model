"""Create a distinct, explicit one-scalar DATA-input study; never edit bound runs."""
from pathlib import Path
import hashlib
import json

R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
T=R/'tools'
P=Path(__file__).resolve().parent
PROPOSAL='27c24de6a00197175dbe1d212c25d242251dfa9ed07f88a1a457eca1cef57f90'


def replace(source, old, new, count=1):
    assert source.count(old)==count, (old, source.count(old), count)
    return source.replace(old,new)


def put(name, source):
    target=T/name
    compile(source,str(target),'exec')
    with target.open('x',encoding='utf8',newline='\n') as stream:stream.write(source)
    raw=target.read_bytes()
    return dict(path=str(target),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def main():
    receipts=[]
    s=(T/'shared_half_cowdog24p_native.py').read_text(encoding='utf8').replace('cowdog24p','globalgain')
    s=replace(s,"PROPOSAL_SHA256='10a3f7ea9d960e37a8b7d21b0996dc182300f01ab76b635d8bd328bd8a8d74e5'",f"PROPOSAL_SHA256='{PROPOSAL}'")
    s=replace(s,"MODE='exploratory_fixed_half_head_CowDog_identification_tau24_registered_floats_R1'",
        "MODE='exploratory_fixed_half_head_global_sensory_gain_tau24_R1'")
    s=replace(s,"'correction_proposal_sha256','registered_gain_registry_sha256'}",
        "'correction_proposal_sha256','registered_gain_registry_sha256','global_sensory_gain_by_role'}")
    s=replace(s,"return dict(reference=gain_spec([0.,.05],3),candidate=gain_spec([-.01,.06],3))",
        "return dict(reference=gain_spec([0.,.05],3),candidate=gain_spec([0.,.05],3))\n\ndef global_gains():\n    return dict(reference=1.0,candidate=0.5)")
    s=replace(s,"    for value in request['class_gain_spec_by_role'].values():validate_gain_spec(value,3)",
        "    require(request['global_sensory_gain_by_role']==global_gains()\n"
        "        and all(type(v) is float for v in request['global_sensory_gain_by_role'].values()),\n"
        "        'Exactly registered finite float DATA gains1.0/.5 required')\n"
        "    for value in request['class_gain_spec_by_role'].values():validate_gain_spec(value,3)")
    s=replace(s,"single registered Cow/Dog identification point","single registered lower-dose global-gain point")
    s=replace(s,"    return inputs.candidate[index] if mode=='data' else row",
        "    return scaled_input_evidence(inputs.candidate[index],inputs.request,role) if mode=='data' else row\n\n"
        "def scaled_input_evidence(evidence,request,role):\n"
        "    validate_request(request);validate_role(role)\n"
        "    value=np.asarray(evidence)\n"
        "    require(value.dtype==np.float64 and value.shape in ((30,3),(540,30,3))\n"
        "        and np.isfinite(value).all() and np.all(value>=0.),'Frozen finite K3 evidence required')\n"
        "    factor=request['global_sensory_gain_by_role'][role]\n"
        "    return value if factor==1.0 else value*factor")
    s=replace(s,"role=role,mode=mode,native_parameters=request['parameters_by_role'][role],class_gain_spec=request['class_gain_spec_by_role'][role]))",
        "role=role,mode=mode,native_parameters=request['parameters_by_role'][role],class_gain_spec=request['class_gain_spec_by_role'][role],\n"
        "        global_sensory_gain=request['global_sensory_gain_by_role'][role] if mode=='data' else 1.0))")
    s=replace(s,"        input_role='nominal_technical_fixture' if mode=='control' else 'fixed_half_globalgain_'+role+'_DATA',",
        "        input_role='nominal_technical_fixture' if mode=='control' else 'fixed_half_globalgain_'+role+'_DATA',\n"
        "        registered_global_sensory_gain=request['global_sensory_gain_by_role'][role],\n"
        "        global_sensory_gain_applied=request['global_sensory_gain_by_role'][role] if mode=='data' else 1.0,\n"
        "        global_sensory_gain_scope='DATA_only_before_unchanged_relative_class_scaling',")
    s=s.replace('Explicit per-role class strengths on the unqualified half-head at tauE24.',
        'Explicit global DATA gain on the unqualified half-head at fixed tauE24.')
    s=s.replace('Actual DATA strengths are the declared class_gain_spec_by_role.',
        'DATA rates use declared global_sensory_gain_by_role, then unchanged relative class gains.')
    receipts.append(put('shared_half_globalgain_native.py',s))

    s=(T/'shared_half_cowdog24p_fixture.py').read_text(encoding='utf8')
    receipts.append(put('shared_half_globalgain_fixture.py',s))
    s=(T/'shared_half_cowdog24p_hosted_entry.py').read_text(encoding='utf8').replace('cowdog24p','globalgain')
    s=s.replace('Measure one registered per-role shared-strength correction on the tau24 half-head.',
        'Measure one explicit global DATA-gain intervention on the unchanged tau24 half-head.')
    receipts.append(put('shared_half_globalgain_hosted_entry.py',s))

    s=(T/'prepare_shared_half_cowdog24p.py').read_text(encoding='utf8').replace('cowdog24p','globalgain')
    s=s.replace('exploratory_fixed_half_head_CowDog_identification_tau24_registered_floats_R1',
        'exploratory_fixed_half_head_global_sensory_gain_tau24_R1')
    s=replace(s,"'    request.update(class_gain_spec_by_role=worker.class_gain_specs(),\\n'",
        "'    request.update(class_gain_spec_by_role=worker.class_gain_specs(),global_sensory_gain_by_role=worker.global_gains(),\\n'")
    s=replace(s,"    actual=native.class_gain_specs()['candidate'];registered=np.asarray(proposal['candidate_log_gains'])",
        "    assert proposal['global_sensory_gain_by_role']==native.global_gains() and study['global_sensory_gain_by_role']==native.global_gains()\n"
        "    actual=native.class_gain_specs()['candidate'];registered=np.asarray(proposal['candidate_log_gains'])")
    s=replace(s,'        canonical_base_evidence_unchanged=True,actual_parameters_by_role=',
        '        canonical_base_evidence_unchanged=True,effective_DATA_dose_halved_for_candidate=True,actual_global_sensory_gain_by_role=native.global_gains(),actual_parameters_by_role=')
    s=s.replace('Prepare one registered shared class-strength test on the tau24 research head.',
        'Prepare one registered lower-dose global-input test on the tau24 research head.')
    receipts.append(put('prepare_shared_half_globalgain.py',s))

    s=(T/'collect_shared_half_cowdog24p.py').read_text(encoding='utf8').replace('cowdog24p','globalgain')
    s=replace(s,"    namespace=dict(vars(raw_core),arm_identities=arm)",
        "    source=replace(source,'expected=inputs[\\\"candidate_evidence\\\"]',\n"
        "        'expected=native.scaled_input_evidence(inputs[\\\"candidate_evidence\\\"],request,role)')\n"
        "    namespace=dict(vars(raw_core),arm_identities=arm)")
    marker="        adapted[name]=source;exec(compile(source,__file__+':'+name,'exec'),ns)"
    replacement=("        if name=='collect':\n"
        "            source=replace(source,'class_gain_spec=ctx[\\\"request\\\"][\\\"class_gain_spec_by_role\\\"][role],',\n"
        "                'class_gain_spec=ctx[\\\"request\\\"][\\\"class_gain_spec_by_role\\\"][role],global_sensory_gain=ctx[\\\"request\\\"][\\\"global_sensory_gain_by_role\\\"][role],')\n"
        +marker)
    s=replace(s,marker,replacement)
    s=replace(s,'        canonical_base_input_identity_is_not_full_effective_model_identity=True,',
        '        canonical_base_input_identity_is_not_full_effective_model_identity=True,actual_global_sensory_gains=native.global_gains(),effective_DATA_dose_explicitly_changed=True,')
    s=s.replace('Strict raw collector for declared per-role class strengths at fixed tau24.',
        'Strict raw collector for explicitly changed global DATA strength at fixed tau24.')
    receipts.append(put('collect_shared_half_globalgain.py',s))
    target=P/'source_preparation_01.json'
    with target.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(dict(schema='one_global_gain_source_preparation_v1',sources=receipts,
            original_bound_sources_unchanged=True,no_submission=True,accepted=False),stream,indent=2);stream.write('\n')
    print(json.dumps(dict(sources=receipts)))


if __name__=='__main__':main()
