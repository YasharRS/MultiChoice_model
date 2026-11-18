"""Keep the full packet audit; declare the new actual class-strength semantics."""
from pathlib import Path
import hashlib,json
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
def main():
    source=(I/'review_K3_half_timing_packet_01.py').read_text(encoding='utf8')
    changes=[
        ('K3_half_tau24_R1_01/arminarabi/t11-half-time-3506f7696cec','K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b'),
        ('arminarabi/t11-half-time-3506f7696cec','yasharkhiabanian/t11-gain24-7f6d2b8da15b'),
        ('arminarabi/t11-wang-v50-ea1d9ea97b32','yasharkhiabanian/t11-wang-v50-ea1d9ea97b32'),
        ('collect_fixed_half_head_timing as collected','collect_shared_half_gain24 as collected'),
        ('fixed_half_head_timing_native as native','shared_half_gain24_native as native'),
        ('fixed_half_head_timing_fixture as fixture','shared_half_gain24_fixture as fixture'),
        ('K3_half_timing_packet_review_01.json','K3_gain24_packet_review_01.json'),
        ('collected.original.rank_one_uploaded_overlay','collected.previous.original.rank_one_uploaded_overlay'),
        ('namespace,sources,raw_source=collected.collector(half)','namespace,sources,raw_source,arm_source=collected.collector(half)'),
        ("assert {k for k in a if a[k]!=b[k]}=={'excitatory_tau_ms'} and (a['excitatory_tau_ms'],b['excitatory_tau_ms'])==(20.,24.)",
         "assert a==b==native.parameters_by_role()['reference'] and a['excitatory_tau_ms']==24.\n        assert request['class_gain_spec_by_role']==native.class_gain_specs()\n        prior_tau24=checked(study['parent_tau24_independent_review']);assert prior_tau24['status']=='passed' and not prior_tau24['accepted']\n        assert request['parent_tau24_review_sha256']==study['parent_tau24_independent_review']['sha256']"),
        ("request['parameters_by_role'][role],request['input_identity']['class_gain_spec'])",
         "request['parameters_by_role'][role],request['class_gain_spec_by_role'][role])"),
        ("schema='fixed_half_K3_timing_concrete_packet_review_v1'","schema='fixed_half_K3_gain24_concrete_packet_review_v1'"),
        ("same_half_DATA_for_both_arms=True,exact_only_physics_change={'excitatory_tau_ms':[20.,24.]},",
         "same_canonical_half_DATA_for_both_arms=True,physical_parameters_unchanged_at_tau24=True,actual_effective_class_gain_spec_by_role=request['class_gain_spec_by_role'],\n        actual_input_weights_changed_and_explicit=True,base_identity_is_not_full_effective_model_identity=True,"),
        ("generated_raw_core_sha256=hashlib.sha256(raw_source.encode()).hexdigest(),",
         "generated_raw_core_sha256=hashlib.sha256(raw_source.encode()).hexdigest(),generated_arm_identity_sha256=hashlib.sha256(arm_source.encode()).hexdigest(),")]
    for old,new in changes:
        assert old in source,old;source=source.replace(old,new)
    marker="        proto=request['input_identity']['native_protocol']\n"
    addition="""        from tools.filtered_wang_native import scale_data_evidence
        weights=np.diff(np.rint(np.linspace(500,10500,31)))/np.diff(np.rint(np.linspace(500,5500,31)))
        for role in ('reference','candidate'):
            spec=request['class_gain_spec_by_role'][role]
            scaled=scale_data_evidence(evidence,spec)
            assert np.array_equal(scaled,evidence*np.asarray(spec['multipliers']))
            assert np.array_equal(scale_data_evidence(np.zeros((30,3)),spec),np.zeros((30,3)))
            assert np.isfinite(scaled).all() and scaled.min()>=0 and abs(sum(spec['class_log_gains']))<1e-12
            assert (scaled*request['input_identity']['gain_hz']*weights[None,:,None]).max()*.0001<1.
        assert 'request["class_gain_spec_by_role"][role]' in raw_source and 'request["class_gain_spec_by_role"][role]' in arm_source
"""
    assert source.count(marker)==1;source=source.replace(marker,addition+marker,1)
    path=I/'review_K3_gain24_packet_01.py'
    with path.open('x',encoding='utf8',newline='\n') as f:f.write(source)
    compile(source,str(path),'exec');print(json.dumps(dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
if __name__=='__main__':main()
