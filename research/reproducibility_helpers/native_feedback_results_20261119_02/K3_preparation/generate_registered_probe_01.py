"""Declare one new input-identification axis; retain the negative prior run."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
O = B/'output/filtered_wang_fit_20261118_01'
P = Path(__file__).resolve().parent
OLD = B/'work/K3_gain24_native_preparation_01'

def pin(path):
    raw = Path(path).read_bytes()
    return dict(path=str(Path(path).resolve()), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

def read(path):
    return json.loads(Path(path).read_bytes())

def write(path, source):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        stream.write(source)

def replace(source, old, new, count=1):
    assert source.count(old) == count, (old, source.count(old))
    return source.replace(old, new)

def main():
    previous = read(O/'K3_gain24_independent_review_01/report.json')
    assert previous['status'] == 'passed' and previous['reduction_J_percent'] < 0
    assert not previous['both_dual_reference_R1_point_screens_passed']
    localization = read(O/'K3_gain24_change_localization_01/report.json')
    assert localization['changed_outcomes'] == 76
    proposal = dict(schema='one_K3_CowDog_shared_gain_identification_proposal_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),
        authority=pin(R/'research/FILTERED_NATIVE_MODEL_SCOPE_AUTHORIZATION_20261118.json'),
        negative_prior_review=pin(O/'K3_gain24_independent_review_01/report.json'),
        negative_prior_localization=pin(O/'K3_gain24_change_localization_01/report.json'),
        fixed_tau24_review=pin(O/'K3_half_tau24_independent_review_02/report.json'),
        rationale='The previous Cow/Horse-oriented perturbation shifted76 actual outcomes and reduced Dog responses. Measure one linearly independent Cow/Dog direction at the SAMEtauE24 center before estimating a two-dimensional input response. This is an identification point, not a measured descent direction or a repeated failed amplitude.',
        method='One prespecified relative-log perturbation: reference[0,.05,-.05] to canonicalcoordinates[-.01,.06], dependentlast=-sum. Same vector for every image, class-noise cell and ordered time bin.',
        reference_log_gains=[0., .05, -.05], candidate_log_gains=[-.01, .06, -sum([-.01, .06])],
        changed_coordinates='Cow decreases; Dog increases; Horse physical multiplier must be bit-identical before submission.',
        Horse_multiplier_bit_equality_required=True,
        earlier_direction_and_new_axis_not_collinear=True,
        parameters_by_role=previous['physical_parameters_by_role'],
        original_half_head_and_frozen_causal_RFF256_unchanged=True,
        class_order=['Cow','Dog','Horse'], total_neurons=3000, full_images_per_arm=540,
        actual_repeats=[0], masterseed=2026110201, DATA_paths=1080,
        current_half_head_remains_unqualified=True,
        current_tau24_point_already_failed_other_guards_and_is_not_a_final_model=True,
        score='Original subject-balanced max(normalized accuracyMAE, normalized meanDTMAE), fixed offset. No fitted decision probabilities or free DT regression.',
        guards=['accuracy_mae','choice_jsd','max_response_bias','tie_fraction','timeout_fraction'],
        comparisons=['Fresh same-half tau24 reference','Original neutral R0','Same-half tau20 R0'],
        actual_improvement_unknown=True, predicted_native_score=None, no_new_target_or_observer_fit=True,
        no_per_image_or_noise_weights_or_normalization=True, no_fabricated_decisions=True,
        prior_costs_and_failed_run_retained=previous['cost_ledger'],
        local_CPU_fixture_reuse='The complete six-case3000-neuron fixture source and all circuit parameter values are unchanged, including actualtau24/tau24; reuse the existing local receipt. Fresh CPU/CUDA/original raster/isolation/overlap gates remain mandatory on both remoteT4s.',
        scope='Same-cohort adaptive identification; no qualification or independent-population claim.',
        technical_retry=False, parameter_grid=False, remote_submissions=0, accepted=False)
    proposal_path = R/'research/K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json'
    write(proposal_path, json.dumps(proposal, indent=2)+'\n')
    proposal_sha = pin(proposal_path)['sha256']
    created = []
    for stem in ['shared_half_gain24_native', 'shared_half_gain24_hosted_entry', 'prepare_shared_half_gain24',
                 'collect_shared_half_gain24', 'watch_shared_half_gain24', 'finalize_shared_half_gain24']:
        old_path = R/'tools'/(stem+'.py')
        new_path = R/'tools'/(stem.replace('gain24','cowdog24')+'.py')
        source = old_path.read_text(encoding='utf8').replace('gain24','cowdog24')
        source = source.replace('exploratory_fixed_half_head_shared_gain_tau24_R1', 'exploratory_fixed_half_head_CowDog_identification_tau24_R1')
        if stem == 'shared_half_gain24_native':
            source = replace(source, "PROPOSAL_SHA256='de1d80ce1923d6ce7ab4b731ee26cb14318780d86c7234e516a24da595f6bba1'", "PROPOSAL_SHA256='"+proposal_sha+"'")
            source = replace(source, 'candidate=gain_spec([-.01855206194769258,.048552061947692585],3)', 'candidate=gain_spec([-.01,.06],3)')
            source = source.replace('single registered class-strength correction', 'single registered Cow/Dog identification point')
        if stem == 'collect_shared_half_gain24':
            marker = "    ns['references']=lambda ctx:references(old_references,ctx)"
            inserted = '''    bootstrap=adapted['verify_bootstrap']
    marker='    require(len(cells)==1 and "".join(cells[0])==expected and package==sealed["package_sha256"],'
    bootstrap=replace(bootstrap,marker,'    expected=patch_expected_bootstrap(expected)\\n'+marker)
    ns['patch_expected_bootstrap']=patch_expected_bootstrap
    exec(compile(bootstrap,__file__+':report_accessor_contract','exec'),ns)
    adapted['verify_bootstrap']=bootstrap
'''+marker
            source = replace(source, marker, inserted)
            anchor = '\n@contextmanager\ndef target_fixture_scope'
            definition = '''
def patch_expected_bootstrap(source):
    old='"recommended": report["recommended"]';new='"recommended": report.get("recommended")'
    assert source.count(old)==1 and source.count(new)==0
    return source.replace(old,new)

@contextmanager
def target_fixture_scope'''
            source = replace(source, anchor, '\n'+definition)
        compile(source, str(new_path), 'exec')
        write(new_path, source)
        created.append(dict(original=pin(old_path), created=pin(new_path)))
    fixture_old = R/'tools/shared_half_gain24_fixture.py'
    fixture_new = R/'tools/shared_half_cowdog24_fixture.py'
    with fixture_new.open('xb') as stream:
        stream.write(fixture_old.read_bytes())
    assert fixture_new.read_bytes() == fixture_old.read_bytes()
    created.append(dict(original=pin(fixture_old), created=pin(fixture_new), complete_fixture_source_byte_identical=True))
    tests = (OLD/'test_shared_half_gain24_01.py').read_text(encoding='utf8').replace('gain24','cowdog24')
    tests = tests.replace('K3_TAU24_SHARED_GAIN_PROPOSAL_20261119.json','K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json')
    tests += '''

class CowDogIdentificationChecks(unittest.TestCase):
    def test_Horse_actual_multiplier_is_unchanged(self):
        specs=n.class_gain_specs()
        self.assertEqual(specs['reference']['multipliers'][2],specs['candidate']['multipliers'][2])
        self.assertLess(specs['candidate']['multipliers'][0],specs['reference']['multipliers'][0])
        self.assertGreater(specs['candidate']['multipliers'][1],specs['reference']['multipliers'][1])
    def test_bootstrap_repair_accepts_only_the_documented_reporting_accessor(self):
        old='prefix "recommended": report["recommended"] suffix'
        self.assertEqual(c.patch_expected_bootstrap(old),'prefix "recommended": report.get("recommended") suffix')
        with self.assertRaises(AssertionError):c.patch_expected_bootstrap('unrelated bootstrap')
'''
    # Move unittest.main after the two new mutation checks.
    tests = tests.replace("if __name__=='__main__':unittest.main()\n", '')+"\nif __name__=='__main__':unittest.main()\n"
    write(P/'test_shared_half_cowdog24_01.py', tests)
    preparation = (OLD/'register_and_prepare_gain24_01.py').read_text(encoding='utf8').replace('gain24','cowdog24')
    preparation = preparation.replace('K3_cowdog24_CPU_fixture_01','K3_gain24_CPU_fixture_01')
    preparation = preparation.replace('K3_TAU24_SHARED_GAIN_PROPOSAL_20261119.json','K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json')
    preparation = preparation.replace('Shared scalar strengths proposed from actual full-cohort response bias.',
        'One independent Cow/Dog input-response identification point after the measured negative Cow/Horse direction; no gradient or improvement claim.')
    preparation = replace(preparation, "new_fits=0,parameter_grid=False,remote_submissions=0,accepted=False,final_identity_locked=False)",
        "companion_negative_native_review=pin(O/'K3_gain24_independent_review_01/report.json'),\n        local_CPU_fixture_reused_without_new_simulation=True,\n        new_fits=0,parameter_grid=False,remote_submissions=0,accepted=False,final_identity_locked=False)")
    active = str(B/'work/W0_native_feedback_R1_owner04/yasharkhiabanian/w0-feedback-49a5b95f7961/deployment.json').replace('\\','/')
    preparation = replace(preparation, 'active_deployment=[]', "active_deployment=[Path(r'"+active+"')]")
    compile(preparation, str(P/'register_and_prepare_cowdog24_01.py'), 'exec')
    write(P/'register_and_prepare_cowdog24_01.py', preparation)
    receipt = dict(schema='one_K3_CowDog_identification_source_preparation_v1', proposal=pin(proposal_path),
        sources=created, source=pin(Path(__file__)), old_negative_point_not_repeated=True,
        only_bootstrap_report_accessor_contract_repair_reused=True,
        old_numerical_workers_and_existing_runs_unchanged=True, new_fits=0, remote_submissions=0, accepted=False)
    write(P/'source_preparation_01.json', json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(dict(proposal=pin(proposal_path), new_source_files=len(created), receipt=pin(P/'source_preparation_01.json'))))

if __name__ == '__main__':
    main()
