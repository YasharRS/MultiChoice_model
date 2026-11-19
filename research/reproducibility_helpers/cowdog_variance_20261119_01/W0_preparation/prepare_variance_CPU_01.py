"""Freeze one variance proposal and its deterministic CPU fixture before DATA."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json

B=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project')
R=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart')
O=B/'output/filtered_wang_fit_20261118_01'
P=Path(__file__).resolve().parent


def pin(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def read(p):return json.loads(Path(p).read_bytes())


def save(p,value):
    with Path(p).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,indent=2);stream.write('\n')


def main():
    from tools import w0_sensory_variance_fixture as fixture
    ref,candidate=fixture.parameter_pair()
    assert {k for k in ref.to_dict() if ref.to_dict()[k]!=candidate.to_dict()[k]}=={'sensory_event_scale'}
    plan=dict(schema='prospective_W0_sensory_event_variance_native_probe_v1',
        registered_at=datetime.now(timezone.utc).isoformat(),
        authority=pin(R/'research/FILTERED_NATIVE_MODEL_SCOPE_AUTHORIZATION_20261118.json'),
        scientific_trigger=pin(O/'W0_feedback_vs_nominal_actual_02/report.json'),
        metadata_scope_audit=pin(O/'W0_sensory_variance_scope_01/report.json'),
        older_incumbent_precision_result=pin(R/'research/GOAL34_INCUMBENT_PRECISION_RESULT_20261105.json'),
        older_2000neuron_20Hz_dwell_scope_not_current_4000_500ms_25Hz=True,
        old_positive_4class_R1_gain_not_assumed_to_transfer=True,
        question='Can increased independent sensory event variance at fixed expected input reduce current W0 high-noise overaccuracy without worsening Car, response bias, ties or timeouts?',
        parameters_by_role=dict(reference=ref.to_dict(),candidate=candidate.to_dict()),
        class_log_gains=[0.,0.,0.,0.],event_amplitude_scale=1.5,physical_sensory_rate_ratio='1/1.5',
        expected_sensory_increment_unchanged=True,exact_finite_Bernoulli_variance_ratio='(1.5-p)/(1-p) for0<p<1',
        background_unchanged=True,input_zeros_remain_zero=True,registered_points_only=[1.,1.5],
        no_grid_or_unchanged_retry=True,head_sha256='85864481a13db182f66e40c4bc2fc8d4ef73a1cae2274e491c301e97e5ea591d',
        evidence_sha256='29675f044d6aa9be50e0462f48b02cf82bb8c35131cb16e76b47b0904a445bcd',
        geometry_sha256='b8e988eddd8499b63cf0e590e1e3c6041600888cffa4d97cc593ff9d6ae22244',
        protocol_sha256='5acc69aa48f031a2f8601f5b62a827df1e32d609c15324c80e22a8ff8450b65f',
        fixed_DT_offset_s=.40484409904298024,DT_slope=1.,
        planned_R1=dict(images_per_arm=720,DATA_paths=1440,batches=72,repeat_ids=[0],seed=2026110201),
        fixture=pin(R/'tools/w0_sensory_variance_fixture.py'),mandatory_cases=sorted(fixture.CASES),
        isolation_cases=list(fixture.ISOLATION_CASES),CPU_CUDA_still_required=True,
        reference_array_replay_against_existing_retained_W0_required=True,
        all_five_original_guards=True,HH_limits_unchanged=True,new_model_is_not_PRIMARY4_history_extension=True,
        confidence_not_in_cost=True,remote_submissions=0,accepted=False,final_identity_locked=False)
    save(P/'scientific_probe_plan_01.json',plan)
    folder=P/'CPU_fixture_source_01';folder.mkdir()
    fp=folder/'sized_kinetic_validation.py'
    source=fixture.overlay((R/'decision/sized_kinetic_validation.py').read_text(encoding='utf8'))
    with fp.open('x',encoding='utf8',newline='\n') as stream:stream.write(source)
    old=B/'work/K3_gain24_native_preparation_01'
    worker=(old/'check_gain24_CPU_fixture_01.py').read_text(encoding='utf8')
    worker=worker.replace('module.run(out,3,3000,cpu_only=True)','module.run(out,4,4000,cpu_only=True)')
    for before,after in [('target_tau24_ab','variance_ab'),('target_tau24_ba','variance_ba'),
                         ('target_tau24_pair','variance_pair'),('gain24_six_case','W0_sensory_variance_six_case')]:
        worker=worker.replace(before,after)
    wp=P/'check_W0_variance_CPU_fixture_01.py'
    with wp.open('x',encoding='utf8',newline='\n') as stream:stream.write(worker)
    lp=P/'launch_W0_variance_CPU_fixture_01.py'
    with lp.open('x',encoding='utf8',newline='\n') as stream:
        stream.write((old/'launch_gain24_CPU_fixture_01.py').read_text(encoding='utf8'))
    original=read(old/'CPU_fixture_registration_01.json')
    names=['config.py','model.py','inputs.py','validation.py','tunable.py','extended.py','extended_validation.py',
        'nmda_charge.py','nmda_conductance_graph.py','synaptic_precision.py','synaptic_precision_graph.py',
        'synaptic_precision_validation.py','standalone_arguments.py','standalone_argument_readback.py','sized_kinetic_validation.py']
    pins=[pin(R/'decision'/name) for name in names]
    reg=dict(schema='W0_sensory_variance_technical_CPU_fixture_registration_v1',technical_CPU_fixture_only=True,
        launcher=pin(lp),worker=pin(wp),fixture=pin(fp),lifecycle=original['lifecycle'],python=original['python'],
        repo=str(R),output=str(O/'W0_sensory_variance_CPU_fixture_01'),watchdog_seconds=180,
        pins=pins+[pin(lp),pin(wp),pin(fp),pin(R/'tools/w0_sensory_variance_fixture.py'),pin(P/'scientific_probe_plan_01.json')],accepted=False)
    save(P/'CPU_fixture_registration_01.json',reg)
    print(json.dumps(dict(scientific_probe_plan=pin(P/'scientific_probe_plan_01.json'),CPU_fixture_registration=pin(P/'CPU_fixture_registration_01.json'),GPU_submission=False)))


if __name__=='__main__':main()
