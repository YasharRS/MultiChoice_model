from pathlib import Path
import json,zipfile
from tools.build_class_shared_coupling_jobs import payload_spec,materialize,BOOT,ORIGINAL_BOOT,ROOT
from tools.score_goal33_native_point import bind
from test_class_shared_coupling_capsule import setup


def test_thin_capsule_omits_only_unused_wheels_keeps_complete_source_and_old_archive(tmp_path,monkeypatch):
    _,template,_,_=setup(tmp_path,monkeypatch)
    old=tmp_path/'complete.zip';source={'bridge/fixture.py':b'# fixed source\n','inputs/feature.bin':b'fixed-frozen-array',
                                      'wheelhouse/unused.whl':b'not used by original boot'*100}
    import hashlib
    sm=dict(files={n:hashlib.sha256(v).hexdigest() for n,v in source.items()},contains_human_data=False,
            human_outcomes_included=False,contains_vision_weights=False)
    with zipfile.ZipFile(old,'x') as z:
        for n,v in source.items():z.writestr(n,v)
        z.writestr('source_manifest.json',json.dumps(sm))
    oldbinding=bind(old)
    objective=tmp_path/'objective.json';objective.write_text(json.dumps(dict(source_sha256={
        'behavioral/research/class_shared_coupling_plan.py':bind(ROOT/'behavioral/research/class_shared_coupling_plan.py')['sha256']})))
    fixture=tmp_path/'parent.npz';fixture.write_bytes(b'cached-native-fixture')
    weights=tmp_path/'class_shared_evidence/operator_weights.npz'
    job=dict(bundle_path=str(old),bundle_sha256=oldbinding['sha256'])
    spec=payload_spec(dict(job=job,objective=bind(objective)),template,dict(mix=.5,gain=.9,temporal_tilt=.1),weights,
        dict(relative_path='validation_evidence/shared_coupling/3class_parent.npz',local_path=str(fixture),sha256=bind(fixture)['sha256']))
    dest=tmp_path/'thin.zip';portable=tmp_path/'portable'
    materialize(job,spec,portable,dest)
    assert bind(old)==oldbinding
    with zipfile.ZipFile(dest) as z:
        new=json.loads(z.read('source_manifest.json'))
        assert 'wheelhouse/unused.whl' not in z.namelist()
        assert set(z.namelist())==set(new['files'])|{'source_manifest.json'}
        assert z.read('bridge/fixture.py')==source['bridge/fixture.py']
        assert z.read('inputs/feature.bin')==source['inputs/feature.bin']
        assert new['omitted_unused_wheelhouse']=={'wheelhouse/unused.whl':sm['files']['wheelhouse/unused.whl']}
        for n,digest in new['files'].items():assert hashlib.sha256(z.read(n)).hexdigest()==digest
        assert new['contains_human_data'] is False and new['contains_human_TRAIN_learned_class_transfer'] is True


def test_runtime_install_and_boot_physics_are_retained_exactly():
    assert BOOT.replace('behavioral.research.class_shared_coupling_gpu','behavioral.research.nmda_charge_image_gpu').replace(
        'validation_evidence/protected_kinetics','validation_evidence/nmda_charge')==ORIGINAL_BOOT
    assert "if not name.startswith('wheelhouse/')" in BOOT
    assert "'brian2==2.10.1','brian2cuda==1.0b1'" in BOOT
