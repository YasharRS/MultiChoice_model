import ast
import copy
import hashlib
import json
import subprocess,sys,zipfile,base64,io
from pathlib import Path
import pytest
from tools.native_source_storage import publication_policy,runtime_source_receipt,render,verify_receipt
from tools.build_human_pilot import notebook_code


def test_source_only_moves_outside_scientific_output_and_telemetry_remains():
    old_boot,old_execute=notebook_code();boot,execute=render(old_boot,old_execute)
    assert 'OUTPUT = WORKING / "human_outputs"' in boot
    assert 'CODE = Path("/kaggle/temp/wang_code")' in boot
    assert 'for folder in (OUTPUT, WORKING / "gpu_telemetry"):' in execute
    def functions(text):
        return {f.name:ast.dump(f,include_attributes=False) for f in ast.parse(text).body if isinstance(f,ast.FunctionDef)}
    # GPU measurement and all original notebook helpers stay the same.
    assert all(functions(boot)[n]==v for n,v in functions(old_boot).items())
    assert functions(execute)==functions(old_execute)
    assert "publish_runtime_source_receipt('worker_finished')" in execute
    with pytest.raises(ValueError):render(boot,execute)


def test_receipt_rejects_tampering_wrong_version_and_wrong_source(tmp_path,monkeypatch):
    # Use a scoped stand-in for /kaggle/temp, without changing receipt semantics.
    policy=publication_policy();policy['code_root']=(tmp_path/'temp').as_posix()
    monkeypatch.setattr('tools.native_source_storage.publication_policy',lambda:policy)
    job=dict(kernel_slug='owner/exact-run',bundle_sha256='f'*64,source_publication_policy=policy)
    root=Path(policy['code_root'])/job['bundle_sha256'][:16];root.mkdir(parents=True)
    payload={'decision/model.py':b'unchanged neurons','wheelhouse/pinned.whl':b'immutable wheel','evidence_inputs/a.npy':b'frozen'}
    manifest=dict(files={n:hashlib.sha256(v).hexdigest() for n,v in payload.items()})
    for n,v in payload.items():p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(v)
    p=root/'source_manifest.json';p.write_text(json.dumps(manifest),encoding='utf-8')
    job['source_manifest_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    receipt=runtime_source_receipt(root,manifest,job,'worker_finished')
    assert verify_receipt(receipt,job,manifest)['source_is_private_input_not_remote_output']
    for key,value in [('version',2),('phase','extracted'),('code_root','/kaggle/working/code'),('passed',False)]:
        bad=copy.deepcopy(receipt);bad[key]=value
        with pytest.raises(ValueError):verify_receipt(bad,job,manifest)
    (root/'decision/model.py').write_bytes(b'modified neuron source')
    bad=runtime_source_receipt(root,manifest,job,'worker_finished')
    assert not bad['passed'] and 'decision/model.py' in bad['errors']
    with pytest.raises(ValueError):verify_receipt(bad,job,manifest)


def test_source_names_cannot_escape_temporary_root(tmp_path,monkeypatch):
    policy=publication_policy();policy['code_root']=tmp_path.as_posix()
    monkeypatch.setattr('tools.native_source_storage.publication_policy',lambda:policy)
    job=dict(kernel_slug='owner/run',bundle_sha256='d'*64,source_publication_policy=policy)
    root=tmp_path/job['bundle_sha256'][:16];root.mkdir()
    for name in ('../result','/absolute','x/../escape','x\\escape','x:escape'):
        with pytest.raises(ValueError):runtime_source_receipt(root,{'files':{name:'f'*64}},job,'extracted')


def test_actual_bootstrap_checks_source_then_detects_changed_neuronal_file(tmp_path):
    # Execute the real rendered bootstrap in an isolated child, with only
    # filesystem roots relocated. No installer, simulation or GPU is run.
    work=tmp_path/'working';code_root=(tmp_path/'temp/wang_code').as_posix()
    policy=publication_policy();policy['code_root']=code_root
    members={'decision/model.py':b'original neuronal source\n','wheelhouse/pinned.whl':b'fixed dependency'}
    manifest={'files':{n:hashlib.sha256(v).hexdigest() for n,v in members.items()}}
    raw_manifest=json.dumps(manifest).encode();stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for n,v in members.items():z.writestr(n,v)
        z.writestr('source_manifest.json',raw_manifest)
    raw=stream.getvalue();job=dict(job='io-check',run_id='io-check',account='owner',kernel_slug='owner/io-check',wall_seconds=3600,n_choices=3,
        bundle_sha256=hashlib.sha256(raw).hexdigest(),source_manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),source_publication_policy=policy)
    boot,_=render(*notebook_code())
    boot=boot.replace('/kaggle/working',work.as_posix()).replace('/kaggle/temp/wang_code',code_root)
    script='JOB='+repr(job)+'\nBUNDLE_BASE64='+repr(base64.b64encode(raw).decode())+'\n'+boot
    script+='\nassert json.loads((WORKING / "runtime_source_receipt.json").read_text())["passed"]\n'
    script+='(CODE / "decision/model.py").write_bytes(b"tampered source")\nassert not publish_runtime_source_receipt("worker_finished")["passed"]\n'
    result=subprocess.run([sys.executable,'-I','-c',script],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    receipt=json.loads((work/'runtime_source_receipt.json').read_text())
    assert receipt['errors']==['decision/model.py'] and not receipt['passed']
    assert (work/'human_outputs').is_dir()
