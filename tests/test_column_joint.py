import numpy as np
import pytest
from behavioral.research.column_joint import transform,parameters,mapping_key


def point(k):
    return dict(**{f'u{i}':0. for i in range(k-1)},log2_gain=0.,contrast=.25 if k==3 else 1.)


@pytest.mark.parametrize('k',[3,4])
def test_neutral_is_protected_parent_and_zero_is_zero(k):
    rng=np.random.default_rng(42);x=rng.uniform(size=(8,30,k)).astype(np.float64);p=point(k)
    expected=x.copy() if k==4 else .25*x+.75*x.mean(axis=-1,keepdims=True)
    np.testing.assert_array_equal(transform(x,p),expected)
    np.testing.assert_array_equal(transform(x*0,p),x*0)


def test_positive_columns_equal_actual_weight_update_before_contrast():
    rng=np.random.default_rng(22);phi=rng.normal(size=(11,30,256));w=rng.normal(size=(256,3))
    p=dict(u0=.02,u1=-.01,log2_gain=0.,contrast=.25)
    _,u=parameters(p,3)
    raw=np.maximum(phi @ w,0.)
    changed=np.maximum(phi @ (w*np.exp(u)[None,:]),0.)
    expected=.25*changed+.75*changed.mean(axis=-1,keepdims=True)
    np.testing.assert_allclose(transform(raw,p),expected,atol=1e-12,rtol=1e-12)
    old=transform(raw,point(3))*np.exp(u)
    assert np.max(np.abs(old-expected))>1e-3


def test_class_geometry_constraints_and_no_future_leak():
    p=dict(u0=.03,u1=-.02,log2_gain=.5,contrast=.3)
    _,u=parameters(p,3)
    assert abs(u.sum())<1e-15
    assert np.prod(np.exp(u))==pytest.approx(1.)
    with pytest.raises(ValueError):parameters(dict(p,u0=.09,u1=.09),3)
    x=np.ones((4,30,3));other=x.copy();other[:,15:]*=10
    np.testing.assert_array_equal(transform(x,p)[:,:15],transform(other,p)[:,:15])
    assert mapping_key('frozen',p,3)==mapping_key('frozen',dict(p,log2_gain=.2,contrast=.4),3)


def test_executor_changes_only_declared_input_hooks():
    from pathlib import Path
    from tools.column_joint_source import verify
    assert verify(Path(__file__).resolve().parents[1])


def test_notebook_job_rejects_an_inherited_parent_digest(tmp_path):
    import base64
    import hashlib
    import json
    import lzma

    from tools.column_joint_source import verify_notebook_job

    notebook = tmp_path / 'native_images.ipynb'
    job = {'job': 'pilot', 'native_plan': {'repeats': 1}}

    def write(embedded):
        payload = base64.b64encode(lzma.compress(json.dumps(embedded).encode())).decode()
        source = f'JOB=json.loads(lzma.decompress(base64.b64decode({payload!r})))'
        notebook.write_text(json.dumps({'cells': [{'cell_type': 'code', 'source': source}]}))
        job['notebook_sha256'] = hashlib.sha256(notebook.read_bytes()).hexdigest()

    write(job.copy())
    verify_notebook_job(notebook, job)
    write(dict(job, notebook_sha256='parent'))
    with pytest.raises(ValueError, match='JOB literal differs'):
        verify_notebook_job(notebook, job)
