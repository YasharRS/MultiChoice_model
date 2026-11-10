import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from behavioral.research import dual_supervision_bridge as dual
from behavioral.research.human_spike_likelihood import loss_gradient
from behavioral.research.human_spike_bridge import evidence, diagnostic_probabilities
from tools import fit_dual_supervision_bridge as cli


def fixture(k):
    rng = np.random.default_rng(47)
    phi = rng.uniform(.1, 1., (9, 3, 5))
    clean = rng.uniform(.1, 1., (2*k, 3, 5))
    weights = rng.uniform(.05, .5, (5, k))
    prior = rng.uniform(.01, .3, (5, k))
    human = rng.random((9, k)); human /= human.sum()
    labels = np.repeat(np.arange(k), 2)
    return phi, clean, weights, prior, human, labels, np.full(3, 1/3)


@pytest.mark.parametrize('k', [3, 4])
def test_explicit_two_loss_gradient_and_lambda0_exact_control(k):
    x, clean, w, prior, human, labels, dt = fixture(k)
    visual = dual.visual_counts(labels, k)
    value, gradient = dual.objective(w, x, human, clean, visual, prior, .01, .25, dt)
    for index in ((0, 0), (3, 1), (4, k-1)):
        step = np.zeros_like(w); step[index] = 1e-6
        a = dual.objective(w+step, x, human, clean, visual, prior, .01, .25, dt)[0]
        b = dual.objective(w-step, x, human, clean, visual, prior, .01, .25, dt)[0]
        assert (a-b)/2e-6 == pytest.approx(gradient[index], abs=1e-8)
    old = loss_gradient(w, x, human, prior, .01, dt)
    exact = dual.objective(w, x, human, clean, visual, prior, .01, 0., dt)
    assert old[0] == exact[0]
    np.testing.assert_array_equal(old[1], exact[1])
    perm = np.roll(np.arange(k), 1)
    other, other_gradient = dual.objective(w[:, perm], x, human[:, perm], clean, visual[:, perm], prior[:, perm], .01, .25, dt)
    assert other == pytest.approx(value, abs=1e-14)
    np.testing.assert_allclose(other_gradient, gradient[:, perm], atol=1e-14)


def test_separate_normalization_zero_anchor_and_visual_label_effect():
    x, clean, w, prior, human, labels, dt = fixture(3)
    visual = dual.visual_counts(labels, 3)
    value, grad = dual.objective(w, x, human, clean, visual, prior, .01, 1., dt)
    repeated = np.repeat(clean, 2, axis=0)
    other, other_grad = dual.objective(w, x, human, repeated, dual.visual_counts(np.repeat(labels, 2), 3), prior, .01, 1., dt)
    assert other == pytest.approx(value, abs=1e-14)
    np.testing.assert_allclose(other_grad, grad, atol=1e-14)
    changed = dual.objective(w, x, human, clean, dual.visual_counts((labels+1)%3, 3), prior, .01, 1., dt)[0]
    assert changed != pytest.approx(value, abs=1e-6)
    zero = np.zeros_like(x)
    np.testing.assert_array_equal(evidence(zero, w), np.zeros((9, 3, 3)))
    assert np.all(diagnostic_probabilities(evidence(zero, w), dt)[:, -1] == 1)


@pytest.mark.parametrize('k', [3, 4])
def test_synthetic_fitting_guard_and_unused_human_rows(k):
    labels = np.repeat(np.arange(k), 4)
    x = np.repeat(np.eye(k)[labels, None, :], 3, axis=1)
    prior = .15 + np.eye(k)
    human = np.full((len(x), k), .4/(k-1))
    human[np.arange(len(x)), labels] = .6
    human /= human.sum()
    before = x.copy()
    result, w = dual.fit(x, human, x, labels, prior, mixing=.25, lengths=np.full(3, 1/3), seconds=5)
    assert result['status'] == 'converged'
    assert result['gradient_inf'] <= 1e-4 and result['loss'] <= result['initial_loss']
    np.testing.assert_array_equal(before, x)
    human[-2:] = 0
    changed = x.copy(); changed[-2:] = 999
    a, wa = dual.fit(x, human, x, labels, prior, mixing=0., lengths=np.full(3, 1/3), seconds=5)
    b, wb = dual.fit(changed, human, x, labels, prior, mixing=0., lengths=np.full(3, 1/3), seconds=5)
    assert a['status'] == b['status']
    np.testing.assert_array_equal(wa, wb)
    timed, absent = dual.fit(x, human, x, labels, prior, mixing=1., lengths=np.full(3, 1/3), seconds=1e-12)
    assert timed['status'] == 'deadline' and absent is None


def test_solver_success_alone_cannot_override_gradient_guard(monkeypatch):
    x, clean, w, prior, human, labels, dt = fixture(3)
    monkeypatch.setattr(dual, 'minimize', lambda *a, **kw: SimpleNamespace(x=prior.ravel(), success=True, nit=0, message='ftol'))
    record, weights = dual.fit(x, human, clean, labels, prior, mixing=1., lengths=dt)
    assert record['gradient_inf'] > 1e-4
    assert record['status'] == 'invalid_nonconverged_or_worse' and weights is not None


def test_selection_excludes_failed_cells_and_ties_favor_visual():
    rows = [dict(stage='inner', inner_fold=f, mixing=m, status='converged', validation_human_CE=.7)
            for m in dual.LAMBDAS for f in range(3)]
    assert dual.choose_mixing(rows)[0] == 1.
    rows[-1]['status'] = 'invalid_nonconverged_or_worse'
    assert dual.choose_mixing(rows)[0] == .25
    rows[:] = [dict(r, status='deadline') for r in rows]
    assert dual.choose_mixing(rows) == (None, {})


def registered_fixture(tmp_path):
    folder = tmp_path/'inputs'; folder.mkdir()
    k, n = 4, 12
    labels = np.arange(n)%k
    phi = np.zeros((n, 30, 256)); phi[:, :, :k] = np.eye(k)[labels, None, :]
    clean = phi[:8].copy()
    prior = np.zeros((256, k)); prior[:k] = .1+np.eye(k)
    features = {}
    for name, array in (('phi', phi), ('clean_phi', clean), ('prior', prior), ('visual_probabilities', diagnostic_probabilities(evidence(phi, prior), np.full(30, 1/30)))):
        path = folder/(name+'.npy'); np.save(path, array); features[name] = cli.binding(path)
    rows = [dict(row_index=i, source_id='visual/'+str(i), label=int(labels[i]), noise_level=0., split='train_augmented') for i in range(8)]
    def write(name, value):
        path = folder/name; path.write_text(json.dumps(value)); return cli.binding(path)
    metadata = write('visual_rows.json', rows)
    proof = write('proof.json', dict(schema='verified_frozen_SNN_cases_v1', status='verified', task='4class', classes=['car','cow','cup','pear'],
        splits=dict(train_augmented=dict(n=8, samples_path=metadata['path'], samples_sha256=metadata['sha256']))))
    features.update(spike_cache_proof=proof, fixed_basis_manifest=write('basis.json', {}), fixed_visual_mapping=write('mapping.json', {}),
                    samples=[dict(source_id='human/'+str(i), label=int(labels[i]), noise_level=.92) for i in range(n)],
                    classes=['car','cow','cup','pear'], lengths_s=[1/30]*30, native_gain=8., baseline_scale95=1.)
    target = np.eye(k)[labels]/n
    tr, va = [], []
    for fold in range(3):
        mask = np.arange(n)//4 == fold
        a=target.copy(); a[mask]=0; a/=a.sum(); tr.append(a)
        b=target.copy(); b[~mask]=0; b/=b.sum(); va.append(b)
    path=folder/'source_0_TRAIN.npz'; np.savez_compressed(path,full=target,inner_train=np.array(tr),inner_valid=np.array(va))
    context=dict(name='source_0', grouping='source', fold=0, train_signature='fixture-signature', targets=cli.binding(path), inner_partitions=[])
    plan=write('worker_plan.json',dict(task='4class',features=features,contexts=[context]))
    protocol=write('protocol.json',{})
    manifest=write('manifest.json',dict(schema='human_spike_bridge_preparation_v1',status='prepared',protocol=protocol,
        tasks={'4class':dict(worker_plan=plan,held_targets={'source_0':dict(path=str(folder/'unreadable_held.npz'),sha256='intentionally-not-opened')})}))
    review=write('review.json',dict(status='verified',prepared=manifest,contexts_verified=20))
    inspection=cli.inspect_manifest(manifest['path'],review['path'],'4class',['source_0'])
    receipt=write('inspection.json',inspection)
    registration=write('registration.json',dict(schema='dual_supervision_bridge_TRAIN_screen_v1',prepared_manifest=manifest,input_inspection=receipt,
        task='4class',contexts=['source_0'],lambdas=list(dual.LAMBDAS),alpha=.01,fit_seconds=10,worker_watchdog_seconds=120,
        optimizer_options=dual.SOLVER_OPTIONS,acceptance_gradient_inf=1e-4,tie_break='more_visual_supervision',
        held_outcomes_used=False,raw_humans_uploaded=False,native_jobs=0,source_sha256=inspection['source_sha256'],prior_costs=write('prior_costs.json',{})))
    return registration, inspection


def test_cli_inspection_and_immutable_resumption_without_held_access(tmp_path, monkeypatch):
    registration, inspection=registered_fixture(tmp_path)
    calls=[]
    def fitted(phi,human,clean,labels,prior,**kw):
        calls.append(kw['mixing'])
        return dict(status='converged',mixing=kw['mixing'],process_seconds=.01,wall_seconds=.02),prior.copy()
    monkeypatch.setattr(dual,'fit',fitted)
    monkeypatch.setattr(cli.shutil,'disk_usage',lambda p:SimpleNamespace(free=2**40))
    monkeypatch.setattr(cli,'ROOT',tmp_path/'repo')
    # Registration source hashes refer to the real implementation before the
    # temporary slot root is installed; no source or data is mutated by fitting.
    monkeypatch.setattr(cli,'load_registration',lambda p:(json.loads(Path(p).read_text()),inspection))
    output=tmp_path/'fit'
    result=cli.run(registration['path'],output)
    assert result['status']=='CPU_screen_complete' and len(calls)==11
    assert result['contexts'][0]['selected_mixing']==1.
    assert not result['ready_for_native_preparation'] and not result['held_outcomes_read']
    cli.run(registration['path'],output,resume=True)
    assert len(calls)==11
    with pytest.raises(FileExistsError):cli.run(registration['path'],output)
    orphan=output/'attempts'/'unresolved_intent.json';orphan.write_text('{}')
    with pytest.raises(ValueError,match='interrupted'):cli.run(registration['path'],output,resume=True)


def test_registration_sha_and_unregistered_execution_are_rejected(tmp_path):
    registration,_=registered_fixture(tmp_path)
    cli.load_registration(registration['path'])
    reg=json.loads(Path(registration['path']).read_text())
    Path(reg['input_inspection']['path']).write_text('{}')
    with pytest.raises(ValueError,match='Bound input'):cli.load_registration(registration['path'])
    with pytest.raises(SystemExit):cli.main(['fit','--output',str(tmp_path/'never-created')])
    assert not (tmp_path/'never-created').exists()
