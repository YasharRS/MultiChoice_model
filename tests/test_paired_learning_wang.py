"""Synthetic planning/raw-spike tests; no GPU execution is claimed here."""
import ast,inspect,io,json,zipfile
from copy import deepcopy
import numpy as np
import pytest
from behavioral.pilot.common import fingerprint,sha,write,THRESHOLDS
from behavioral.research.connector_plan import make_plan
from behavioral.research import paired_learning_gpu as gpu
from behavioral.research import case_parallel_gpu as parent
from decision.readout import causal_rates,threshold_readout
from decision.extended import ExtendedCircuit
from tools import build_paired_learning_wang as builder
from tests.test_case_parallel_gpu import fixture as spike_fixture
from tests.test_frozen_case_wang import archive


class Capsule:
    classes=('cow','dog','horse')
    cases={'causal-kernel':dict(mapping_sha256='unchanged')}
    def __init__(self):
        self.samples={'test_noisy':[dict(source_id=c+'/'+str(s),label=label,noise_level=noise,split='test_noisy')
            for label,c in enumerate(self.classes) for s in range(36) for noise in (.68,.74,.8,.86,.92)]}
    def gain_hz(self,name,gain):return 40*gain
    def evidence(self,name,item):return np.ones((30,3))


def plan():return make_plan(Capsule(),'3class',builder.candidates())


def workers(p):
    a=gpu.dispatch(p)
    return [dict(gpu=g,status='complete',assigned_batches=a['batches_by_gpu'][str(g)],batches=[
        dict(index=i,n=sum(v is not None for v in p['batches'][i]['items']),candidate=p['batches'][i]['setting']['id'],
            phase=p['batches'][i]['phase']) for i in a['batches_by_gpu'][str(g)]]) for g in (0,1)]


def test_canonical_R1_dispatch_covers_all_three_settings_and_source_noise_slots():
    p=plan();a=gpu.dispatch(p);left,right=map(set,a['batches_by_gpu'].values())
    assert not left&right and left|right==set(range(36))
    assert a['replay_batch_index']==2 and a['replay_owner']==0
    assert sum(sum(v is not None for v in b['items']) for b in p['batches'])==570
    assert [r['index'] for r in gpu.merge_worker_results(p,workers(p),complete=True)]==list(range(36))
    assert p==plan()


@pytest.mark.parametrize('fault',['owner','duplicate','missing','padding','candidate','phase','status'])
def test_incomplete_or_duplicate_device_results_never_become_canonical_data(fault):
    p=plan();w=workers(p)
    if fault=='owner':w[0]['assigned_batches']=w[1]['assigned_batches']
    elif fault=='duplicate':w[1]['batches'].append(w[0]['batches'][0])
    elif fault=='missing':w[0]['batches'].pop()
    elif fault=='padding':w[0]['batches'][-1]['n']+=1
    elif fault=='candidate':w[0]['batches'][0]['candidate']='wrong'
    elif fault=='phase':w[0]['batches'][0]['phase']='wrong'
    else:w[0]['status']='partial'
    with pytest.raises(ValueError):gpu.merge_worker_results(p,w,complete=True)


@pytest.mark.parametrize('fault',['stage','gain','circuit'])
def test_R10_or_undeclared_runtime_settings_are_rejected(fault):
    p=plan()
    if fault=='stage':p['stage']='robust_subset_repeated'
    elif fault=='gain':p['batches'][2]['setting']['gain']=4
    else:p['batches'][2]['setting']['circuit']=ExtendedCircuit(w_plus=1.7).to_dict()
    p['plan_sha256']=fingerprint({k:v for k,v in p.items() if k!='plan_sha256'})
    with pytest.raises(ValueError):gpu.dispatch(p)


def test_native_compiler_device_clock_replay_and_collection_are_parent_identical():
    for name in ('worker_environment','validate_counts','merge_worker_results','physical_device','child'):
        before=ast.dump(ast.parse(inspect.getsource(getattr(parent,name))),include_attributes=False)
        after=ast.dump(ast.parse(inspect.getsource(getattr(gpu,name))),include_attributes=False)
        assert before==after,name


def test_collector_dispatch_resolves_the_actual_paired_verifier():
    from tools.collect_paired_learning_wang import verify
    from tools.verify_paired_parallel_native import verify_parallel
    # A later legacy import previously made the earlier paired call an
    # unbound local and prevented every completed native job being reviewed.
    assert 'verify_parallel' not in verify.__code__.co_varnames
    assert inspect.getclosurevars(verify).globals['verify_parallel'] is verify_parallel


def test_R1_serializer_retains_raw_spikes_and_all_posthoc_thresholds_without_a_locked_policy(tmp_path):
    cfg,raw,batch,job=spike_fixture()
    del job['decision_readout']
    folder=tmp_path/'saved'
    gpu.save_batch(folder,batch,raw,np.zeros((20,30,3)),40.,[0,1,2],ExtendedCircuit(),Capsule(),cfg,job)
    assert not (folder/'selected_readout.npz').exists()
    rates=causal_rates(raw['pool_counts'],dt_ms=.1,pool_size=240,window_ms=50)
    with np.load(folder/'readout.npz') as a:
        for h in THRESHOLDS:
            for name,value in threshold_readout(rates,raw['time_ms'],threshold_hz=h,stimulus_on_ms=50).items():
                np.testing.assert_array_equal(a[f'h{h:g}_{name}'],value)
    meta=json.loads((folder/'batch.json').read_text())
    assert meta['readout_thresholds_hz']==list(THRESHOLDS) and meta['valid_slots']==[0,1,2]


def test_private_repack_preserves_every_original_neuronal_and_validation_byte():
    old={'decision/model.py':b'full original neurons','validation_evidence/tunable/a.npz':b'CPU traces',
        'behavioral/research/connector_gpu.py':b'original serial input route',
        'bridge/evidence_capsule.py':b'old alias','evidence_inputs/old.npz':b'old evidence'}
    raw,m=builder.repack(archive(old),{'evidence_inputs/manifest.json':b'paired evidence'},b'paired reader')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name,value in old.items():
            if name.startswith('evidence_inputs/') or name=='bridge/evidence_capsule.py':continue
            assert z.read(name)==value
        assert z.read('bridge/evidence_capsule.py').startswith(b'from .paired_learning_capsule import')
        assert 'behavioral/research/paired_learning_gpu.py' in z.namelist()
        assert 'behavioral/research/dual_gpu.py' in z.namelist() and 'evidence_inputs/old.npz' not in z.namelist()
        assert not m['contains_human_data'] and not m['contains_snn_conv_weights']
    with pytest.raises(ValueError):builder.repack(archive(old),{'decision/model.py':b'light'},b'paired reader')


def test_phase_approval_and_all_prior_attempt_costs_remain_required(tmp_path,monkeypatch):
    approval=tmp_path/'approval.json';value=dict(schema='research_phase_budget_authorization_v1',
        phase='phase',user_approved=True,account_cap_seconds=18000,accounts=['yshahir'],
        per_notebook_cap_seconds=3600,reserved_save_seconds=300,earlier_attempts_remain_charged=True)
    write(approval,value);monkeypatch.setattr(builder,'scoped_costs',lambda account:(12000,[{'ref':'earlier-failed'}]))
    _,_,used,attempts=builder.retained_budget(approval,sha(approval),'yshahir','phase')
    assert used==12000 and attempts[0]['ref']=='earlier-failed'
    monkeypatch.setattr(builder,'scoped_costs',lambda account:(14500,[]))
    with pytest.raises(ValueError,match='retained budget'):builder.retained_budget(approval,sha(approval),'yshahir','phase')
    value['earlier_attempts_remain_charged']=False;write(approval,value)
    with pytest.raises(ValueError,match='authorization'):builder.retained_budget(approval,sha(approval),'yshahir','phase')
