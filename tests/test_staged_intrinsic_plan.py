from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from behavioral.research.staged_intrinsic_plan import make_plan,reconstruct_plan,runtime_overlay,runtime_parameter_snapshot,STAGE,NATIVE_SEED
from behavioral.research.locked_full_pilot import runtime_overlay as pilot_overlay
from decision.extended import ExtendedCircuit


class Capsule:
    def __init__(self,k):
        self.classes=tuple(f'c{i}' for i in range(k));self.cases={'locked':{'mapping_sha256':'fixed'}}
        self.samples={'test_noisy':[dict(source_id=f'c{c}/{s}',label=c,noise_level=n)
            for c in range(k) for s in range(36) for n in (.68,.74,.8,.86,.92)]}
    def evidence(self,name,item):return np.ones((30,len(self.classes)))
    def gain_hz(self,name,gain):return gain*40


def setup(k):
    c=Capsule(k);mapping={r['source_id']:int(r['source_id'].split('/')[1])%5 for r in c.samples['test_noisy']}
    s=dict(id='anchor',gain=8.,contrast=1.,window_ms=1000.,evidence_case='locked',mapping_sha256='fixed',circuit=ExtendedCircuit().to_dict())
    return c,mapping,s


@pytest.mark.parametrize('k',[3,4])
def test_original_folds_have_two_sources_per_class_and_identical_paired_slots(k):
    c,folds,s=setup(k);p=make_plan(c,f'{k}class',s,folds)
    assert len(p['batches'])==50 if k==3 else len(p['batches'])==60
    assert len(p['sources'])==10*k
    for cls in c.classes:
        for f in range(5):assert sum(x.startswith(cls+'/') and folds[x]==f for x in p['sources'])==2
    signatures=[]
    for point in p['candidates']:
        signatures.append([(r['source_id'],r['noise_level'],r['expected_slot']) for b in p['batches']
            if b['setting']==point and b['phase']=='staged_intrinsic_evaluation' for r in b['items'] if r])
        for field in ('gain','contrast','window_ms','mapping_sha256'):assert point[field]==s[field]
        for field in ('inhibition_scale','background_scale','selective_recurrence_scale','excitatory_tau_ms'):
            assert point['circuit'][field]==s['circuit'][field]
    assert all(v==signatures[0] and len(v)==50*k for v in signatures)
    job=dict(staged_intrinsic=True,recurrent_fitting=True,snn_training=False,tasks=[f'{k}class'],
        varied_intrinsic_dimensions=['w_plus','tau_nmda_ms'],staged_baseline_setting=s,source_fold_map=folds,
        native_plan=p,native_seed=NATIVE_SEED,
        decision_readout=dict(rule='gated_sustained_same_winner',threshold_hz=20.,margin_hz=0.,dwell_ms=50.,gate_fraction=.25))
    assert reconstruct_plan(job,c)==p
    wrong=deepcopy(job);wrong['native_plan']['batches'][2]['items'][0]['expected_slot']=19
    with pytest.raises(ValueError):reconstruct_plan(wrong,c)


def test_zero_evidence_is_valid_and_missing_fold_or_out_of_domain_rate_is_rejected():
    c,f,s=setup(3);c.evidence=lambda *args:np.zeros((30,3))
    assert make_plan(c,'3class',s,f)['coverage']['native_data_paths']==750
    with pytest.raises(ValueError):make_plan(c,'3class',s,{x:0 for x in f})
    c.evidence=lambda *args:np.ones((30,3))*10000
    with pytest.raises(ValueError):make_plan(c,'3class',s,f)


def test_runtime_retains_variable_circuit_semantics_and_exact_readout():
    root=Path(__file__).resolve().parents[1]
    a,b=pilot_overlay((root/'behavioral/research/intrinsic_gpu.py').read_text(),(root/'behavioral/research/connector_gpu.py').read_text())
    changed,evaluate=runtime_overlay(a,b)
    assert 'full=job[\'native_plan\'][\'stage\'] in (\'robust_full_repeated\',\'robust_subset_repeated\',\'robust_locked_full_pilot\')' in changed
    assert "optimized=['w_plus','tau_nmda_ms']" in changed
    assert 'from .case_locked_readout import apply_policy' in evaluate
    ns=dict(__name__='test_staged',__package__='behavioral.research',__file__=str(root/'behavioral/research/intrinsic_gpu.py'))
    exec(compile(changed,'staged-test','exec'),ns)
    assert ns['neural_seed_for_job'](dict(native_seed=NATIVE_SEED,native_plan=dict(stage=STAGE,neural_seed=NATIVE_SEED)))==NATIVE_SEED
    assert ns['neural_seed_for_job'](dict(native_plan=dict(stage='old_search')))==1729


def test_actual_parameter_capture_does_not_use_array_valued_view_equality(monkeypatch):
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules,'brian2',SimpleNamespace(ms=1.))
    class View:
        def __init__(self,v):self.variable=v
        def __hash__(self):return id(self.variable)
        def __eq__(self,other):raise ValueError('array-valued equality')
    class Group:
        def __init__(self,names):self.variables={n:object() for n in names}
        def __getattr__(self,n):return View(self.variables[n])
    e=Group(('fit_wp','fit_wm','fit_tau_nmda','fit_inhibition','tau'));i=Group(('fit_inhibition',))
    cfg=SimpleNamespace(batch_size=2,n_e=1600,n_i=400)
    net=SimpleNamespace(E=e,I=i,config=cfg);p=ExtendedCircuit(w_plus=1.55,tau_nmda_ms=140.)
    values={e.fit_wp:np.full(3200,p.w_plus),e.fit_wm:np.full(3200,p.w_minus),
        e.fit_tau_nmda:np.full(3200,140.),e.fit_inhibition:np.ones(3200),
        i.fit_inhibition:np.ones(800),e.tau:np.full(3200,20.)}
    out=runtime_parameter_snapshot(net,values,p)
    assert out['tau_nmda_ms'].shape==(3200,) and out['tau_nmda_ms'][0]==140.
    old=next(v for key,v in values.items() if key.variable is e.fit_tau_nmda.variable)
    old[0]=80.
    with pytest.raises(ValueError):runtime_parameter_snapshot(net,values,p)
