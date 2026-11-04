from copy import deepcopy
from pathlib import Path
import math
import pytest
from behavioral.research.population_gain_plan import population_weights, candidate, FRACTIONS, HEADS
from decision.extended import ExtendedCircuit
from decision.synaptic_precision import SynapticCircuit


def base(task):
    name='coupling_positive' if task=='3class' else 'causal-kernel'
    return dict(id='frozen',evidence_case=name,mapping_sha256=HEADS[task][name],gain=16. if task=='3class' else 8.,
                contrast=.25 if task=='3class' else 1.,window_ms=1000.,circuit=ExtendedCircuit().to_dict())


def test_population_mean_is_preserved_without_equalizing_individual_inputs():
    for family in ('moderate','wide'):
        for lam in (0.,.01,.3,1.):
            w=population_weights(family,lam)
            assert sum(w.values())==pytest.approx(1.)
            assert sum(g*p for g,p in w.items())==pytest.approx(1.)
            assert sum((g-1)**2*p for g,p in w.items())==pytest.approx((.5 if family=='moderate' else .75)*lam)
    for invalid in (-1.,1.01,float('nan')):
        with pytest.raises(ValueError):population_weights('wide',invalid)


def test_only_registered_global_gain_changes_and_physical_default_is_retained():
    for task in ('3class','4class'):
        b=base(task);saved=deepcopy(b)
        for f in FRACTIONS:
            c=candidate(task,b,f)
            assert c['gain']==b['gain']*f
            assert c['circuit']==SynapticCircuit().to_dict()
            for key in ('evidence_case','mapping_sha256','contrast','window_ms'):assert c[key]==b[key]
        assert b==saved
        with pytest.raises(ValueError):candidate(task,b,.75)
        with pytest.raises(ValueError):candidate(task,dict(b,contrast=.8),.5)


def test_native_adapters_keep_every_physics_and_old_anchor_proof():
    from tools.population_gain_sources import worker,validation,collector
    root=Path(__file__).resolve().parents[1]
    for name,fn in [('behavioral/research/population_gain_gpu.py',worker),
                    ('behavioral/research/population_gain_validation.py',validation),('tools/collect_population_gain.py',collector)]:
        assert (root/name).read_bytes()==fn(root)
    raw=worker(root).decode()
    assert 'decision.synaptic_precision_validation' in raw
    assert 'run_verified_argument_transport' in raw
    v=validation(root).decode()
    assert "checks[name]=compare_snapshots(left,right)" in v
    assert "checks[str(gpu)]=native_equal(serial,actual)" in v
    assert "'New unchanged input fails exact old native spike/count/raster replay'" in v


def test_finite_controller_and_server_audit_keep_exact_private_native_scope():
    from tools.population_gain_execution_sources import controller,submission
    root=Path(__file__).resolve().parents[1]
    assert (root/'tools/monitor_population_gain.py').read_bytes()==controller(root)
    assert (root/'tools/verify_population_gain_submission.py').read_bytes()==submission(root)
    assert 'time.sleep(30)' in controller(root).decode()
    assert 'not m.is_private or not m.enable_gpu' in submission(root).decode()


def test_dashboard_never_calls_native_component_a_completed_human_fit():
    from datetime import datetime,timezone
    from tools.watch_research import enrich,current_wang_bo
    job=dict(job='test',account='yasharrs',n_choices=3,kernel_slug='yasharrs/test',
             current_population_gain_v30=True,population_gain_design={'gain_fraction':.5},
             native_plan={'coverage':{'native_data_paths':450}})
    assert current_wang_bo(job)
    row=dict(account='yasharrs',job='test',version=1,status='COMPLETE',lines=[],gpu=None,
             stage_line='waiting',progress_history=[])
    result=enrich(row,dict(job=job,state_path=Path('absent/deployment.json')),datetime.now(timezone.utc))
    assert 'x0.5' in result['role'] and 'mixture fitting required' in result['stage_line']
