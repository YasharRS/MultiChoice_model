from copy import deepcopy
import numpy as np
import pytest
from decision.config import WangConfig
from decision.extended import ExtendedCircuit
from behavioral.research.staged_intrinsic_plan import make_plan,NATIVE_SEED
from tools.collect_staged_intrinsic import verify_parameter_vectors,validate_coverage


@pytest.mark.parametrize('k',[3,4])
def test_all_actual_neuron_vectors_match_the_selected_native_point(k):
    cfg=WangConfig(k,batch_size=20);p=ExtendedCircuit(w_plus=1.55,tau_nmda_ms=140.)
    a={name:np.full(32000,value,dtype=np.float64) for name,value in {
        'w_plus':p.w_plus,'w_minus':p.w_minus,'tau_nmda_ms':140.,'inhibition_e':1.,'excitatory_tau_ms':20.}.items()}
    a['inhibition_i']=np.ones(8000,dtype=np.float64)
    assert verify_parameter_vectors(a,cfg,p)['tau_nmda_ms']['neurons']==32000
    wrong=deepcopy(a);wrong['tau_nmda_ms'][30000]=100.
    with pytest.raises(ValueError,match='tau_nmda_ms'):verify_parameter_vectors(wrong,cfg,p)
    wrong=deepcopy(a);wrong['w_plus']=wrong['w_plus'].astype('float32')
    with pytest.raises(ValueError,match='w_plus'):verify_parameter_vectors(wrong,cfg,p)


def rows_for_plan(k):
    class Capsule:
        classes=tuple('c'+str(i) for i in range(k))
        cases={'locked':{'mapping_sha256':'fixed'}}
        samples={'test_noisy':[dict(source_id=f'c{c}/{s}',label=c,noise_level=n)
            for c in range(k) for s in range(10) for n in (.68,.74,.8,.86,.92)]}
        def evidence(self,*args):return np.ones((30,k))
        def gain_hz(self,*args):return 40.
    c=Capsule();folds={r['source_id']:int(r['source_id'].split('/')[1])%5 for r in c.samples['test_noisy']}
    baseline=dict(id='locked',gain=8.,contrast=1.,window_ms=1000.,evidence_case='locked',mapping_sha256='fixed',circuit=ExtendedCircuit().to_dict())
    plan=make_plan(c,f'{k}class',baseline,folds);policy={'threshold_hz':20.}
    rows=[dict(batch=b['index'],slot=slot,candidate=b['setting']['id'],setting=deepcopy(b['setting']),phase=b['phase'],
        **item,threshold_hz=20.,native_seed=NATIVE_SEED,
        physical_native_path=dict(batch=b['index'],slot=slot,seed=NATIVE_SEED,version=1))
        for b in plan['batches'] for slot,item in enumerate(b['items']) if item is not None]
    return plan,policy,rows


@pytest.mark.parametrize('k',[3,4])
def test_native_coverage_counts_only_one_view_per_real_nonpadding_slot(k):
    p,policy,rows=rows_for_plan(k);v=validate_coverage(rows,p,policy)
    assert v['physical_native_paths']==250*k+200 and v['readout_views_per_path']==1
    with pytest.raises(ValueError,match='missing'):validate_coverage(rows[:-1],p,policy)
    with pytest.raises(ValueError,match='duplicate'):validate_coverage(rows+[deepcopy(rows[0])],p,policy)
    wrong=deepcopy(rows);wrong[2]['native_seed']+=1
    with pytest.raises(ValueError,match='seed'):validate_coverage(wrong,p,policy)
    wrong=deepcopy(rows);wrong[-1]['source_fold']=(wrong[-1]['source_fold']+1)%5
    with pytest.raises(ValueError,match='metadata'):validate_coverage(wrong,p,policy)
