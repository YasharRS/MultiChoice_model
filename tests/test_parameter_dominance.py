import numpy as np
from tools.build_parameter_dominance_bank import registered_views,derive_rows
from behavioral.research.readout_grid import evaluate
from behavioral.research.dominance_readout import population_order


def test_derived_view_retains_actual_seed_slot_and_does_not_manufacture_a_tie_choice():
    time=np.arange(2000)*.1;rates=np.zeros((2,3,len(time)));rates[0,1,600:]=40.;rates[1,:,600:]=40.
    config=registered_views()[0];values={key:value[0] for key,value in evaluate(population_order(rates),time,100.,[config]).items()}
    items=[dict(index=0,repeat=0),dict(index=1,repeat=0)]+[None]*18
    original={s:dict(item,setting=dict(id='actual',circuit={'tau_nmda_ms':100.}),threshold_hz=25.,batch=9,slot=s)
              for s,item in enumerate(items[:2])}
    rows=derive_rows(original,items,config,values,ref='owner/exact-version',seed=1729,batch=9)
    assert len(rows)==2 and rows[0]['choice']==1 and rows[0]['L_s']==.01
    assert rows[1]['choice']==-1 and rows[1]['timeout'] and rows[1]['L_s'] is None and rows[1]['gap_hz'] is None
    assert rows[0]['physical_native_path']==dict(ref='owner/exact-version',version=1,batch=9,slot=0,seed=1729)
    assert rows[0]['setting']['physical_candidate_id']=='actual'


def test_the_same_three_readout_rules_are_registered_for_all_physical_circuits():
    views=registered_views()
    assert [v['gate_fraction'] for v in views]==[0.,.5,.75]
    assert all(v['threshold_hz']==25. and v['margin_hz']==5. for v in views)
