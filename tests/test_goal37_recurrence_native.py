"""Offline regressions for immutable native ownership and scientific stops."""
from copy import deepcopy
import ast
from pathlib import Path
import pytest

from tools import recurrence_interaction_source as source
from tools import build_goal37_recurrence_jobs as builder
from behavioral.research import recurrence_interaction_plan as planmod
from behavioral.research.recurrence_interaction_domain import anchor,ORDER,key
from behavioral.research.recurrence_interaction_gpu import merge_worker_results
from behavioral.pilot.common import fingerprint

ROOT=Path(__file__).resolve().parents[1]


def tree_function(text,name):
 return ast.dump(next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)


def local_plan(task):
 path=builder.PARENTS[task]
 if not path.exists():pytest.skip('Local frozen native fixtures are not installed')
 parent,_=builder.parent_job(task)
 wrapper=Path(parent['evidence_origin_manifest'])
 if not wrapper.exists():pytest.skip('Local frozen native fixtures are not installed')
 wm=builder.read(wrapper);caproot=wrapper.parent.parent/wm['parent']['directory']
 cap=planmod.load_capsule(caproot,builder.sha(caproot/'manifest.json'),task,parent['expected_checkpoint_sha256'][task])
 old=parent['temporal_contrast_spec' if task=='3class' else 'column_joint_spec']
 spec=dict(task=task,context='source_0',unit_point=[.5]*3,parameter_key=key(task,'source_0',[.5]*3),parameters=anchor(task).to_dict(),parameter_order=list(ORDER),method='Ax_Sobol_initialization',trial_index=1,evaluation_key='a'*64,optimizer_identity_sha256='b'*64,reference_candidate=old['reference_candidate'],anchor_batches=old['anchor_batches'],parent_anchor_batch=old['parent_anchor_batch'])
 return cap,planmod.make_plan(cap,task,spec),spec


def test_pinned_source_derivation_is_exact_and_physical_anchor_unchanged():
 proof=source.verify(ROOT)
 assert proof['status']=='verified'
 old=(ROOT/source.PARENT).read_text();new=(ROOT/'behavioral/research/recurrence_interaction_gpu.py').read_text()
 for name in ('worker_environment','validate_counts','verify_old_anchor','physical_device'):
  assert tree_function(old,name)==tree_function(new,name)
 oldchild=next(n for n in ast.parse(old).body if isinstance(n,ast.FunctionDef) and n.name=='child')
 newchild=next(n for n in ast.parse(new).body if isinstance(n,ast.FunctionDef) and n.name=='child')
 a=next(n for n in ast.walk(oldchild) if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
 b=next(n for n in ast.walk(newchild) if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
 assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)


@pytest.mark.parametrize('task,n,batches',[('3class',540,33),('4class',720,42)])
def test_exact_full_program_and_protected_anchor(task,n,batches):
 cap,plan,spec=local_plan(task)
 allocation=planmod.dispatch(plan)
 assert len(plan['batches'])==batches
 assert plan['coverage']['native_data_paths']==n
 assert allocation['parent_anchor_batch_index']==3
 assert plan['batches'][3]['phase']==planmod.PARENT_PHASE
 assert plan['batches'][3]['setting']['circuit']==anchor(task).to_dict()
 assert [b['phase'] for b in plan['batches'][4:6]]==['background_control','rotating_control']
 assert all(b['phase']==planmod.DATA_PHASE for b in plan['batches'][6:])
 assert plan['candidates'][0]['mapping_sha256']==planmod.HEADS[task]
 assert plan['candidates'][0]['contrast']==(.25 if task=='3class' else 1.)
 assert plan['candidates'][0]['evidence_case']==('source_0' if task=='3class' else 'causal-kernel')
 assert plan['point']['method']==spec['method']


def workers_for(plan,infeasible):
 allocation=planmod.dispatch(plan);workers=[]
 for gpu in (0,1):
  rows=[]
  for i in allocation['batches_by_gpu'][str(gpu)]:
   if infeasible and i>=6:continue
   b=plan['batches'][i]
   rows.append(dict(index=i,candidate=b['setting']['id'],phase=b['phase'],n=sum(x is not None for x in b['items'])))
  workers.append(dict(gpu=gpu,assigned_batches=allocation['batches_by_gpu'][str(gpu)],batches=rows,status='complete',scientific_nominal_ineligible=infeasible))
 return workers


def test_scientific_nominal_rejection_completes_only_controls_not_data():
 _,plan,_=local_plan('3class');workers=workers_for(plan,True)
 merged=merge_worker_results(plan,workers,complete=True)
 assert [r['index'] for r in merged]==list(range(6))
 assert not any(r['phase']==planmod.DATA_PHASE for r in merged)
 workers[1]['scientific_nominal_ineligible']=False
 with pytest.raises(ValueError,match='All canonical'):merge_worker_results(plan,workers,complete=True)


def test_qualified_point_requires_every_image_and_cannot_omit_a_batch():
 _,plan,_=local_plan('4class');workers=workers_for(plan,False)
 assert len(merge_worker_results(plan,workers,complete=True))==len(plan['batches'])
 workers[0]['batches'].pop()
 with pytest.raises(ValueError,match='All canonical'):merge_worker_results(plan,workers,complete=True)


def test_plan_mutation_and_foreign_protected_parent_rejected():
 cap,plan,spec=local_plan('3class')
 broken=deepcopy(plan);broken['batches'][6]['items'][0]['expected_slot']=19
 with pytest.raises(ValueError):planmod.dispatch(broken)
 broken=deepcopy(spec);broken['parent_anchor_batch']['setting']['contrast']=1.
 with pytest.raises(ValueError,match='protected'):planmod.make_plan(cap,'3class',broken)


def test_next_wave_may_have_one_stopped_task_and_three_pending_points():
 p=dict(unit_point=[.5]*3,parameter_key=key('4class','source_0',[.5]*3),parameters=anchor('4class').to_dict(),evaluation_key='x',status='pending',objective=None)
 r=dict(schema='goal37_recurrence_native_candidates_v1',tasks={'3class':dict(context='source_0',candidates=[]),'4class':dict(context='source_0',candidates=[p])})
 assert builder.checked_requests(r)==1
 r['tasks']['4class']['candidates'][0]['objective']=0.
 with pytest.raises(ValueError,match='Pending'):builder.checked_requests(r)


def test_no_new_cpu_parity_can_be_claimed_from_old_t11_supplement():
 from tools.collect_goal37_recurrence import physical_reference
 import inspect
 s=inspect.getsource(physical_reference)
 assert 'Every new actual point AND protected anchor' in s
 assert 'K3_EXACT_CIRCUIT_BANK' not in s


def test_cpu_fixture_producer_keeps_both_slot_orders_dense_and_isolated():
 import decision.recurrence_interaction_validation as cpu
 import inspect
 s=inspect.getsource(cpu.prepare)
 assert "('ab',[physical,anchor])" in s and "('ba',[anchor,physical])" in s
 assert 'dense=True' in s and 'single_inputs(' in s
 assert "'no_human_inputs'" not in s  # metadata uses a keyword, never loads a table
 assert 'no_human_inputs=True' in s


def test_worker_publishes_nominal_gate_before_rendezvous_and_images():
 s=(ROOT/'behavioral/research/recurrence_interaction_gpu.py').read_text()
 assert s.index("write(folder/'nominal_gate.json'")<s.index("gates=[wait_file(")<s.index("for index in result['assigned_batches']:")
 assert "if not eligible and index>=6:continue" in s
 assert "SystemExit(0 if value['status']=='complete'" in s


def test_guard_only_rows_cannot_be_counted_as_full_stimulus_coverage():
 from behavioral.research.recurrence_interaction_validation import validate_rows
 _,plan,_=local_plan('3class')
 result=validate_rows([],plan,{},nominal_eligible=False)
 assert result['native_data_paths']==0 and result['full_presented_stimulus_coverage'] is False
 with pytest.raises(ValueError,match='infeasible'):validate_rows([dict(phase=planmod.DATA_PHASE)],plan,{},nominal_eligible=False)
