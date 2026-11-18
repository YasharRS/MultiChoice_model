"""Fabricated small linear responses only; never fit actual human/native data."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import json

import pytest
from tools import plan_parallel_K3_class_strength as plan


def case():
    registry=plan.local.parameter_registry("3class","bridge")
    meta=dict(schema=plan.local.MEASUREMENT_SCHEMA,actual_native_measurement=True,native_validated=True,
        native_controls_eligible=True,synthetic=False,fantasy=False,task="3class",scope=plan.local.SCOPE,
        target_sha256="a"*64,protocol_sha256="b"*64,geometry_sha256="c"*64,bridge_sha256="d"*64,
        native_validation_sha256="e"*64,neurons=3000,stimulus_duration_ms=500.,threshold_hz=25.,
        repeat_ids=[0],residual_normalization="registered_margins")
    items={}
    for i,x in enumerate(([0.,0.],[1.,0.],[0.,1.])):
        acc=3.-.1*x[0]-x[1]
        score=dict(objective=dict(J=acc),residuals=dict(normalized_accuracy=[acc]*15,normalized_DT=[.3]*15),
            metrics=dict(accuracy_mae=acc*.08,choice_jsd=acc*.1,max_response_bias=acc*.1,tie_fraction=0.,timeout_fraction=0.))
        items[str(i)]=dict(record=dict(key=str(i),coordinates=x,repeat_ids=[0],metadata=deepcopy(meta),
                                      point_guard_noninferiority=True),score=score)
    history=dict(task="3class",scope=plan.local.SCOPE,next_request=None,plateau_rounds=0,trust_radius=1.,
                 records=[item["record"] for item in items.values()],rounds=[dict(native_bank={"path":"actual_bank","sha256":"a"*64})])
    auth=dict(history=history,actual=items)
    lock=dict(geometry=dict(total_neurons=3000),native_protocol=dict(stimulus_duration_ms=500.,threshold_hz=25.),DT_slope=1.)
    target=dict(task="3class")
    return auth,({},target,lock,registry,None,None,None)


def test_known_linear_probe_is_novel_bounded_and_prediction_only():
    auth,state=case();before=deepcopy(auth)
    with plan.numerical_runtime():
        fitted,proposal,traces,radius=plan.plan_authenticated(auth,state)
    assert fitted["rank"]==2 and fitted["actual_measurements"]==3
    assert proposal["proposal"]["coordinates"]==pytest.approx([1.,2.])
    assert proposal["predicted_J"]==pytest.approx(.9)
    assert proposal["penalized_planning_objective"]==pytest.approx(.92)
    assert proposal["predictions_are_not_results"] and proposal["actual_objective_changed"] is False
    assert radius==1. and auth==before
    v=[proposal["proposal"]["parameters"][n] for n in state[3]["relative_class_log_gain"]["names"]]
    logs=plan.local.class_log_gains(v)
    assert sum(logs)==pytest.approx(0.) and max(abs(u) for u in logs)<=.25
    assert [t["all_five_point_guards_nonworse_against_both"] for t in traces]==[False,False,True]


def test_actual_R3_is_not_a_fourth_R1_coordinate():
    auth,state=case();item=deepcopy(auth["actual"]["2"]);item["record"].update(key="R3",repeat_ids=[0,1,2])
    auth["actual"]["R3"]=item
    with plan.numerical_runtime():fitted,_,_,_=plan.plan_authenticated(auth,state)
    assert fitted["actual_measurements"]==3 and len(fitted["measured_coordinates"])==3


@pytest.mark.parametrize("change",["extra_R1","duplicate","rank_deficient","pending","plateau","old_clock","different_task"])
def test_wrong_or_incomplete_design_fails_before_a_probe(change):
    auth,state=case()
    if change=="extra_R1":auth["actual"]["extra"]=deepcopy(auth["actual"]["1"])
    if change=="duplicate":auth["actual"]["2"]["record"]["coordinates"]=[1.,0.]
    if change=="rank_deficient":auth["actual"]["2"]["record"]["coordinates"]=[2.,0.]
    if change=="pending":auth["history"]["next_request"]={"path":"pending","sha256":"a"*64}
    if change=="plateau":auth["history"]["plateau_rounds"]=2
    if change=="old_clock":state[2]["native_protocol"]["threshold_hz"]=20.
    if change=="different_task":state[1]["task"]="4class"
    with pytest.raises(ValueError):plan.plan_authenticated(auth,state)


def test_separate_accuracy_guard_cannot_be_hidden_in_old_four_guard_flags():
    auth,state=case()
    # The best J point has a worse accuracy MAE; old four-guard flag remains True.
    auth["actual"]["2"]["score"]["metrics"]["accuracy_mae"]=.5
    with pytest.raises(ValueError,match="all five"):
        plan.plan_authenticated(auth,state)


def test_pending_or_measured_optimum_is_not_hand_tweaked_or_relabelled():
    auth,state=case()
    with plan.numerical_runtime():
        with pytest.raises(ValueError,match="No positive"):
            plan.plan_authenticated(auth,state,pending=[[1.,2.]])


def test_draft_registration_rejects_before_authentication_or_fitting(monkeypatch,tmp_path):
    reg=dict(schema=plan.SCHEMA,status="draft_not_authorized_for_actual_planning")
    monkeypatch.setattr(plan.frozen,"_load",lambda value:({},reg))
    def forbidden(*args,**kwargs):raise AssertionError("Draft must reject before authentication or fit")
    monkeypatch.setattr(plan.route,"_authenticate",forbidden)
    monkeypatch.setattr(plan,"numerical_runtime",forbidden)
    with pytest.raises(ValueError,match="sealed prospective"):
        plan.prepare("draft.json",tmp_path/"new")


def test_runtime_uses_same_native_slots_and_restores_solver_after_failure(monkeypatch):
    from tools import monitor_intrinsic_filtered_wang as monitor
    calls=[]
    @contextmanager
    def slot(factory,root):calls.append(str(root));yield
    monkeypatch.setattr(monitor,"numerical_slot",slot)
    def solver(*args,**kwargs):return kwargs
    monkeypatch.setattr(plan.local,"linprog",solver)
    with pytest.raises(RuntimeError,match="intentional"):
        with plan.numerical_runtime() as runtime:
            value=plan.local.linprog("same_objective",options={"presolve":True})
            assert value["options"]==dict(presolve=True,threads=1,time_limit=120.)
            assert runtime["maximum_simultaneous_fitters"]==2
            raise RuntimeError("intentional")
    assert plan.local.linprog is solver
    assert calls==[str(plan.ROOT.parent/"work/native_intrinsic_observer_coordination")]


def test_standard_envelope_keeps_intrinsics_and_zero_reference_fixed():
    from decision.synaptic_precision import SynapticCircuit
    from tools.filtered_wang_native import zero_gain_spec
    auth,state=case();state[1]["target_sha256"]="a"*64
    intrinsic=SynapticCircuit().to_dict();state[2]["intrinsic_parameters"]=intrinsic
    template=dict(schema="wang_accuracy_dt_native_requests_v1",task="3class",phase="all",
                  trials=[dict(parameters=intrinsic,class_gain_spec=zero_gain_spec(3))])
    envelope=plan.frozen._request(template,"3class",state[1],state[3],[1.,2.],[0],kind="focused_R1_step",
        diagnostics=dict(anchor_J=2.,predicted_J=.9,predicted_improvement=1.1))
    coords,repeats=plan.route._native_request(envelope,state,template)
    assert list(coords)==[1.,2.] and repeats==[0] and envelope["kind"]=="focused_R1_step"
    assert envelope["native_request"]["trials"][0]["class_gain_spec"]==zero_gain_spec(3)
    assert all(t["parameters"]==intrinsic for t in envelope["native_request"]["trials"])
    assert envelope["accepted"] is False and envelope["actual_native_measurements_required"] is True
    json.dumps(envelope,allow_nan=False)
