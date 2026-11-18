"""Synthetic scheduler admission/adapter checks; no actual fit or native calls."""
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tools import plan_joint_intrinsic_after_axes as plan


def saved(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return plan.pin(path)


def fixture(tmp_path):
    terminal = saved(tmp_path/"finished_request.json", {"native_request": {"schema":"old", "task":"4class"}})
    deferred = saved(tmp_path/"deferred.json", {"native_request": {"schema":"new", "task":"4class"}})
    execution = tmp_path/"execution"; execution.mkdir()
    deployment = saved(execution/"job/deployment.json", dict(status="exact_private_v1", submission=dict(version_number=1),
        job=dict(kernel_slug="owner/finished"), intrinsic_next_request=terminal, request=dict(task="4class")))
    inventory = saved(tmp_path/"inventory.json", dict(ref="owner/finished",version_number=1,session_status="COMPLETE",backup_complete=True,listing_stale=False,status="backed_up"))
    watch = saved(tmp_path/"watch.json", dict(ref="owner/finished",version=1,status="COMPLETE",backup_complete=True))
    history = dict(schema=plan.core.HISTORY_SCHEMA,task="4class",next_request=deferred,records=[],rounds=[dict(deployment=deployment,expected_request=terminal)])
    history_pin = saved(tmp_path/"history.json", history)
    advance = saved(tmp_path/"advance.json",dict(actual_history=history_pin,next_request=deferred))
    controller = saved(tmp_path/"controller.json",dict(pid=123456,finished_at="2026-11-18T00:00:00+00:00",submissions_performed=0,status="intrinsic_round_ingested",
        tasks={"4class":dict(stage="intrinsic_round_ingested",actual_advance=advance,policy_history=history_pin,terminal_watch=watch,terminal_inventory=inventory)}))
    live = saved(tmp_path/"liveness.json",dict(schema="local_controller_terminal_liveness_v1",pid=123456,alive=False,checked_at=datetime.now(timezone.utc).isoformat()))
    scan = plan.scan_execution_roots([execution],dict(plan.load(deferred)[1],_file_sha256=deferred["sha256"]))
    proof = dict(schema=plan.RECONCILIATION_SCHEMA,checked_at=datetime.now(timezone.utc).isoformat(),history=history_pin,deferred_request=deferred,
        status="terminal_known_job_and_scoped_no_submission",terminal_controller=controller,terminal_advance=advance,
        terminal_deployment=deployment,terminal_watch=watch,terminal_inventory=inventory,liveness_receipt=live,execution_scan=scan,known_pending_task_jobs=[])
    reg=dict(execution_scan_roots=[str(execution)])
    return history_pin,history,reg,proof


def reconcile_fixture(tmp_path, monkeypatch, mutate=None):
    hp,h,reg,proof=fixture(tmp_path)
    monkeypatch.setattr(plan,"pid_alive",lambda pid:False)
    if mutate:mutate(hp,h,reg,proof)
    return plan.reconcile(saved(tmp_path/"reconciliation.json",proof),reg,hp,h)


def test_exact_terminal_chain_preserves_old_request(tmp_path,monkeypatch):
    result=reconcile_fixture(tmp_path,monkeypatch)
    assert result[1]["native_request"]["schema"]=="new" and not result[3]["deferred_matches"]


@pytest.mark.parametrize("field",["terminal_controller","terminal_advance","terminal_watch","terminal_inventory","terminal_deployment","liveness_receipt"])
def test_any_changed_pin_rejects(tmp_path,monkeypatch,field):
    def mutate(hp,h,reg,p):Path(p[field]["path"]).write_text("{}",encoding="utf-8")
    with pytest.raises(ValueError,match="Changed pinned"):reconcile_fixture(tmp_path,monkeypatch,mutate)


@pytest.mark.parametrize("mutation",["stale","pending","wrong_request","wrong_history","scan_changed","live","alive_claim"])
def test_ambiguous_or_pending_states_never_clear(tmp_path,monkeypatch,mutation):
    hp,h,reg,p=fixture(tmp_path);monkeypatch.setattr(plan,"pid_alive",lambda pid:mutation=="live")
    if mutation=="stale":p["checked_at"]=(datetime.now(timezone.utc)-timedelta(minutes=6)).isoformat()
    if mutation=="pending":p["known_pending_task_jobs"]=["unknown"]
    if mutation=="wrong_request":p["deferred_request"]=p["terminal_advance"]
    if mutation=="wrong_history":p["history"]=p["terminal_advance"]
    if mutation=="scan_changed":p["execution_scan"]["files"]=[]
    if mutation=="alive_claim":
        live=plan.load(p["liveness_receipt"])[1];live["alive"]=True;p["liveness_receipt"]=saved(tmp_path/"alive.json",live)
    with pytest.raises(ValueError):plan.reconcile(saved(tmp_path/"proof.json",p),reg,hp,h)


@pytest.mark.parametrize("status",["prepared_local","exact_private_v1","push_response_ambiguous"])
def test_any_matching_deferred_deployment_blocks(tmp_path,monkeypatch,status):
    hp,h,reg,p=fixture(tmp_path);deferred=plan.load(h["next_request"])[1]
    saved(Path(reg["execution_scan_roots"][0])/"third/deployment.json",dict(status=status,intrinsic_next_request=h["next_request"],request=deferred["native_request"]))
    monkeypatch.setattr(plan,"pid_alive",lambda pid:False)
    p["execution_scan"]=plan.scan_execution_roots(reg["execution_scan_roots"],dict(deferred,_file_sha256=h["next_request"]["sha256"]))
    with pytest.raises(ValueError):plan.reconcile(saved(tmp_path/"proof.json",p),reg,hp,h)


def test_ambiguous_intent_detected_by_native_hash(tmp_path):
    root=tmp_path/"jobs";root.mkdir();deferred=dict(native_request={"task":"4class"})
    saved(root/"push-intent.json",dict(sha256=plan.core.digest(deferred["native_request"])))
    assert len(plan.scan_execution_roots([root],deferred)["deferred_matches"])==1


def test_nested_or_missing_scan_roots_reject(tmp_path):
    nested=tmp_path/"sub";nested.mkdir()
    for roots in ([tmp_path,nested],[tmp_path/"absent"],[]):
        with pytest.raises(ValueError):plan.scan_execution_roots(roots,dict(native_request={}))


@pytest.mark.parametrize("module",[plan.core,plan.exploratory])
def test_exactly_one_branch_edit_and_explicit_new_emitter(module):
    ns,receipt=plan.clone_plan(module,True)
    assert receipt["exact_replacements"]==1 and receipt["before"]=="if promising:"
    assert ns["_emit"].__globals__["__file__"]==plan.__file__
    if module is plan.exploratory:
        closure=inspect.getclosurevars(ns["_plan"]).nonlocals
        assert closure["namespace"] is ns and closure["raw_plan"].__globals__ is ns
        assert "review_promotion" in ns and ns["MODE"]==plan.exploratory.MODE


@pytest.mark.parametrize("count",[0,2])
def test_changed_branch_boundary_rejects(monkeypatch,count):
    original=inspect.getsource(plan.core._plan)
    changed=original.replace("    if promising:\n","    if something_else:\n")
    if count==2:changed=original+"\n    if promising:\n        pass\n"
    monkeypatch.setattr(plan.inspect,"getsource",lambda fn:changed)
    with pytest.raises(ValueError,match="one exact"):plan.clone_plan(plan.core,True)


def mock_plan_namespace(module,defer,pending=False,plateau=0):
    ns,proof=plan.clone_plan(module,defer)
    calls=[]
    head="working_head_sha256" if module is plan.exploratory else "selected_head_sha256"
    lock={head:"head","DT_offset_s":.4,"old_failed_qualification":{},"working_R3_endpoints":{},"original_R3_endpoints":{}}
    rows=[dict(key="center",id="center",coordinates=[0]*4,repeat_ids=[0],point_guard_noninferiority=True,score="center",parameters={},metadata={})]
    rows += [dict(key=str(i),id=str(i),coordinates=[int(j==i) for j in range(4)],repeat_ids=[0],point_guard_noninferiority=False,score=str(i),parameters={"axis":i},metadata={}) for i in range(4)]
    scores={r["key"]:{"objective":{"J":1.5 if r["key"]=="center" else 1.4},"residuals":{"normalized_accuracy":[1.5],"normalized_DT":[.5]}} for r in rows}
    ns.update(_pending=lambda *a:([],[{"key":"pending","repeat_ids":[0,1,2]}] if pending else [],[]),checked=lambda x:scores[x],
        _R3_noise=lambda *a:([],[]),write_new=lambda *a:{"path":"RAM","sha256":"a"*64},
        bayes=SimpleNamespace(observation_from_score=lambda *a,**kw:{}),
        _request=lambda *a,**kw:(calls.append(kw["kind"]) or {"kind":kw["kind"]}),
        local=SimpleNamespace(PRIMARY=(1,2,3,4),SCOPE="scope",fit_linear_response=lambda *a,**kw:{"status":"identified_linear_response"},
            propose_local_step=lambda *a,**kw:{"proposal":{"coordinates":[.3]*4},"anchor_J":1.5,"predicted_J":1.2}))
    state=dict(records=rows,rounds=[],plateau_rounds=plateau,trust_radius=1.,next_request={"path":"OLD_PENDING"})
    return ns,lock,state,calls


@pytest.mark.parametrize("module",[plan.core,plan.exploratory])
def test_only_greedy_axis_priority_is_deferred(module):
    ns,lock,state,calls=mock_plan_namespace(module,False)
    result,_=ns["_plan"]({},lock,{}, {},state,{},Path("RAM"));assert result["kind"]=="paired_intrinsic_R3_confirmation"
    ns,lock,state,calls=mock_plan_namespace(module,True);before=deepcopy(state)
    result,decision=ns["_plan"]({},lock,{"margins":{"accuracy":1.}}, {},state,{},Path("RAM"))
    assert result["kind"]=="focused_intrinsic_R1_step" and state==before
    if module is plan.exploratory:assert decision["original_and_working_promotion_guards_required"] and decision["head_noninferiority_qualified"] is False


@pytest.mark.parametrize("pending,plateau,status",[(True,0,"await_registered_intrinsic_R3"),(False,2,"two_actual_nonimproving_intrinsic_proposals_require_bottleneck_review")])
def test_pending_and_plateau_priorities_preserved(pending,plateau,status):
    ns,lock,state,calls=mock_plan_namespace(plan.core,True,pending,plateau)
    result,decision=ns["_plan"]({},lock,{}, {},state,{},Path("RAM"));assert result is None and decision["status"]==status and calls==[]


def test_registration_rejects_source_pin_change(tmp_path):
    doc=dict(schema=plan.REGISTRATION_SCHEMA,status="registered_prospectively",scope=plan.core.local.SCOPE,
        initial_axis_R3_trigger=2,GP_minimum_distinct_R1=6,confidence_in_cost=False,all_five_guards_R3_HH_R10_unchanged=True,accepted=False,
        scheduler_source=plan.pin(plan.__file__),policy_source=plan.pin(plan.policy.__file__),
        scope_limitations="Project envelope only; terminal zero-autosubmit controller plus fresh PID and scoped artifact scan; no global remote absence claim")
    path=tmp_path/"registration.json";saved(path,doc);plan.registration(path)
    doc["scheduler_source"]["sha256"]="0"*64;saved(path,doc)
    with pytest.raises(ValueError,match="source pin"):plan.registration(path)


@pytest.mark.parametrize("clear_pending,authorized",[(False,True),(True,True),(False,False)])
def test_prepare_never_silently_clears_pending_or_rewrites_history(tmp_path,monkeypatch,clear_pending,authorized):
    original=dict(schema=plan.core.HISTORY_SCHEMA,task="4class",bridge_lock={"path":"lock","sha256":"a"*64},
        records=[],rounds=[],trust_radius=1.,plateau_rounds=0,next_request={"path":"OLD","sha256":"b"*64})
    hp=saved(tmp_path/"history.json",original);state=deepcopy(original);captured={}
    monkeypatch.setattr(plan,"registration",lambda value:({"path":"registration"},{"execution_scan_roots":[]}))
    monkeypatch.setattr(plan.core,"_read_lock",lambda value:({}, {}, {}, {}))
    monkeypatch.setattr(plan.core,"_history",lambda *args:(hp,state,{}))
    monkeypatch.setattr(plan,"reconcile",lambda *args:({}, {}, {}, {}))
    monkeypatch.setattr(plan,"recompute_reviews",lambda *args:{})
    monkeypatch.setattr(plan.policy,"decide_initial_axis_deferral",lambda *args,**kwargs:dict(defer_initial_axis_R3_backlog=authorized,reason="synthetic",deferred_keys=["axis"]))
    monkeypatch.setattr(plan,"validate_envelope",lambda *args,**kwargs:[])
    def wrapped(*args,**kwargs):
        candidate=args[4];assert candidate["next_request"]==original["next_request"]
        if clear_pending:candidate["next_request"]=None
        return {"synthetic":True},{"status":"synthetic"}
    def emit(output,lock,derived,envelope,decision,**kwargs):captured.update(history=deepcopy(derived),decision=decision);return {"path":"RAM"}
    monkeypatch.setattr(plan,"clone_plan",lambda *args:({"_plan":wrapped,"_emit":emit},{"exact_replacements":1}))
    monkeypatch.setattr(plan,"load",lambda value:(hp,original) if value in (hp["path"],hp) else (value,{}))
    if clear_pending or not authorized:
        with pytest.raises(ValueError):plan._prepare("registration","proof",hp["path"],Path("RAM_joint_scheduler_output_never_created"))
        assert not captured
    else:
        plan._prepare("registration","proof",hp["path"],Path("RAM_joint_scheduler_output_never_created"))
        assert captured["history"]["next_request"]==original["next_request"]
        assert captured["history"]["alternative_scheduler"]["deferred_status"]=="deferred_not_submitted"
        assert captured["history"]["records"]==original["records"] and captured["history"]["rounds"]==original["rounds"]
    assert json.loads(Path(hp["path"]).read_text())==original and state==original


def envelope_case(monkeypatch,*,new=False):
    from tools.filtered_wang_native import zero_gain_spec
    module=plan.core;center=module.SynapticCircuit().to_dict();spec=zero_gain_spec(4)
    registry=module._registry_for(center,spec,"4class")
    point=[.3,.4,.2,.1] if new else [0.,0.,0.,1.]
    parameters=module._physical(registry,point)
    lp={"path":"lock","sha256":"a"*64};rp={"path":"registry","sha256":"b"*64}
    lock=dict(selected_head_sha256="c"*64,target_sha256="d"*64,parameter_registry=rp,
        current_intrinsic_parameters=center,selected_class_gain_spec=spec)
    trials=[dict(id="reference-selected-head",parameters=center,repeat_ids=[0] if new else [0,1,2],
        thresholds_hz=[25.],threshold_hz=25.,class_gain_spec=spec),
        dict(id="candidate",parameters=parameters,repeat_ids=[0] if new else [0,1,2],thresholds_hz=[25.],threshold_hz=25.,class_gain_spec=spec)]
    envelope=dict(schema=module.NEXT_SCHEMA,kind="focused_intrinsic_R1_step" if new else "paired_intrinsic_R3_confirmation",task="4class",scope=module.local.SCOPE,
        bridge_lock=lp,selected_head_sha256=lock["selected_head_sha256"],target_sha256=lock["target_sha256"],registry=rp,accepted=False,final_identity_locked=False,
        native_request=dict(schema=module.NATIVE_SCHEMA,trials=trials),points=[dict(id="candidate",parameters=parameters,coordinates=point)],diagnostics=dict(predicted_improvement=.1))
    record=dict(key="axis",id="initial_primary_axes_R1-axis",repeat_ids=[0],parameters=parameters,class_gain_spec=spec,
        coordinates=point,point_guard_noninferiority=False)
    state=dict(task="4class",records=[] if new else [record])
    monkeypatch.setattr(module,"_native_ancestry",lambda *args:None)
    return module,envelope,lp,lock,registry,state


def test_exact_guard_failing_axis_R3_envelope_passes(monkeypatch):
    args=envelope_case(monkeypatch)
    assert plan.validate_envelope(*args,deferred_keys=["axis"])==[0.,0.,0.,1.0000000000000009]


@pytest.mark.parametrize("mutation",["kind","head","target","registry","tier","extra_arm","class_gain","reference","point","unlisted","guard_pass"])
def test_unrelated_or_changed_deferred_envelope_rejects(monkeypatch,mutation):
    module,e,lp,l,r,h=envelope_case(monkeypatch);keys=["axis"]
    if mutation=="kind":e["kind"]="initial_primary_axes_R1"
    if mutation=="head":e["selected_head_sha256"]="other"
    if mutation=="target":e["target_sha256"]="other"
    if mutation=="registry":e["registry"]={"path":"other","sha256":"e"*64}
    if mutation=="tier":e["native_request"]["trials"][1]["repeat_ids"]=[0]
    if mutation=="extra_arm":e["native_request"]["trials"].append(deepcopy(e["native_request"]["trials"][1]))
    if mutation=="class_gain":e["native_request"]["trials"][1]["class_gain_spec"]={}
    if mutation=="reference":e["native_request"]["trials"][0]["parameters"]={}
    if mutation=="point":e["points"][0]["coordinates"]=[0]*4
    if mutation=="unlisted":keys=[]
    if mutation=="guard_pass":h["records"][0]["point_guard_noninferiority"]=True
    with pytest.raises(ValueError):plan.validate_envelope(module,e,lp,l,r,h,deferred_keys=keys)


def test_positive_novel_bounded_R1_required(monkeypatch):
    module,e,lp,l,r,h=envelope_case(monkeypatch,new=True)
    plan.validate_envelope(module,e,lp,l,r,h)
    h["records"]=[dict(repeat_ids=[0],parameters=e["points"][0]["parameters"],class_gain_spec=l["selected_class_gain_spec"],coordinates=e["points"][0]["coordinates"])]
    with pytest.raises(ValueError,match="novel"):plan.validate_envelope(module,e,lp,l,r,h)
    h["records"]=[];e["diagnostics"]["predicted_improvement"]=0
    with pytest.raises(ValueError,match="positive"):plan.validate_envelope(module,e,lp,l,r,h)


def test_thread_and_time_limit_wrapper_restored_without_fit(monkeypatch):
    from tools import cpu_fit_slots
    calls=[]
    @contextmanager
    def slot(root,**kwargs):calls.append((root,kwargs));yield
    monkeypatch.setattr(cpu_fit_slots,"reserve",slot)
    def fake(*args,**kwargs):return kwargs
    monkeypatch.setattr(plan.core.local,"linprog",fake)
    with plan.fitting_runtime() as runtime:
        result=plan.core.local.linprog("unchanged_objective",options={"presolve":True})
        assert result["options"]==dict(presolve=True,threads=1,time_limit=120.)
        assert runtime["HiGHS_threads"]==1 and len(runtime["solver_calls"])==1
    assert plan.core.local.linprog is fake and calls[0][0]==plan.ROOT.parent/"work/cpu_fit_slots"
