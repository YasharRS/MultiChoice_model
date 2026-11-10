"""Hash-pinned derivation of the recurrence block's unchanged native stepping."""
from pathlib import Path
import ast
import hashlib

PARENT = "behavioral/research/column_joint_gpu.py"
PARENT_SHA256 = "14805aea9c56e27c230001495a559623d1892c86ebd48a4b44a97eca9276f72f"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Pinned derivation fragment changed: " + old[:80])
    return text.replace(old, new)


def worker(root):
    root = Path(root)
    source = (root / PARENT).read_text(encoding="utf-8")
    if hashlib.sha256((root / PARENT).read_bytes()).hexdigest() != PARENT_SHA256:
        raise ValueError("Do not derive from a changed native stepping parent")
    source = source.replace("column_joint", "recurrence_interaction")
    source = source.replace("two_gpu_precontrast_recurrence_interaction_v1", "two_gpu_goal37_recurrence_interaction_v1")
    source = replace_once(source, "    if complete and (seen!=set(range(len(plan['batches']))) or any(w['status']!='complete' for w in workers)):\n", "    infeasible=any(w.get('scientific_nominal_ineligible',False) for w in workers)\n    expected=set(range(6 if infeasible else len(plan['batches'])))\n    if complete and (seen!=expected or any(w['status']!='complete' for w in workers) or len({w.get('scientific_nominal_ineligible',False) for w in workers})!=1):\n")
    source = replace_once(source, "        times=[]\n", """        parent_index=allocation['parent_anchor_batch_index']
        parent_record=evaluate(parent_index,folder/'replay_parent')
        write(folder/'replay_parent.json',parent_record)
        # Every device proves the protected current head AND kinetics. These
        # technical paths never become extra observations or repetitions.
        for device in (0,1):wait_file(root/'parallel_workers'/f'gpu{device}'/'replay_parent.json',deadline)
        nominal_index=4+gpu
        nominal=evaluate(nominal_index,folder/'nominal_control')
        with np.load(folder/'nominal_control/selected_readout.npz',allow_pickle=False) as a:
            selected={n:a[n].copy() for n in a.files}
        from behavioral.research.control_eligibility import preferred_response
        if gpu==0:
            nominal_gate=dict(background_crossings=int(np.count_nonzero(~selected['timeout'])))
        else:
            nominal_gate=dict(preferred=preferred_response(plan['batches'][nominal_index]['items'],selected['choice'],cfg.n_choices))
        write(folder/'nominal_gate.json',dict(gpu=gpu,parameter_key=plan['point']['parameter_key'],**nominal_gate))
        # Publish BEFORE rendezvous, including scientific failures. A failed
        # nominal must not strand the other worker or trigger technical retry.
        gates=[wait_file(root/'parallel_workers'/f'gpu{device}'/'nominal_gate.json',deadline) for device in (0,1)]
        gates=[read(root/'parallel_workers'/f'gpu{device}'/'nominal_gate.json') for device in (0,1)]
        if any(g['parameter_key']!=plan['point']['parameter_key'] for g in gates):raise ValueError('Nominal point changed across workers')
        eligible=gates[0]['background_crossings']<=1 and gates[1]['preferred']['eligible']
        result['scientific_nominal_ineligible']=not eligible
        result['nominal_controls']=dict(background_crossings=gates[0]['background_crossings'],preferred=gates[1]['preferred'])
        write(folder/'result.json',result)
        times=[]
""")
    source = replace_once(source, "        for index in result['assigned_batches']:\n", "        for index in result['assigned_batches']:\n            if not eligible and index>=6:continue\n")
    source = replace_once(source, "            else:record=evaluate(index,target)\n", "            elif index==parent_index:\n                shutil.copytree(folder/'replay_parent',target);record=dict(parent_record,technical_parent_reused=True)\n            elif index==nominal_index:\n                shutil.copytree(folder/'nominal_control',target);record=dict(nominal,nominal_precheck_reused=True)\n            else:record=evaluate(index,target)\n")
    source = replace_once(source, "    varied_inputs=job.get('varied_sensory_parameters',['relative_class_columns','gain','contrast'])\n    changes_connector='relative_class_columns' in varied_inputs\n", "    varied_inputs=job.get('varied_sensory_parameters',[])\n    changes_connector=False\n")
    source = source.replace("job.get('recurrent_fitting') is not False", "job.get('recurrent_fitting') is not True")
    source = source.replace("precontrast_recurrence_interaction_fixed_intrinsic_v1", "three_coordinate_recurrence_interaction_v37")
    source = source.replace("recurrent_fitting=False,coupling_fitting=changes_connector", "recurrent_fitting=True,coupling_fitting=False")
    source = replace_once(source, "        result['trial_count']=sum(b['n'] for b in result['batches']);report['gpu_validation']=read(root/'gpu_validation/report.json')\n", "        result['trial_count']=sum(b['n'] for b in result['batches']);report['gpu_validation']=read(root/'gpu_validation/report.json')\n        result['scientific_nominal_ineligible']=workers[0]['scientific_nominal_ineligible']\n        result['scientific_status']='native_control_infeasible' if result['scientific_nominal_ineligible'] else 'native_paths_complete'\n        result['actual_native_image_paths']=sum(b['n'] for b in result['batches'] if b['phase']==DATA_PHASE)\n        report['scientific_status']=result['scientific_status']\n")
    ast.parse(source)
    return source


def verify(root):
    root = Path(root)
    actual = root / "behavioral/research/recurrence_interaction_gpu.py"
    if actual.read_text(encoding="utf-8") != worker(root):
        raise ValueError("Native recurrence source is not the declared pinned derivation")
    for relative,expected in (("behavioral/research/recurrence_interaction_validation.py",validation(root)),("tools/collect_goal37_recurrence.py",collector(root))):
        if (root/relative).read_text(encoding='utf-8')!=expected:
            raise ValueError('Independent recurrence source derivation differs: '+relative)
    return dict(status="verified", parent_path=PARENT, parent_sha256=PARENT_SHA256,
                derived_sha256=hashlib.sha256(actual.read_bytes()).hexdigest(),
                changes=["explicit three-coordinate ownership", "unchanged sensory input",
                         "both-device selected-parent replay", "nominal scientific gate before images"])


def validation(root):
    source=(Path(root)/'behavioral/research/joint_intrinsic_image_validation.py').read_text(encoding='utf-8')
    source=source.replace('joint_intrinsic_image_gpu','recurrence_interaction_gpu').replace('joint_intrinsic_image_plan','recurrence_interaction_plan')
    source=source.replace('def validate_rows(rows,plan,policy):','def validate_rows(rows,plan,policy,nominal_eligible=True):')
    source=replace_once(source,"    expected={(b['setting']['id'],i['index'],i['repeat']):", "    if not nominal_eligible:\n        require(not any(r['phase']==DATA_PHASE for r in rows),'Scientifically infeasible point cannot have canonical image paths')\n        return dict(status='native_control_infeasible',native_data_paths=0,full_presented_stimulus_coverage=False)\n    expected={(b['setting']['id'],i['index'],i['repeat']):")
    return source


def replace_function(source,name,new):
    tree=ast.parse(source)
    node,=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name]
    lines=source.splitlines(keepends=True)
    return ''.join(lines[:node.lineno-1])+new.rstrip()+'\n'+''.join(lines[node.end_lineno:])


def collector(root):
    root=Path(root)
    path=root/'tools/collect_column_joint_native.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='e7dd2eb30b89d7a75a9dd3b25c40273001a3bdfdd08bb6836041fb304d24fb59':
        raise ValueError('Pinned independent collector parent changed')
    source=path.read_text(encoding='utf-8')
    first_end=source.index('"""',3)+3
    source='"""Independent full-noisy exact-input recurrence-block native verification.\n\nNominal-ineligible points preserve validated controls with zero image paths and\nno objective. Eligible points require every540/720 original noisy image. No human\noutcomes, fitting, simulation, promotion or Ax updates occur in this collector.\n"""'+source[first_end:]
    source=replace_once(source,"from behavioral.research.column_joint import (\n    BACKEND, DATA_PHASE, PARENT_PHASE, EvidenceCapsule, batch_input, dispatch,\n    make_plan, metadata_capsule,\n)","from behavioral.research.recurrence_interaction_plan import (\n    BACKEND, DATA_PHASE, PARENT_PHASE, load_capsule as EvidenceCapsule, dispatch, make_plan,\n)\nfrom behavioral.research.recurrence_interaction_input import batch_input,metadata_capsule")
    source=source.replace('from behavioral.research.column_joint_gpu import','from behavioral.research.recurrence_interaction_gpu import')
    source=source.replace('verified_precontrast_column_joint_ownTRAIN_R1_v1','verified_goal37_recurrence_interaction_full_noisy_R1_v1')
    source=replace_function(source,'design_requests','''def design_requests(job,capsule,plan,fold):
    point=job['recurrence_interaction_design']
    require(point==plan['point'] or all(point[n]==plan['point'][n] for n in plan['point'] if n!='schema'), 'Three-coordinate prospective point differs')
    require(plan['coverage']['image_indices']==list(range(180*job['n_choices'])) and plan['coverage']['native_repeats_per_image']==1 and plan['coverage']['full_presented_stimulus_coverage'] is True, 'Full original presented noisy path plan required')
    return {plan['candidates'][0]['id']:point}
''')
    source=replace_function(source,'physical_reference','''def physical_reference(job,plan,cfg,source_root):
    base=source_root/job['synaptic_CPU_reference']['relative_directory']
    index,task=load_index(base,cfg.n_choices)
    require(sha(base/'index.json')==job['CPU_portable_index_sha256'] and index['original_report']['sha256']==job['synaptic_CPU_reference']['manifest_sha256'],'Exact newly registered CPU fixture required')
    registered=[parameters for case in task['cases'].values() for parameters in case['parameters']]
    require(all(c['circuit'] in registered for c in [*plan['candidates'],plan['parent_candidate']]),'Every new actual point AND protected anchor requires exact deterministic CPU/CUDA fixture')
    return base,index,task,None
''')
    source=source.replace('"behavioral/research/column_joint.py", "behavioral/research/column_joint_input.py",','"behavioral/research/recurrence_interaction_domain.py", "behavioral/research/recurrence_interaction_input.py",')
    source=source.replace('"behavioral/research/column_joint_plan.py", "behavioral/research/column_joint_gpu.py",','"behavioral/research/recurrence_interaction_plan.py", "behavioral/research/recurrence_interaction_gpu.py",')
    source=source.replace('job["recurrent_fitting"] is False','job["recurrent_fitting"] is True').replace('report["recurrent_fitting"] is False','report["recurrent_fitting"] is True')
    source=replace_once(source,'and design["jobs"][name] == dict(spec=job["column_joint_spec"],\n                                                 point_requests=job["column_joint_requests"]),','and job.get("current_recurrence_interaction_v37") is True\n                and design["jobs"][name] == job["recurrence_interaction_design"],')
    source=source.replace('job["column_joint_spec"]','job["recurrence_interaction_design"]')
    source=replace_once(source,'        rows = {candidate: [] for candidate in requests}\n','        scientific_infeasible=report["result"]["scientific_nominal_ineligible"]\n        require(type(scientific_infeasible) is bool,"Explicit nominal feasibility flag required")\n        rows = {candidate: [] for candidate in requests}\n')
    source=replace_once(source,'        for batch in plan["batches"]:\n            slots, decoded, anchor = verify_batch', '        for batch in plan["batches"]:\n            if scientific_infeasible and batch["index"]>=6:continue\n            slots, decoded, anchor = verify_batch')
    source=replace_once(source,'            require([row["index"] for row in endpoints] == sorted(expected_images)\n', '            require([row["index"] for row in endpoints] == ([] if scientific_infeasible else sorted(expected_images))\n')
    start=source.index('            entries.append(dict(task=task, context="source_0", job=name, candidate=candidate,')
    end=source.index('        job_proof = dict(',start)
    source=source[:start]+'''            eligible=bool(background<=1 and preferred['eligible'])
            require(eligible is not scientific_infeasible,'Scientific nominal flag disagrees with independently decoded controls')
            point=plan['point']
            entries.append(dict(task=task,context='source_0',job=name,candidate=plan['candidates'][0],
                kinetic_point=point,recurrence_point=point,parameter_key=point['parameter_key'],
                unit_point=point['unit_point'],method=point['method'],evaluation_key=key,
                parameters=request['parameters'],endpoint_path=str(endpoint),endpoint_sha256=sha(endpoint),
                image_indices=[] if scientific_infeasible else expected_images,expected_image_indices=expected_images,
                native_paths=len(endpoints),expected_native_paths=plan['coverage']['native_data_paths'],native_repeats_per_image=1,background_crossings=background,
                preferred_control=preferred,readout_eligible=eligible,objective=None,
                status='native_control_infeasible' if scientific_infeasible else 'native_paths_verified',
                human_supervised_connector=task=='3class',connector_weights_changed=False,
                sensory_event_precision_changed=False,full_presented_stimulus_coverage=not scientific_infeasible,
                final_R10_confirmation=False))
''' + source[end:]
    source=replace_once(source,'                  protocol=bind(PROTOCOL), collector=bind(__file__), jobs=job_proofs, candidates=entries,','                  protocol=bind(PROTOCOL), collector=bind(__file__), jobs=job_proofs, candidates=entries,\n                  registration=design["bindings"]["objective_registration"],requests=design["bindings"]["requests"],\n                  collector_source_sha256={n:sha(ROOT/n) for n in SOURCE_BINDINGS},')
    source=replace_once(source,'OUTPUT = "human_outputs/"','from behavioral.research.goal32_native_objective import NATIVE_SOURCES\nOUTPUT = "human_outputs/"\nSOURCE_BINDINGS=tuple(dict.fromkeys((*NATIVE_SOURCES,"behavioral/research/recurrence_interaction_domain.py","behavioral/research/recurrence_interaction_plan.py","behavioral/research/recurrence_interaction_input.py","behavioral/research/recurrence_interaction_gpu.py","behavioral/research/recurrence_interaction_validation.py","decision/recurrence_interaction_validation.py","tools/recurrence_interaction_source.py","tools/collect_goal37_recurrence.py")))')
    # The same protected current anchor must replay on both physical devices.
    source=replace_once(source,'        cpu_cuda_gate(inv, job, worker, compiled, reference)\n','''        cpu_cuda_gate(inv, job, worker, compiled, reference)
        pbatch=plan['batches'][allocation['parent_anchor_batch_index']]
        ppath=folder+'replay_parent/'
        pmeta=inv.json(ppath+'batch.json')
        require(all(pmeta[n]==pbatch[n] for n in ('index','phase','setting','items')),'Selected anchor canonical program differs')
        praw=arrays(inv.get(ppath+'activity.npz'))
        pe,pg,_,pp,ps,_=batch_input(EvidenceCapsule(Path(job['evidence_origin_manifest']).parent,job['evidence_capsule']['manifest_sha256'],job['tasks'][0],job['expected_checkpoint_sha256'][job['tasks'][0]]),pbatch,cfg)
        anchor=job['parent_anchor']
        checks_parent=compare_fixed_parent(arrays(source_root/anchor['relative_path']),praw,pe,pg)
        require(sha(source_root/anchor['relative_path'])==anchor['sha256'] and inv.json(ppath+'fixed_parent_verification.json')==dict(status='verified',checks=checks_parent,anchor_sha256=anchor['sha256'],technical_anchor_not_a_scored_new_trial=True),'Both physical devices must reproduce the exact protected old raw anchor')
        receipt=pmeta['runtime_argument_receipt'];require(sha(inv.get(OUTPUT+receipt['relative_path']))==receipt['sha256'],'Selected anchor actual argument receipt changed')
        verify_argument_receipt(inv,OUTPUT+receipt['relative_path'],[pp.to_dict()]*20,ps)
''')
    # No human data may be read by this collector, including the request file.
    source=replace_once(source,'    design = read(design_spec["path"])\n', '''    design = read(design_spec["path"])
    require(design['schema']=='goal37_recurrence_native_design_v1' and bind(design['bindings']['objective_registration']['path'])==design['bindings']['objective_registration'] and bind(design['bindings']['requests']['path'])==design['bindings']['requests'],'Prospective recurrence registration/request bindings changed')
''')
    ast.parse(source)
    return source


if __name__ == "__main__":
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    if args.write:
        (root/'behavioral/research/recurrence_interaction_gpu.py').write_text(worker(root),encoding='utf-8')
        (root/'behavioral/research/recurrence_interaction_validation.py').write_text(validation(root),encoding='utf-8')
        (root/'tools/collect_goal37_recurrence.py').write_text(collector(root),encoding='utf-8')
    print(json.dumps(verify(root)))
