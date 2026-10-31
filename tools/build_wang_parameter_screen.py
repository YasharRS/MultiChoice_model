"""Prepare one bounded, paired intrinsic-parameter screen; never submit/retry."""
from __future__ import annotations
import argparse, ast, base64, copy, json, math, sys, zipfile, zlib
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read, write, sha
from behavioral.research.parameter_screen import make_plan, memory_pair, qualified_pair
from bridge.evidence_capsule import EvidenceCapsule
from decision.extended_validation import source_hashes
from tools.build_human_pilot import notebook_code
from tools.build_wang_intrinsic_jobs import previous_costs
from tools.prepare_t4_vision_retry import GPU_IMAGE


def screen_budget(used,batches):
    if not math.isfinite(used) or used<0 or type(batches) is not int or batches<1:
        raise ValueError('Finite already-used wall time and a positive complete native plan required')
    budget=min(3600,math.floor(14400-used));forecast=450.+32.*batches+300.
    if budget<forecast:raise ValueError('No room for complete native screen/setup/five-minute saving under existing account cap')
    return budget,forecast


def costs(round_id, account, base):
    """Keep the current cap and every recorded related phase, including failures."""
    used, attempts=previous_costs(round_id, account)
    rounds={base['round_id'],base['source_round_id'],*base.get('additional_previous_scientific_rounds',{})}-{round_id}
    history={}; identities={(a['ref'],a['version']) for a in attempts}
    for previous in sorted(rounds):
        elapsed, records=previous_costs(previous,account)
        for r in records:
            key=r['ref'],r['version']
            if key in identities:raise ValueError('A native attempt appears in two budget phases')
            identities.add(key)
        history[previous]=dict(gpu_wall_seconds=elapsed,attempts=records,historical_round_within_four_hour_cap=elapsed<=14400)
    return used, attempts, history


def qualified_nominee(review_path, bank_path, task, nominee_id, case, mapping_sha256):
    """Require preserved real controls before preparing any image experiment."""
    from behavioral.pilot.fitting import read_endpoints
    review_path, bank_path = map(Path, (review_path, bank_path))
    review, bank = read(review_path), read(bank_path)
    if (review.get('schema') != 'intrinsic_control_constraint_review_v1' or review.get('task') != task
            or review.get('status') != 'qualified_points_require_human_stimulus_screen'
            or review.get('human_fit_evaluated') is not False or review.get('neural_image_trials') != 0
            or review.get('bank_sha256') != sha(bank_path)):
        raise ValueError('Unchanged control-only qualification review required')
    if (bank.get('schema') != 'verified_intrinsic_control_dominance_bank_v1' or bank.get('status') != 'verified'
            or bank.get('human_fitting_allowed') is not False or len(bank['jobs']) != 1
            or sha(bank['native_source_proof']) != bank['native_source_proof_sha256']):
        raise ValueError('Independently verified actual control bank required')
    entry = bank['jobs'][0]
    native=read(bank['native_source_proof'])
    if (native.get('schema')!='robust_wang_verified_bank_v1' or native.get('status')!='verified'
            or len(native['jobs'])!=1 or native['jobs'][0]['task']!=task
            or native['jobs'][0]['status']!='verified' or native['jobs'][0]['native_trials']!=480):
        raise ValueError('Independent raw-spike reconstruction did not verify the complete control study')
    if (entry['task'] != task or entry['native_trials'] != 480
            or sha(entry['endpoint_path']) != entry['endpoint_sha256']):
        raise ValueError('Complete unchanged 480-path control outcomes required')
    choices = [row for row in review['nominees'] if row['id'] == nominee_id]
    if len(choices) != 1 or choices[0] not in review['records']:
        raise ValueError('Choose an explicitly nominated measured circuit')
    nominee = choices[0]
    setting = nominee['setting']
    if (setting['id']!=nominee_id or not nominee['eligible_gates'] or setting['evidence_case'] != case
            or setting['mapping_sha256'] != mapping_sha256):
        raise ValueError('Nominee must qualify and use the identical frozen connector')
    measured = [r for r in read_endpoints(entry['endpoint_path'])
                if r['setting']['physical_candidate_id'] == nominee_id]
    from collections import Counter
    multiplicity=Counter((r['batch'],r['slot']) for r in measured)
    if (len(measured) != 40*len(bank['registered_views']) or len(multiplicity)!=40
            or set(multiplicity.values())!={len(bank['registered_views'])}
            or any(r['setting']['circuit'] != setting['circuit'] for r in measured)):
        raise ValueError('Nominated parameter values differ from actual simulated controls')
    gates = []
    for view in bank['registered_views']:
        alias = nominee_id + '-' + view['id']
        h=str(float(view.get('threshold_hz',25.)))
        blank = entry['background_crossings'][alias][h]
        preferred = entry['preferred_controls'][alias][h]
        if blank <= 1 and preferred['eligible']:
            gates.append(view['gate_fraction'])
    gates=sorted(set(gates))
    if gates != nominee['eligible_gates']:
        raise ValueError('Nominee eligibility differs from the measured registered controls')
    return setting, dict(review_path=str(review_path.resolve()), review_sha256=sha(review_path),
                         bank_path=str(bank_path.resolve()), bank_sha256=sha(bank_path),
                         nominee_id=nominee_id, eligible_gates=gates,
                         readout_sensitivity=bank.get('readout_sensitivity_after_fixed25_control_failure',False),
                         human_fit_evaluated=False, no_automatic_submission=True)


def build(round_id,base_jobs,base_proof,task,account,profile,mode='memory',
          control_review=None,control_bank=None,nominee_id=None,adaptive_proposals=None):
    if not round_id or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789' for c in round_id):raise ValueError('Explicit immutable phase required')
    profiles=dict(yasharrs='yasharrs',yasharrshahir='personal',yshahir='yshahir',thisisyrs='thisisyrs')
    if task not in ('3class','4class') or profiles.get(account)!=profile:
        raise ValueError('Isolated account/profile identity differs')
    base_jobs,base_proof=map(Path,(base_jobs,base_proof));parent=read(base_jobs);proof=read(base_proof)
    if proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(base_jobs):raise ValueError('Independently verified native parent required')
    base=next(j for j in parent['jobs'] if j['tasks']==[task]);entry=next(j for j in proof['jobs'] if j['task']==task)
    if entry['status']!='verified' or entry['ref']!=base['kernel_slug'] or sha(base['bundle_path'])!=base['bundle_sha256']:
        raise ValueError('Native model/source identity changed')
    used,attempts,history=costs(round_id,account,base)
    origin=Path(base['evidence_origin_manifest'])
    if sha(origin)!=base['evidence_origin_manifest_sha256']:raise ValueError('Sensory evidence bank changed')
    capsule=EvidenceCapsule(origin.parent,sha(origin),task,base['expected_checkpoint_sha256'][task])
    # Historical immutable capsules use an older name for this same mapping.
    # Retain that source identity instead of assuming the newer bank alias.
    locked=base['native_plan']['candidates']
    if len(locked)!=1:raise ValueError('One independently verified native reference required')
    nomination = None
    if mode=='memory':plan=make_plan(capsule,task,memory_pair(task,locked[0]['evidence_case']))
    elif mode=='balance':
        from behavioral.research.intrinsic_control_grid import make_plan as control_plan,candidates
        plan=control_plan(capsule,task,candidates(task,locked[0]['evidence_case']))
    elif mode=='adaptive':
        from tools.propose_constrained_wang import phase_points,unit
        from behavioral.research.intrinsic_control_grid import make_plan as control_plan
        from behavioral.pilot.common import fingerprint
        if adaptive_proposals is None:raise ValueError('An explicit preserved adaptive proposal is required')
        proposed=read(adaptive_proposals)
        if (proposed.get('schema')!='constrained_wang_controls_v1' or proposed['task']!=task or proposed['round_id']!=round_id
                or proposed['new_unique_points']!=9 or proposed['total_phase_unique_points']>24
                or not proposed['surrogate_only_for_proposals'] or proposed['human_fit_evaluated']):
            raise ValueError('Unchanged six-parameter proposal and original phase cap required')
        for key in ('source_control_review','source_control_bank','source_human_profile'):
            if sha(proposed[key]['path'])!=proposed[key]['sha256']:raise ValueError('Adaptive search provenance changed')
        previous,ledger=phase_points(round_id,task)
        if ledger!=proposed['phase_ledger'] or len(previous)!=proposed['previous_submitted_unique_points']:
            raise ValueError('Submitted phase history changed after proposal preparation')
        points={fingerprint(p.tolist()) for p in previous}
        settings=proposed['candidates']
        new={fingerprint(unit(c['circuit']).tolist()) for c in settings}-points
        if len(new)!=9 or len(points|new)>24:raise ValueError('Nine genuinely new bounded circuit settings required')
        case=locked[0]['evidence_case']
        if any(c['evidence_case']!=case or c['mapping_sha256']!=capsule.cases[case]['mapping_sha256'] for c in settings):
            raise ValueError('Adaptive optimization cannot change the frozen sensory mapping')
        plan=control_plan(capsule,task,settings)
        nomination=dict(proposals_path=str(Path(adaptive_proposals).resolve()),proposals_sha256=sha(adaptive_proposals),
                        previous_points=len(previous),new_points=9,total_points=len(points|new),surrogate_is_not_a_fit=True)
    elif mode=='qualified':
        if not all((control_review,control_bank,nominee_id)):
            raise ValueError('Explicit control review, bank and nominee required; never auto-select')
        case=locked[0]['evidence_case']
        setting,nomination=qualified_nominee(control_review,control_bank,task,nominee_id,case,capsule.cases[case]['mapping_sha256'])
        plan=make_plan(capsule,task,qualified_pair(task,case,setting))
    else:raise ValueError('Explicit memory, balance, adaptive or qualified circuit mode required')
    budget,forecast=screen_budget(used,len(plan['batches']))
    if mode in ('balance','adaptive'):
        budget=min(budget,2100)
        if forecast>budget:raise ValueError('Control screen cannot fit its35minute including saving cap')
    with zipfile.ZipFile(base['bundle_path']) as z:
        source=json.loads(z.read('source_manifest.json'));cpu=json.loads(z.read('validation_evidence/tunable/report.json'))
        if not cpu['passed'] or cpu['source_hashes']!=source_hashes():raise ValueError('Unchanged full-size circuit parity proof required')
        import hashlib
        if any(hashlib.sha256(z.read(name)).hexdigest()!=digest for name,digest in source['files'].items()):raise ValueError('Native source payload changed')
    k=int(task[0]);tag={'memory':'memory','balance':'balance','adaptive':'adaptive','qualified':'qualified'}[mode]
    name=(f'wang-mem-{k}c' if mode=='memory' else f'wang-q{k}c-{nominee_id}' if mode=='qualified' else f'wang-{tag}-{k}c')
    run=round_id+(f'-{tag}-{nominee_id}-{k}c' if mode=='qualified' else f'-{tag}-{k}c')
    prepared=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if prepared.exists() or work.exists():raise FileExistsError('Never overwrite a prepared/submitted scientific experiment')
    folder=prepared/name;folder.mkdir(parents=True);bundle=prepared/f'source_K{k}.zip'
    bundle.write_bytes(Path(base['bundle_path']).read_bytes())
    job=copy.deepcopy(base)
    for key in ('evaluation_lock_sha256','decision_readout','locked_confidence_kind','dual_gpu_adoption_receipt','native_execution',
                'confirmation_forecast_seconds','confirmation_attempt_tag','notebook_sha256','preflight','additional_previous_scientific_rounds'):
        job.pop(key,None)
    job.update(job=name,account=account,profile=profile,tasks=[task],run_id=run,round_id=round_id,
        directory=str(folder.resolve()),kernel_slug=account+'/'+name+'-'+round_id,stage='research_robust_wang',
        operation='paired_intrinsic_memory_screen_r3',family='Intrinsic Wang NMDA comparison / 3 native paths per image / original SNN',
        pilot_stage=plan['stage'],comparison_stage=plan['stage'],native_plan=plan,native_seed=1729,
        recurrent_fitting=True,bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),
        wall_seconds=budget,round_account_budget_seconds=14400,prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,
        additional_previous_scientific_rounds=history,recorded_prior_scientific_round_gpu_wall_seconds=sum(r['gpu_wall_seconds'] for r in history.values()),
        native_screen_forecast_seconds=forecast,stimulus_envelope_ms=1050,requested_machine_shape='NvidiaTeslaT4',
        full_human_fit_acceptance_met=False,scientific_parent_jobs_sha256=sha(base_jobs),scientific_parent_proof_sha256=sha(base_proof),
        varied_intrinsic_parameters=['tau_nmda_ms'],
        new_round_reason='Within the already declared six-dimensional extended domain, isolate intrinsic NMDA memory at fixed connector/gain/contrast/duration. Three paths are a search fidelity, never replacement for R10/full-image acceptance. Existing phase caps and all prior costs retained.')
    if mode=='balance':
        job.update(operation='intrinsic_balance_controls',family='Joint intrinsic Wang balance controls / no human-stimulus trials',
            varied_intrinsic_parameters=['w_plus','inhibition_scale','background_scale','selective_recurrence_scale','excitatory_tau_ms'],
            conditional_tau_nmda_ms=plan['candidates'][0]['circuit']['tau_nmda_ms'],
            new_round_reason='Pure NMDA changes failed nominal controls:75ms had no preferred responses;150ms caused spontaneous choices. Explore the other five actual circuit parameters jointly at the corresponding fixed NMDA extreme. This is only a constraint screen, not a human fit or a new model-size change. All phase costs/caps retained.')
    if mode=='qualified':
        original,alternate=plan['candidates']
        from behavioral.research.extended_plan import PARAMETER_ORDER
        varied=[key for key in PARAMETER_ORDER if original['circuit'][key]!=alternate['circuit'][key]]
        job.update(operation='qualified_intrinsic_screen_r3',family='Control-qualified intrinsic Wang versus original / paired noisy images R3',
            varied_intrinsic_parameters=varied,control_nomination=nomination,
            new_round_reason='Manually selected technically qualified joint circuit from preserved controls. Compare actual intrinsic parameter changes against the original with the same frozen connector, sensory scale and native streams. Human fit remains unproven; R3 is only search fidelity. Existing phase caps and all failed attempts retained.')
    if mode=='adaptive':
        job.update(operation='intrinsic_adaptive_controls',family='Six-parameter constrained Bayesian Wang proposals / full native control circuits',
            varied_intrinsic_parameters=list(plan['parameter_order']),adaptive_proposal=nomination,
            new_round_reason='Use measured converged human CV and actual native feasibility to propose nine new joint intrinsic settings. Only two human objective locations support this sparse surrogate; predictions are not measured fits. Three old circuits repeat as controls. All2000neurons, sensory settings and phase24-point/four-hour caps retained.')
    ref=account+f'/wang-source-{k}c-'+job['bundle_sha256'][:12]
    job['bundle_input']=dict(ref=ref,file_name='wang_source.bin',version=1,sha256=job['bundle_sha256'],is_private=True)
    job['expected_input_versions']={ref.split('/')[1]:dict(owner=account,version=1)}
    compressed=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
    header='import json,zlib,base64\nJOB=json.loads(zlib.decompress(base64.b64decode('+repr(compressed)+')))\n'
    header+='from pathlib import Path\nimport hashlib\n_sources=[p for p in Path("/kaggle/input").rglob(JOB["bundle_input"]["file_name"]) if hashlib.sha256(p.read_bytes()).hexdigest()==JOB["bundle_sha256"]]\nif len(_sources)!=1: raise ValueError("Expected one exact private source bundle")\nBUNDLE_BASE64=base64.b64encode(_sources[0].read_bytes()).decode()\n'
    boot,execute=notebook_code();execute=execute.replace('from behavioral.pilot.gpu import run_stage','from behavioral.research.intrinsic_gpu import run_stage').replace('"validation_evidence/timed"','"validation_evidence/tunable"')
    description=(f'# {k}-choice intrinsic Wang parameter comparison\nTwo real2000-neuron circuit settings. Three actual paths per noisy search image; not R10 acceptance.' if mode not in ('balance','adaptive') else
                 f'# {k}-choice joint intrinsic Wang balance constraints\nTwelve actual2000-neuron parameter configurations, twenty independent replicas per batch. Background/equal/preferred controls only. No human-stimulus evaluation or fitted human scores.')
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(description+' Frozen SNN/connector. No human rows uploaded.'),
        nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    for cell in notebook.cells:
        if cell.cell_type=='code':ast.parse(cell.source)
    path=folder/'wang_memory.ipynb';nbformat.write(notebook,path)
    if path.stat().st_size>=950000:raise ValueError('Source exceeds notebook cap')
    job['notebook_sha256']=sha(path);write(folder/'job-spec.json',job)
    write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[1],code_file=path.name,
        language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,
        dataset_sources=[ref],competition_sources=[],kernel_sources=[],machine_shape='NvidiaTeslaT4',docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
    destination=prepared/'jobs_manifest.json'
    write(destination,dict(schema='parallel_vision_jobs_v1',stage='research_robust_wang',run_id=run,round_id=round_id,jobs=[job],source_manifests={str(k):source},human_outcomes_uploaded=False))
    return dict(jobs=str(destination.resolve()),state=str((work/'deployment.json').resolve()),forecast_seconds=forecast,budget_seconds=budget)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','task','account','profile'):p.add_argument('--'+name,required=True)
    for name in ('base-jobs','base-proof'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--mode',choices=('memory','balance','adaptive','qualified'),default='memory')
    p.add_argument('--adaptive-proposals',type=Path)
    p.add_argument('--control-review',type=Path);p.add_argument('--control-bank',type=Path);p.add_argument('--nominee-id')
    a=p.parse_args();print(json.dumps(build(a.round_id,a.base_jobs,a.base_proof,a.task,a.account,a.profile,a.mode,
                                          a.control_review,a.control_bank,a.nominee_id,a.adaptive_proposals)))
