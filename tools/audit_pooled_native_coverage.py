"""Read-only native-coverage and retained-budget audit; never submits or fits."""
import argparse
import collections
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / 'work'
PHASE = WORK / 'iterative_human_fit/20261031t201300z'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def bound(path, expected=None):
    path = Path(path).resolve()
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError(f'Changed immutable evidence: {path}')
    return {'path': str(path), 'sha256': digest, 'bytes': path.stat().st_size}


def endpoint_counts(path):
    """Count physical paths separately from alternative readout views."""
    image_repeats = collections.defaultdict(set)
    physical, source, labels, noise, settings = set(), set(), set(), set(), set()
    rows = 0
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('label', -1) < 0 or row.get('control'):
                continue
            rows += 1
            split = row.get('split', 'test_noisy')
            key = (split, row['source_id'], float(row['noise_level']))
            repeat = row.get('repeat', 0)
            image_repeats[key].add(repeat)
            source.add(row['source_id']); labels.add(row['label'])
            noise.add(float(row['noise_level']))
            candidate = row.get('candidate', row.get('setting', {}).get('id', 'unknown'))
            settings.add(candidate)
            native = row.get('physical_native_path')
            physical.add(json.dumps(native, sort_keys=True) if native else
                         json.dumps([candidate, split, row['source_id'], row['noise_level'], repeat]))
    return dict(endpoint_rows=rows, native_physical_paths=len(physical), sources=len(source),
                labels=sorted(labels), noise_levels=sorted(noise), candidate_ids=sorted(settings),
                images_by_split=dict(collections.Counter(k[0] for k in image_repeats)),
                repeat_values_per_image=sorted({len(v) for v in image_repeats.values()}))


def full_repeated(task):
    base = WORK / 'iterative_human_fit/20261031t005400z'
    proof_path = base / f'full_reference/{task}/comparison.json'
    proof = read(proof_path); job = proof['jobs'][0]
    if proof['status'] != 'verified' or job['status'] != 'verified':
        raise ValueError('Full repeated bank is not verified')
    shards = []
    for entry in proof['inputs']:
        evidence = bound(entry['proof'], entry['sha256'])
        shard = read(entry['proof']); sj = shard['jobs'][0]
        if sj['ref'] != entry['ref'] or sj['version'] != entry['version'] or sj['errors']:
            raise ValueError('Incorrect full-bank source identity')
        evidence.update(ref=sj['ref'], version=sj['version'], status=sj['status'],
                        endpoint=bound(sj['endpoint_path'], sj['endpoint_sha256']),
                        sensory=sj['sensory_reconstruction'],
                        independent_cpu_cuda_parity=all(v['passed'] for v in sj['independent_gpu_parity'].values()))
        shards.append(evidence)
    endpoint = bound(job['endpoint_path'], job['endpoint_sha256'])
    counts = endpoint_counts(job['endpoint_path'])
    fit_path = base / f'full_reference_fit/{task}/result.json'; fit = read(fit_path)
    return dict(role='historical full repeated baseline; not current trained model',
                comparison=bound(proof_path), endpoint=endpoint, counts=counts,
                declared_coverage=job['full_repeated_coverage'], shards=shards,
                locked_candidate=job['locked_candidate'], readout=job['decision_readout'],
                fit=bound(fit_path), human_coverage=fit['coverage'],
                aggregate=fit['selected']['aggregate'], within_human_bounds=fit['within_human_bounds'],
                better_than_null=fit['better_than_null'], all20_refit_complete=fit['all20_refit_complete'],
                full_human_fit_accepted=fit['goal_achieved'],
                reusable_without_new_gpu=True, eligible_as_current_trained_baseline=False)


def local_fit_budget(task):
    from tools.paired_learning_fit_budget import checked_budget as k3_check
    from tools.control_image_fit_budget import checked_budget as k4_check
    family = 'paired_learning_human_comparison' if task == '3class' else 'control_image_human_comparison'
    folder = PHASE / family
    budget_path = folder / f'budget_{task}_02.json'; budget = read(budget_path)
    output = Path(budget['planned_output']); result_path = output / 'result.json'
    result = read(result_path)
    check = k3_check if task == '3class' else k4_check
    verified = check(budget_path, task, Path(result['binding']['bank']), output, budget['allowance_seconds'])
    review_path = folder / (f'review_{task}_02' if task == '3class' else f'review_{task}_01') / 'comparison.json'
    if not review_path.exists() and task == '3class':
        review_path = folder / 'review_3class_01/comparison.json'
    review = read(review_path)
    if review['status'] != 'verified' or review['proof']['fit_result_sha256'] != sha(result_path):
        raise ValueError('Latest human fit lacks unchanged independent review')
    charged = verified['charged_prior_seconds'] + result['wall_seconds']
    return dict(checked_original_allowance=verified, latest_result=bound(result_path),
                latest_review=bound(review_path), latest_fit_seconds=result['wall_seconds'],
                charged_cumulative_seconds=charged, remaining_seconds=2700-charged,
                cap_seconds=2700, previous_charges_and_setup_failures_preserved=True,
                no_budget_reset=True)


def historical_kernel_R10(entry):
    comparison_path = Path(entry['comparison']); paired = read(comparison_path)
    decision_path = Path(entry['reviewed_decision']); decision = read(decision_path)
    if decision['comparison_sha256'] != sha(comparison_path):
        raise ValueError('Historical kernel R10 decision binding changed')
    components = {}
    for role in ('reference', 'candidate'):
        observer_path = Path(paired['binding'][role])
        observer = read(observer_path)
        evidence = bound(observer_path, paired['binding'][role + '_sha256'])
        bank_path = Path(observer['inputs']['bank']); bank = read(bank_path)
        endpoint = bank['jobs'][0]
        evidence.update(native_bank=bound(bank_path, observer['inputs']['bank_sha256']),
                        endpoint=bound(endpoint['endpoint_path'], endpoint['endpoint_sha256']),
                        counts=endpoint_counts(endpoint['endpoint_path']),
                        physical_model=observer['physical_model'], readout=observer['readout'],
                        coverage=observer['coverage'],
                        eligible_as_current_trained_baseline=False)
        components[role] = evidence
    return dict(comparison=bound(comparison_path), decision=bound(decision_path),
                components=components, summary=entry)


def audit():
    from tools.build_kernel_wang_jobs import scoped_costs, BUDGET_ROUNDS
    continuation = read(PHASE / 'continuation.json')
    original_path = WORK / 'kaggle_bridge_comparison/20261029t130700z/test/verified_comparison/comparison.json'
    original = read(original_path)
    original_manifest = read(ROOT / 'dist/kaggle_bridge_comparison/20261029t130700z/test/jobs_manifest.json')
    accounts = {}
    for account in ('yasharrs', 'yasharrshahir', 'yshahir', 'aahm18766', 'ibrainbytes'):
        used, attempts = scoped_costs(account)
        accounts[account] = dict(charged_seconds=used, remaining_seconds=18000-used,
                                 cap_seconds=18000, attempts=attempts,
                                 all_recorded_attempts_terminal=all(a['status'] in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED') for a in attempts))
    original_jobs = []
    for j in original['jobs']:
        manifest_job = next(m for m in original_manifest['jobs'] if m['kernel_slug'] == j['ref'])
        original_jobs.append(dict(task=manifest_job['tasks'][0], ref=j['ref'], version=j['version'],
                                  status=j['status'], checkpoint=manifest_job['expected_checkpoint_sha256'],
                                  reusable_as_historical_control=True,
                                  eligible_as_current_trained_baseline=False))
    cases = []
    for entry in continuation['frozen_case_native_comparison']['jobs']:
        comparison = read(entry['independent_review']); j = comparison['jobs'][0]
        cases.append(dict(role=entry['role'], ref=j['ref'], version=j['version'],
                          comparison=bound(entry['independent_review'], entry['independent_review_sha256']),
                          identity=j['snn_case_identity'], endpoint=bound(j['endpoint_path'], j['endpoint_sha256']),
                          counts=endpoint_counts(j['endpoint_path']),
                          full_coverage=False, native_repeats_per_image=1))
    controls = {}
    for task in ('3class','4class'):
        p = PHASE / f'modal_baseline_{task}_01.json'
        cap = PHASE / f'frozen_case_capsules/{task}-trained/manifest.json'
        controls[task] = dict(control=bound(p), control_content=read(p), capsule=bound(cap),
                              identity=read(cap)['identity'], mapping=read(cap)['cases'])
    pilot_reference = WORK / 'kaggle_human_pilot/20261029t205943z/reference/reference.json'
    pilot = read(pilot_reference)
    return dict(schema='pooled_native_coverage_and_retained_budget_audit_v1',
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                operations='Local read-only source/proof/hash audit; no remote poll, simulation, fit, credential change or job submission',
                disk_free_bytes=shutil.disk_usage(ROOT.anchor).free,
                disk_note='About1GiB free: reuse existing paths; do not duplicate native banks.',
                budget_rounds=list(BUDGET_ROUNDS), gpu_accounts=accounts,
                budget_code=bound(ROOT/'tools/build_kernel_wang_jobs.py'),
                immutable_cost_snapshot=bound(PHASE/'account_costs_after_paired_native_01.json'),
                budget_approval=bound(PHASE/'account_budget_approval_v2.json'),
                local_fit_budget={t:local_fit_budget(t) for t in ('3class','4class')},
                oldest_connected_full_R1=dict(comparison=bound(original_path, pilot['base_comparison_sha256']), jobs=original_jobs,
                    threshold_wrapper=bound(pilot_reference),
                    tasks={t:dict(endpoint=bound(x['path'],x['sha256']),counts=endpoint_counts(x['path'])) for t,x in pilot['tasks'].items()}),
                historical_full_R10={t:full_repeated(t) for t in ('3class','4class')},
                current_trained_controls=controls, current_native_subset_cases=cases,
                historical_K4_kernel_R10=historical_kernel_R10(continuation['kernel_R10_result']),
                priority=['Reuse historical full-R10 endpoints and all20-human reference fits for pooled comparison without any GPU.',
                          'Keep trained modal connector controls distinct: their native coverage is only150/200noisy images R1.',
                          'Evaluate only a locked useful new model on missing full540/720 after budget and disk checks; do not rerun existing historical banks.'],
                gaps=['No verified full540/720 native Wang coverage for current trained checkpoint+causal-kernel mapping identities.',
                      'Historical K4kernel R10 is a200-image subset on original checkpoint; it cannot fill currenttrained coverage.',
                      'Full-human reference CV exists, but choice errors remain outside human variability and acceptance isfalse.',
                      'All internal human analyses reuse these20subjects; they are not independent fresh-population validation.'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    result=audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError('Preserve each audit snapshot; choose a new output name')
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(output=str(args.output.resolve()), sha256=sha(args.output),
                          disk_free_bytes=result['disk_free_bytes'],
                          gpu_remaining={a:v['remaining_seconds'] for a,v in result['gpu_accounts'].items()},
                          local_fit_remaining={a:v['remaining_seconds'] for a,v in result['local_fit_budget'].items()})))
