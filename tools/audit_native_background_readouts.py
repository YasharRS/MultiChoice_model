"""Replay prespecified readouts on preserved no-stimulus Wang control paths.

This is a technical control audit, with no human rows or stimulus-path scores.
It does not select a replacement policy or turn readout views into repetitions.
"""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from behavioral.pilot.common import read, write, sha
from decision.readout import causal_rates
from behavioral.research.gated_readout import gated_readout
from behavioral.research.sustained_readout import evaluate
from behavioral.research.dominance_readout import population_order
from tools.build_intrinsic_readout_bank import specs
from tools.collect_kaggle_wang_results import Inventory


def audit(jobs_path, state_path, proof_path, output):
    jobs_path, state_path, proof_path = map(lambda p: Path(p).resolve(), (jobs_path, state_path, proof_path))
    output = None if output is None else Path(output).resolve()
    if output is not None and output.exists():
        raise FileExistsError('Keep each technical-control audit immutable')
    manifest, state, proof = read(jobs_path), read(state_path), read(proof_path)
    if proof['status'] != 'verified' or proof['jobs_manifest_sha256'] != sha(jobs_path):
        raise ValueError('Independent native verification is required before replay')
    if len(manifest['jobs']) != 1:
        raise ValueError('One exact native experiment per control audit')
    job = manifest['jobs'][0]; task = job['tasks'][0]
    entry = next(e for e in proof['jobs'] if e['ref'] == job['kernel_slug'])
    inv = Inventory(state_path.parent/'artifact_inventory'/(job['job']+'.json'), job, state['jobs'][job['job']], state_path.parent)
    if not inv.value['backup_complete'] or sha(inv.path) != entry['inventory_sha256'] or entry['version'] != 1:
        raise ValueError('All exact-version control artifacts must be preserved and unchanged')
    batches = [b for b in job['native_plan']['batches'] if all(i and i.get('control') == 'background' for i in b['items'])]
    if len(batches) != 1 or len(batches[0]['items']) != 20:
        raise ValueError('Exactly20 registered no-stimulus controls are required')
    batch = batches[0]; prefix = f'human_outputs/batches/batch_{batch["index"]:04d}/'
    meta = inv.json(prefix+'batch.json'); inv.bound(prefix+'activity.npz', meta['artifacts']['activity.npz'])
    with np.load(inv.get(prefix+'activity.npz'), allow_pickle=False) as a:
        rates, clock = causal_rates(a['pool_counts']), a['time_ms'].copy()
    if rates.shape != (20, int(task[0]), 30000) or not np.allclose(clock, np.arange(30000)*.1, atol=1e-8, rtol=0):
        raise ValueError('Full native circuit population clock changed')
    configurations = specs(task)
    old = gated_readout(rates, clock, threshold_hz=configurations[0]['threshold_hz'],
                        window_ms=batch['setting']['window_ms'], gate_fraction=.75)
    new = evaluate(population_order(rates), clock, configurations[1:])
    policies = []
    for i, policy in enumerate(configurations):
        values = old if i == 0 else {key: value[i-1] for key, value in new.items()}
        crossings = int(np.count_nonzero(~values['timeout']))
        policies.append(dict(policy=policy, crossings=crossings, eligible=crossings <= 1,
                             slots=np.flatnonzero(~values['timeout']).tolist()))
    actual = next(r for r in policies if all(r['policy'][key] == value for key, value in job['decision_readout'].items()))
    if actual['crossings'] != entry['background_crossings'][batch['setting']['id']][str(job['decision_readout']['threshold_hz'])]:
        raise ValueError('The actual locked policy no longer reproduces its verified background result')
    result = dict(schema='native_background_readout_audit_v1', status='verified', task=task,
        ref=job['kernel_slug'], version=1, proof=str(proof_path), proof_sha256=sha(proof_path),
        native_batch=batch['index'], native_seed=job['native_seed'], actual_locked=actual, policies=policies,
        eligible_policy_ids=[r['policy']['id'] for r in policies if r['eligible']],
        technical_rule='At most1of20 no-stimulus paths may cross; unchanged registered rule',
        human_observations_loaded=False, stimulus_results_used=False, replacement_selected=False,
        new_neural_trials=0, repeated_controls_across_shards_are_not_extra_independent_trials=True,
        code_sha256=sha(__file__), goal_complete=False)
    if output is not None:write(output, result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('jobs', 'state', 'proof', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); r = audit(a.jobs, a.state, a.proof, a.output)
    print(json.dumps({k:r[k] for k in ('status', 'actual_locked', 'eligible_policy_ids', 'new_neural_trials')}))
