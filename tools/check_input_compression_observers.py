"""Prove old reference observers reuse exact TRAIN cache keys, without a fit."""
from __future__ import annotations
import os
for n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[n] = '1'
import argparse, json, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from behavioral.pilot.common import read, write, sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.shared_variability_fit import train_cases
from tools.fit_shared_variability_screen import checked_inputs


def check(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve the original reference cache reuse proof')
    initial = ROOT.parent/'work/pooled_human_fit_20261101/shared_variability_initial_fit_01'
    ledger = read(initial/'outer_ledger.json'); plan = read(ledger['plan_path'])
    if ledger['status'] != 'complete' or sha(ledger['plan_path']) != ledger['plan_sha256']:
        raise ValueError('Completed original TRAIN cache required')
    protocol, _, native = checked_inputs(plan['protocol'], plan['bank'], plan['reference'])
    people = read_rows(protocol['dataset']['trials_path']); proofs = []; output.mkdir(parents=True); tick = time.monotonic()
    for task in ('3class', '4class'):
        actual = next(a for a in ledger['attempts'] if a['task'] == task)
        if sha(actual['result_path']) != actual['result_sha256']:
            raise ValueError('Original completed results changed')
        original = read(actual['result_path']); humans = [r for r in people if r['task'] == task]
        for grouping in ('source', 'subject'):
            field = 'source_id' if grouping == 'source' else 'subject_id'
            for fold in protocol['tasks'][task]['folds'][grouping]:
                context = next(c for c in original['contexts'] if c['grouping'] == grouping and c['fold'] == fold['fold'])
                old = context['cases']['unchanged']; folder = output/task/(grouping+'_'+str(fold['fold'])); folder.mkdir(parents=True)
                if sha(old['path']) != old['sha256']:
                    raise ValueError('Completed reference observer changed')
                copied = folder/'unchanged.json'; shutil.copyfile(old['path'], copied)
                train_ids = set(fold['train_ids']); train = [r for r in humans if r[field] in train_ids]
                # Deadline0 cannot enter a new solver; exact cached TRAIN cases
                # are checked first, so success proves byte-preserving reuse.
                result = train_cases(train, {'unchanged': native[task]['unchanged']}, fold['norms'], int(task[0]), folder,
                                     deadline=0., histogram_limit=.35, parametric_limit=1.65)
                if sha(copied) != old['sha256'] or result['unchanged']['status'] != 'converged':
                    raise ValueError('Reference cache was refitted or replaced')
                proofs.append(dict(task=task, grouping=grouping, fold=int(fold['fold']), sha256=sha(copied),
                                   cache_key=result['unchanged']['cache_key'], byte_identical=True, new_fit=False))
    report = dict(schema='input_compression_reference_reuse_preflight_v1', status='verified', contexts=len(proofs), proof=proofs,
        original_ledger_sha256=sha(initial/'outer_ledger.json'), original_plan_sha256=sha(ledger['plan_path']),
        new_fits=0, numerical_deadline_seconds=0, wall_seconds=time.monotonic()-tick, code_sha256=sha(__file__))
    write(output/'comparison.json', report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); r = check(a.output); print(json.dumps(dict(status=r['status'], contexts=r['contexts'], new_fits=0)))
