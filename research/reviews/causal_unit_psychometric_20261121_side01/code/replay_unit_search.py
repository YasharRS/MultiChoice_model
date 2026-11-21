"""Replay a unit-neuron membership search from an extracted delivery.

python code/replay_unit_search.py --task 3class --start 2 --out replay3
No learned neuron weights are loaded or fitted.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from run_unit_selection import archive,seeds
from unit_optimizer import optimize


def main():
    parser=ArgumentParser();parser.add_argument('--task',choices=('3class','4class'),required=True)
    parser.add_argument('--start',type=int,choices=range(6),default=0);parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    root=Path(__file__).resolve().parents[1];source=root/'source_reference'/a.task
    meta=archive(source/'conv3_first_bin.npz');cache=archive(source/'prefix_candidate_cache.npz')
    reference=archive(source/'fit_reference.npz');old=archive(source/'previous_unit_pool_ids.npz');human=archive(source/'pooled_human_targets_aggregate.npz')
    first=meta['first_bin'];classes=reference['classes'].tolist()
    oldids=[old[f'{name}_neuron_ids_0'] for name in classes]
    eligible=[np.union1d(cache[f'ids_{c}'],oldids[c]) for c in range(len(classes))]
    group=reference['labels']*5+np.searchsorted([68,74,80,86,92],reference['noise'])
    cells=dict(labels=reference['labels'],indices=[np.flatnonzero(group==g) for g in range(5*len(classes))],
        target=human['correct_by_cell']/human['valid_by_cell'])
    initial=seeds(first,cache,oldids,eligible)[a.start]
    active_optimize=optimize
    revised=root/a.task/f'interleaved_start_{a.start}.json'
    if revised.exists():
        import unit_optimizer as base
        from unit_optimizer_v2 import optimize as active_optimize
        from cached_lookup import CachedCandidateLookup
        saved=json.loads(revised.read_text(encoding='utf-8'))
        initial=(saved['name'],[set(ids) for ids in saved['initial_supports']])
        base.candidate_losses=CachedCandidateLookup(first,eligible,cells,base.candidate_losses)
    result=active_optimize(first,eligible,cells,initial[1],start_id=a.start,
        callback=lambda v:print(json.dumps(v),flush=True))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(task=a.task,start=a.start,MAE_pp=result['MAE_pp'],counts=result['counts'],all_coefficients_one=True)))


if __name__=='__main__':main()
