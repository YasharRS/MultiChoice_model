"""Generate an explicit, inspectable v2 runner from our frozen v1 packaging."""
import ast
from pathlib import Path

here=Path(__file__).resolve().parent
source=(here/'run_unit_selection.py').read_text(encoding='utf-8')
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='main_task')
function=ast.get_source_segment(source,node)
function=function.replace("'unit_optimizer.py'","'unit_optimizer_v2.py'")
function=function.replace("f'start_{index}.json'","f'interleaved_start_{index}.json'")
function=function.replace("task+'_progress.json'","task+'_v2_progress.json'")
function=function.replace(
    'initial=seeds(first,cache,old,eligible);records=[]',
    "initial=seeds(first,cache,old,eligible);records=[]\n"
    "    warm=folder/'start_0.json'\n"
    "    if warm.exists():\n"
    "        previous=read(warm);assert previous['optimizer_sha256']==sha(HERE/'unit_optimizer.py')\n"
    "        initial[0]=(initial[0][0]+'_v1_warm',[set(ids) for ids in previous['supports']])\n"
    "    loss_cache=CachedCandidateLookup(first,eligible,cells,base.candidate_losses)\n"
    "    base.candidate_losses=loss_cache")
preamble='''"""Amended four-class membership-only search; frozen v1 is preserved."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from datetime import datetime,timezone
import time
import json
import numpy as np
from run_unit_selection import HERE,ROOT,OUT,SOURCE,read,write,sha,pin,archive,csv_write,safe,data,seeds,metric
import unit_optimizer as base
from unit_optimizer_v2 import unit_events,make_state,optimize,synthetic_check,MAX_TOTAL,SWAP_SHORTLIST,TOL,MAX_STEPS
from cached_lookup import CachedCandidateLookup

'''
ending='''

def main():
    original=read(HERE/'registration.json')
    assert original['optimizer']['sha256']==sha(HERE/'unit_optimizer.py') and original['runner']['sha256']==sha(HERE/'run_unit_selection.py')
    assert read(OUT/'lookup_acceleration_QA.json')['bitwise_equal_all_losses']
    amendment=HERE/'registration_v2.json'
    if not amendment.exists():
        write(amendment,dict(schema='unit_neuron_search_amendment_v2',at_utc=datetime.now(timezone.utc).isoformat(),
            reason='Four-class v1 spent many single additions on saturated tiny gains while one large cell error remained. Consider exact shortlisted exchanges earlier, without changing the objective or neuron coefficients.',
            objective_changed=False,all_neuron_coefficients_one=True,temperature=1,bias=0,
            candidate_set_changed=False,images_changed=False,parent_files_or_jobs_modified=False,
            single_move_tolerance=TOL,early_swap_trigger_MSE=1e-8,minimum_moves_between_early_swap_checks=12,
            starts='Same six fixed membership seeds. If a completed preserved v1 start0 exists, it initializes start0; otherwise its original seed is used. All initial member IDs are saved in each checkpoint.',
            previous_registration=pin(HERE/'registration.json'),base_optimizer=pin(HERE/'unit_optimizer.py'),
            optimizer=pin(HERE/'unit_optimizer_v2.py'),runner=pin(__file__),exact_cache=pin(HERE/'cached_lookup.py'),
            max_steps_per_start=MAX_STEPS,global_optimum_claim=False))
    else:
        reg=read(amendment)
        assert reg['optimizer']['sha256']==sha(HERE/'unit_optimizer_v2.py') and reg['runner']['sha256']==sha(__file__)
    three=read(OUT/'3class/report.json');four=main_task('4class')
    four.update(search_variant='earlier_exact_shortlisted_exchanges',registration_amendment=pin(amendment),base_optimizer=pin(HERE/'unit_optimizer.py'))
    write(OUT/'4class/report.json',four)
    write(OUT/'fit_report.json',dict(status='complete',all_images=1260,class_noise_cells=35,tasks={'3class':three,'4class':four},
        all_neuron_coefficients_one=True,continuous_neuron_weights_fitted=False,image_loss_used=False,
        new_Wang_runs=0,remote_submissions=0,parent_files_or_jobs_modified=False,registration=pin(HERE/'registration.json'),amendment=pin(amendment)))


if __name__=='__main__':main()
'''
(here/'run_interleaved_selection.py').write_text(preamble+function+ending,encoding='utf-8')
