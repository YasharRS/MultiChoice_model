"""Amended four-class membership-only search; frozen v1 is preserved."""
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

def main_task(task):
    started=time.monotonic();folder=OUT/task;folder.mkdir(exist_ok=True)
    first,meta,ref,human,cache,old,eligible,cells,weighted=data(task)
    initial=seeds(first,cache,old,eligible);records=[]
    warm=folder/'start_0.json'
    if warm.exists():
        previous=read(warm);assert previous['optimizer_sha256']==sha(HERE/'unit_optimizer.py')
        initial[0]=(initial[0][0]+'_v1_warm',[set(ids) for ids in previous['supports']])
    loss_cache=CachedCandidateLookup(first,eligible,cells,base.candidate_losses)
    base.candidate_losses=loss_cache
    drop=make_state(unit_events(first,[set(x) for x in old]),cells)
    weighted_metrics=metric(weighted['reselected_causal'],cells)
    print(json.dumps(dict(task=task,baseline_weighted_MAE_pp=weighted_metrics['MAE_pp'],baseline_unit_drop_MAE_pp=drop['MAE_pp'],
        eligible_counts=list(map(len,eligible)))),flush=True)
    for index,(name,supports) in enumerate(initial):
        checkpoint=folder/(f'interleaved_start_{index}.json')
        if checkpoint.exists():
            result=read(checkpoint);assert result['optimizer_sha256']==sha(HERE/'unit_optimizer_v2.py')
        else:
            def callback(record):
                progress=dict(task=task,start=index,start_name=name,**record)
                write(HERE/(task+'_v2_progress.json'),progress)
                print(json.dumps(progress),flush=True)
            result=optimize(first,eligible,cells,supports,start_id=index,callback=callback)
            result.update(name=name,start_id=index,optimizer_sha256=sha(HERE/'unit_optimizer_v2.py'))
            write(checkpoint,safe(result))
        records.append(result)
        print(json.dumps(dict(task=task,start=index,status='completed',MAE_pp=result['MAE_pp'],RMSE_pp=result['RMSE_pp'],counts=result['counts'])),flush=True)
    chosen=int(min(range(len(records)),key=lambda i:records[i]['MSE']));best=records[chosen]
    supports=[set(ids) for ids in best['supports']];events=unit_events(first,supports);state=make_state(events,cells)
    assert abs(state['loss']-best['MSE'])<1e-14
    values={key:meta[key] for key in ('checkpoint_sha256','activation_sha256','geometry')}
    values.update(classes=ref['classes'],all_neuron_coefficients_one=np.array(True),bias_is_zero=np.array(True),
        nominal_noise_required=np.array(False),softmax_temperature=np.array(1.),fitted_continuous_coefficients=np.array(False))
    neurons=[];pools=[]
    for c,(name,ids) in enumerate(zip(ref['classes'],best['supports'])):
        values[f'{name}_neuron_ids_0']=np.array(ids,np.int64)
        pools.append(dict(option=str(name),neuron_count=len(ids),coefficient_for_every_neuron=1,neuron_ids_0=ids))
        for neuron in ids:
            neurons.append(dict(task=task,option=str(name),neuron_id_0=int(neuron),channel_0=int(neuron//225),
                row_0=int(neuron%225//15),column_0=int(neuron%15),coefficient=1,
                previous_same_option_membership=bool(neuron in old[c]),max_prefix_selectivity=float(cache['contrast'][c,neuron]),
                best_prefix_bin=int(cache['best_bin'][c,neuron])))
    np.savez_compressed(folder/'selected_pools.npz',**values);write(folder/'selected_pools.json',pools);csv_write(folder/'selected_neurons.csv',neurons)
    np.savez_compressed(folder/'fitted_arrays.npz',unit_first_event_by_bin=events,prefix_probability=state['p'],
        integrated_target_share=state['q'],source_id=ref['source_id'],labels=ref['labels'],noise=ref['noise'],classes=ref['classes'],
        human_pooled_target_fraction=cells['target'],human_cell_bootstrap_percent=human['human_cell_bootstrap_percent'],
        weighted_causal_reference=weighted['reselected_causal'],unit_drop_target_share=drop['q'])
    result=dict(status='complete',task=task,images=len(first),classes=ref['classes'].tolist(),selected_start=chosen,
        selected_counts=best['counts'],unique_neurons=len(set.union(*supports)),metrics=metric(state['q'],cells),
        weighted_causal_reference_metrics=weighted_metrics,unit_drop_no_reselection_metrics=metric(drop['q'],cells),
        search_summary=[dict(name=r['name'],MSE=r['MSE'],MAE_pp=r['MAE_pp'],RMSE_pp=r['RMSE_pp'],counts=r['counts'],audit=r['audit']) for r in records],
        all_neuron_coefficients_one=True,bias=0,temperature=1,no_pool_normalization=True,no_image_loss=True,
        continuous_neuron_weights_fitted=False,noise_label_required_at_inference=False,DT_RT_targets_used=False,
        new_Wang_runs=0,remote_submissions=0,parent_files_or_jobs_modified=False,globally_optimal_claim=False,
        elapsed_seconds=time.monotonic()-started,optimizer=pin(HERE/'unit_optimizer_v2.py'))
    write(folder/'report.json',safe(result));return result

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
