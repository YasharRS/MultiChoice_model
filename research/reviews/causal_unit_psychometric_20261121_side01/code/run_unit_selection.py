"""Independent side experiment: unit coefficients, causal pooled psychometrics.

Only new experiment directories are written. No main-thread input pointer,
Wang job, project policy, source model or existing output is modified.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[name]="1"
from datetime import datetime,timezone
from hashlib import file_digest
from pathlib import Path
import json
import csv
import time
import numpy as np
from unit_optimizer import unit_events,make_state,optimize,synthetic_check,MAX_TOTAL,SWAP_SHORTLIST,TOL,MAX_STEPS

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'output'/HERE.name
SOURCE=ROOT/'saved_results/causal_psychometric_reselection_20261121_01'
LEVELS=np.array([68,74,80,86,92])
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)
def sha(path):
    with Path(path).open('rb') as stream:return file_digest(stream,'sha256').hexdigest()
def pin(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size)
def archive(path):
    with np.load(path,allow_pickle=False) as z:return {key:z[key] for key in z.files}
def csv_write(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def safe(value):
    if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
    if isinstance(value,list):return [safe(v) for v in value]
    if isinstance(value,np.generic):return safe(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def data(task):
    folder=SOURCE/'source_reference'/task
    meta=archive(folder/'conv3_first_bin.npz');ref=archive(folder/'previous_comparison_arrays.npz')
    human=archive(folder/'pooled_human_targets.npz');cache=archive(folder/'prefix_candidate_cache.npz')
    previous=archive(SOURCE/'pooled_candidate_packet'/task/'selected_weights.npz')
    first=meta['first_bin'];n=len(first);k=int(task[0]);classes=ref['classes'].tolist()
    assert first.shape==(180*k,90000) and first.dtype==np.uint8 and first.max()<=30
    np.testing.assert_array_equal(previous['classes'],ref['classes'])
    assert previous['checkpoint_sha256'].item()==meta['checkpoint_sha256'].item()
    counts=human['counts_by_subject_cell'];correct=human['correct_by_subject_cell']
    target=correct.sum(axis=0)/counts.sum(axis=0)
    np.testing.assert_allclose(target,human['target_fraction'],rtol=0,atol=1e-15)
    group=ref['labels']*5+np.searchsorted(LEVELS,ref['noise'])
    indices=[np.flatnonzero(group==c) for c in range(k*5)];assert all(len(x)==36 for x in indices)
    cells=dict(labels=ref['labels'],group=group,indices=indices,target=target)
    previous_ids=[previous[f'{name}_neuron_ids_0'].astype(np.int64) for name in classes]
    eligible=[np.union1d(cache[f'ids_{c}'],previous_ids[c]).astype(np.int64) for c in range(k)]
    weighted=archive(SOURCE/task/'pooled_final/all_image_comparison.npz')
    return first,meta,ref,human,cache,previous_ids,eligible,cells,weighted


def seeds(first,cache,old,eligible):
    coverage=np.count_nonzero(first,axis=0);ranking=[];anchor=[]
    for c,ids in enumerate(eligible):
        ranking.append(ids[np.lexsort((ids,-cache['contrast'][c,ids]))])
        order=np.lexsort((ids,-cache['contrast'][c,ids],-coverage[ids]));anchor.append(int(ids[order[0]]))
    starts=[]
    for size in (4,16,64):starts.append((f'prefix_contrast_top_{size}',[set(map(int,rank[:size]))|{anchor[c]} for c,rank in enumerate(ranking)]))
    starts.append(('previous_neurons_all_unit',[set(map(int,ids))|{anchor[c]} for c,ids in enumerate(old)]))
    subset=[]
    for c,ids in enumerate(old):
        order=np.lexsort((ids,-cache['contrast'][c,ids]));subset.append(set(map(int,ids[order[:16]]))|{anchor[c]})
    starts.append(('previous_subset16_by_prefix_contrast',subset))
    rng=np.random.default_rng(2026112181)
    starts.append(('random_prefix_top4096_seed2026112181',[
        set(map(int,rng.choice(rank[:4096],min(16,len(rank)),replace=False)))|{anchor[c]} for c,rank in enumerate(ranking)]))
    # If a selected image is still silent, add an actual covering unit. No
    # synthetic event, floor current or bias is introduced.
    for _,supports in starts:
        covered=np.zeros(len(first),bool)
        for ids in supports:covered|=(first[:,list(ids)]>0).any(axis=1)
        while not covered.all():
            best=None
            for c,ids in enumerate(eligible):
                gain=(first[np.ix_(~covered,ids)]>0).sum(axis=0);j=int(np.argmax(gain))
                proposal=(int(gain[j]),-c,-int(ids[j]))
                if best is None or proposal>best[0]:best=(proposal,c,int(ids[j]))
            assert best[0][0]>0,'Some image has no eligible observed neurons.'
            _,c,neuron=best;supports[c].add(neuron);covered|=first[:,neuron]>0
    return starts


def metric(q,cells):
    values=q[np.arange(len(q)),cells['labels']] if q.ndim==2 else q
    means=np.array([values[x].mean() for x in cells['indices']]);err=means-cells['target']
    return dict(MSE=float(np.mean(err**2)),MAE_pp=float(abs(err).mean()*100),RMSE_pp=float(np.sqrt(np.mean(err**2))*100),
        max_error_pp=float(abs(err).max()*100),means=means.tolist(),signed_errors_pp=(err*100).tolist())


def main_task(task):
    started=time.monotonic();folder=OUT/task;folder.mkdir(exist_ok=True)
    first,meta,ref,human,cache,old,eligible,cells,weighted=data(task)
    initial=seeds(first,cache,old,eligible);records=[]
    drop=make_state(unit_events(first,[set(x) for x in old]),cells)
    weighted_metrics=metric(weighted['reselected_causal'],cells)
    print(json.dumps(dict(task=task,baseline_weighted_MAE_pp=weighted_metrics['MAE_pp'],baseline_unit_drop_MAE_pp=drop['MAE_pp'],
        eligible_counts=list(map(len,eligible)))),flush=True)
    for index,(name,supports) in enumerate(initial):
        checkpoint=folder/(f'start_{index}.json')
        if checkpoint.exists():
            result=read(checkpoint);assert result['optimizer_sha256']==sha(HERE/'unit_optimizer.py')
        else:
            def callback(record):
                progress=dict(task=task,start=index,start_name=name,**record)
                write(HERE/(task+'_progress.json'),progress)
                print(json.dumps(progress),flush=True)
            result=optimize(first,eligible,cells,supports,start_id=index,callback=callback)
            result.update(name=name,start_id=index,optimizer_sha256=sha(HERE/'unit_optimizer.py'))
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
        elapsed_seconds=time.monotonic()-started,optimizer=pin(HERE/'unit_optimizer.py'))
    write(folder/'report.json',safe(result));return result


def main():
    OUT.mkdir(parents=True,exist_ok=True);registration=HERE/'registration.json'
    if not registration.exists():
        write(registration,dict(schema='causal_unit_neuron_psychometric_selection_side_v1',created_at_utc=datetime.now(timezone.utc).isoformat(),
            authority='Side-conversation user explicitly requested rerunning selective-neuron selection for class x noise psychometrics with Softmax and causal currents, without neuron weighting.',
            scope='New isolated local experiment only. No parent-thread job, pointer, source, policy, active model or existing artifact changes.',
            images={'3class':540,'4class':720},class_noise_cells=35,
            sole_objective='Equal-cell mean squared error of integrated causal correct-option input share, averaged over36 images per cell, versus pooled human correct/valid-trial ratio.',
            coefficients='Every selected physical neuron contributes exactly1 per original first event. No fitted continuous weights, intercept, Softmax temperature or pool-size normalization.',
            causal_formula='E[b,k]=sum(selected first events,unit coefficients);p[b]=softmax(cumsum(E)[b]);lambda[b,k]=frozen_task_output_gain*sum_k(E[b,k])*p[b,k]/bin_seconds[b]. Output gain is only a common physical-unit calibration after Softmax, not fitted to choices.',
            clock='30 observation bins50..550ms; output66.7..566.7ms; native0.1ms clock; no future per-image total normalization.',
            search='Six fixed membership-only starts; scan exact losses for every eligible single addition/removal across all90000 spatial units. Exact swaps for every selected removal and up to256 best single additions plus64 seeded random unused additions/option. Choose minimum MSE only.',
            eligibility='All positive human-choice prefix-selective spatial neurons plus existing same-option seed memberships; no nominal-noise routing at inference.',
            continuous_neuron_weights_fitted=False,image_loss_used=False,DT_RT_targets_used=False,
            max_memberships=MAX_TOTAL,max_steps_per_start=MAX_STEPS,single_move_tolerance=TOL,swap_shortlist_per_option=SWAP_SHORTLIST,
            practical_stop_max_cell_error_pp=.01,globally_optimal_claim=False,
            source_delivery=pin(SOURCE/'delivery_manifest.json'),optimizer=pin(HERE/'unit_optimizer.py'),runner=pin(__file__)))
    else:
        reg=read(registration);assert reg['optimizer']['sha256']==sha(HERE/'unit_optimizer.py') and reg['runner']['sha256']==sha(__file__)
    write(OUT/'synthetic_QA.json',synthetic_check())
    reports={task:main_task(task) for task in ('3class','4class')}
    write(OUT/'fit_report.json',dict(status='complete',all_images=1260,class_noise_cells=35,tasks=reports,
        all_neuron_coefficients_one=True,continuous_neuron_weights_fitted=False,image_loss_used=False,
        new_Wang_runs=0,remote_submissions=0,parent_files_or_jobs_modified=False,registration=pin(registration)))


if __name__=='__main__':main()
