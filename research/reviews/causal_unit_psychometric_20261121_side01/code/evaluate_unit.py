"""Materialize and source-sample the final unit-neuron causal inputs, no Wang."""
from hashlib import sha256
import json
import shutil
import numpy as np
from run_unit_selection import HERE,ROOT,OUT,SOURCE,read,write,sha,pin,archive,csv_write,data,metric
import unit_causal_generator as gen

REPEATS=4096


def source_samples(task,rates,population):
    n,_,k=rates.shape;mean=np.zeros((n,k));variance=np.zeros_like(mean);shares=np.full_like(mean,np.nan)
    blocks=np.full((8,n,k),np.nan);zeros=np.zeros(n)
    for i in range(n):
        seed=int.from_bytes(sha256(f'unit-causal-side01|20261121|{task}|{i}'.encode()).digest()[:8],'little')
        rng=np.random.default_rng(seed)
        counts=rng.binomial(population*gen.WIDTHS[None,:,None],np.broadcast_to(rates[i]*1e-4,(REPEATS,30,k))).sum(axis=1)
        total=counts.sum(axis=1);dose=counts/population;mean[i]=dose.mean(axis=0);variance[i]=dose.var(axis=0,ddof=1);zeros[i]=np.mean(total==0)
        if np.all(total>0):
            fraction=counts/total[:,None];shares[i]=fraction.mean(axis=0);blocks[:,i]=fraction.reshape(8,-1,k).mean(axis=1)
        if (i+1)%180==0 or i+1==n:print(json.dumps(dict(task=task,input_source_images=i+1,total=n,Wang_runs=0)),flush=True)
    return dict(mean_dose=mean,variance_dose=variance,mean_current_share=shares,block_shares=blocks,zero_draw_fraction=zeros)


def main_task(task):
    folder=OUT/task;report=read(folder/'report.json')
    first,meta,ref,human,cache,old,eligible,cells,weighted=data(task)
    events=gen.events_from_neurons(first,folder/'selected_pools.npz',checkpoint_sha256=meta['checkpoint_sha256'].item(),activation_sha256=meta['activation_sha256'].item())
    prefix=gen.prefix_probability(events);mass=events.sum(axis=2);raw_total=mass.sum(axis=1);assert np.all(raw_total>0)
    expected_dose=float(archive(SOURCE/'source_reference'/task/'previous_comparison_arrays.npz')['previous_dose'].sum(axis=1).mean())
    gain=expected_dose/float(raw_total.mean());rates=gen.rates_from_events(events,output_unit_gain=gain)
    dose=(rates*gen.SECONDS[None,:,None]).sum(axis=1);q=dose/dose.sum(axis=1,keepdims=True)
    fitted=archive(folder/'fitted_arrays.npz')
    np.testing.assert_allclose(q[np.arange(len(q)),ref['labels']],fitted['integrated_target_share'],rtol=0,atol=1e-14)
    packet=OUT/'candidate_packet'/task;packet.mkdir(parents=True,exist_ok=True)
    cap=dict(unit_first_event_by_bin=events,classes=ref['classes'],source_id=ref['source_id'],
        geometry=meta['geometry'],checkpoint_sha256=meta['checkpoint_sha256'],activation_sha256=meta['activation_sha256'],
        selected_pools_sha256=np.array(sha(folder/'selected_pools.npz')),source_activity_sha256=np.array(sha(SOURCE/'source_reference'/task/'conv3_first_bin.npz')),
        task=np.array(task),all_neuron_coefficients_one=np.array(True),bias_is_zero=np.array(True),nominal_noise_required=np.array(False),
        softmax_temperature=np.array(1.),task_output_unit_gain=np.array(gain),rate_adapter=np.array(gen.ADAPTER),
        native_total_neurons=np.array(int(task[0])*1000),native_pool_size=np.array(int(task[0])*120),
        causal_bin_latency_ticks=np.array(gen.LATENCY_TICKS),observation_tick_edges=gen.OBSERVATION_TICK_EDGES,
        output_tick_edges=gen.OUTPUT_TICK_EDGES,default_sigma_hz=np.array(0.),dt_ms=np.array(.1),duration_ms=np.array(3000.),
        stimulus_on_ms=np.array(50.),stimulus_off_ms=np.array(566.7),output_gain_fitted_to_choices=np.array(False))
    np.savez_compressed(packet/'input_capsule.npz',**cap);shutil.copy2(folder/'selected_pools.npz',packet/'selected_pools.npz')
    np.savez_compressed(packet/'rates_all_images.npz',rates_hz=rates,prefix_probability=prefix,image_indices_0=np.arange(len(first)),source_id=ref['source_id'],
        observation_tick_edges=gen.OBSERVATION_TICK_EDGES,output_tick_edges=gen.OUTPUT_TICK_EDGES)
    cap=gen.load_capsule(packet/'input_capsule.npz');batches=0
    for start in range(0,len(first),20):
        ids=np.arange(start,min(start+20,len(first)));values=gen.materialize_schedule(cap,ids);batches+=1
        assert not values[:667].any() and not values[5667:].any()
        for b,(left,right) in enumerate(zip(gen.OUTPUT_TICK_EDGES[:-1],gen.OUTPUT_TICK_EDGES[1:])):
            np.testing.assert_array_equal(values[left:right],np.broadcast_to(rates[ids,b],values[left:right].shape))
        if start==0:np.savez_compressed(packet/'native_batch_000.npz',rates_hz=values,image_indices_0=ids,dt_ms=np.array(.1))
    sampled_path=folder/'sampled_input_statistics.npz'
    if sampled_path.exists():
        sampled=archive(sampled_path);assert sampled['rate_file_sha256'].item()==sha(packet/'rates_all_images.npz')
    else:
        sampled=source_samples(task,rates,int(task[0])*120)
        np.savez_compressed(sampled_path,**sampled,rate_file_sha256=np.array(sha(packet/'rates_all_images.npz')),repeats=np.array(REPEATS))
    assert not sampled['zero_draw_fraction'].any(),'Undefined source shares must not be imputed.'
    variance=np.einsum('b,nbk->nk',gen.WIDTHS,rates*1e-4*(1-rates*1e-4))/(int(task[0])*120)
    z=float((sampled['mean_dose']-dose).sum()/np.sqrt(variance.sum()/REPEATS));variance_ratio=float(sampled['variance_dose'].sum()/variance.sum())
    assert abs(z)<7 and .97<variance_ratio<1.03
    modes=dict(weighted_causal_reference=weighted['reselected_causal'],unit_drop_no_reselection=fitted['unit_drop_target_share'],unit_reselected=q,
        unit_reselected_Poisson_mean=sampled['mean_current_share'])
    scores={name:metric(value,cells) for name,value in modes.items()};rows=[];classrows=[]
    for score in scores.values():
        score['Pearson_r_class_noise']=float(np.corrcoef(score['means'],cells['target'])[0,1])
    lower,upper=np.quantile(human['human_cell_bootstrap_percent'],[.025,.975],axis=0)/100
    inside={name:int(np.sum((np.asarray(score['means'])>=lower)&(np.asarray(score['means'])<=upper))) for name,score in scores.items()}
    for c,name in enumerate(ref['classes']):
        for li,level in enumerate((68,74,80,86,92)):
            j=c*5+li;low,high=np.quantile(human['human_cell_bootstrap_percent'][:,j],[.025,.975])
            row=dict(task=task,class_name=str(name),noise_percent=level,images=36,human_percent=float(cells['target'][j]*100),
                human_range_low_percent=float(low),human_range_high_percent=float(high))
            for mode,value in scores.items():row[mode+'_percent']=float(value['means'][j]*100);row[mode+'_signed_error_pp']=float(value['signed_errors_pp'][j])
            rows.append(row)
        classrows.append(dict(task=task,class_name=str(name),neurons=report['selected_counts'][c],
            unit_drop_MAE_pp=float(np.abs(scores['unit_drop_no_reselection']['signed_errors_pp'][c*5:c*5+5]).mean()),
            unit_reselected_MAE_pp=float(np.abs(scores['unit_reselected']['signed_errors_pp'][c*5:c*5+5]).mean()),
            Poisson_MAE_pp=float(np.abs(scores['unit_reselected_Poisson_mean']['signed_errors_pp'][c*5:c*5+5]).mean())))
    csv_write(folder/'class_noise_comparison.csv',rows);csv_write(folder/'class_comparison.csv',classrows)
    np.savez_compressed(folder/'evaluated_arrays.npz',rates_hz=rates,prefix_probability=prefix,unit_events=events,integrated_share=q,integrated_dose=dose,
        source_id=ref['source_id'],classes=ref['classes'],labels=ref['labels'],noise=ref['noise'],human_pooled_target_fraction=cells['target'])
    result=dict(report)
    result.update(metrics=scores,output_unit_gain=gain,output_gain_fitted_to_choices=False,mean_dose=float(dose.sum(axis=1).mean()),
        cells_within_human_95_percent_resampling_range=inside,total_class_noise_cells=len(cells['target']),
        reference_mean_dose=expected_dose,min_image_dose=float(dose.sum(axis=1).min()),max_rate_hz=float(rates.max()),
        source_repeats=REPEATS,source_population=int(task[0])*120,source_mean_z=z,source_variance_ratio=variance_ratio,
        native_batches_checked=batches,observed_zero_source_draws=0,generator=pin(HERE/'unit_causal_generator.py'))
    selected=archive(folder/'selected_pools.npz')
    result['new_memberships']=[int((~np.isin(selected[f'{name}_neuron_ids_0'],old[c])).sum()) for c,name in enumerate(ref['classes'])]
    result['distinct_temporal_patterns_per_pool']=[len(np.unique(first[:,selected[f'{name}_neuron_ids_0']].T,axis=0)) for name in ref['classes']]
    write(folder/'evaluated_report.json',result);return result,rows,classrows


def main():
    packet=OUT/'candidate_packet';packet.mkdir(exist_ok=True);shutil.copy2(HERE/'unit_causal_generator.py',packet/'unit_causal_generator.py')
    tasks={};rows=[];classes=[];comparison=[]
    for task in ('3class','4class'):
        result,r,c=main_task(task);tasks[task]=result;rows.extend(r);classes.extend(c)
        for mode,score in result['metrics'].items():comparison.append(dict(task=task,mode=mode,**{k:score[k] for k in ('MAE_pp','RMSE_pp','max_error_pp','MSE','Pearson_r_class_noise')}))
    csv_write(OUT/'comparison.csv',comparison);csv_write(OUT/'class_noise_comparison.csv',rows);csv_write(OUT/'class_comparison.csv',classes)
    write(OUT/'report.json',dict(status='complete',all_images=1260,class_noise_cells=35,tasks=tasks,
        all_neuron_coefficients_one=True,continuous_neuron_weights_fitted=False,temperature=1,bias=0,
        image_loss_used=False,DT_RT_targets_used=False,Gaussian_sigma_hz=0,new_Wang_runs=0,remote_submissions=0,
        parent_files_or_jobs_modified=False,global_optimum_claim=False,scope='Fit on the same540/720 images to pooled class x noise psychometrics; no image-choice or timing fit.',
        units='One frozen task-wide scalar AFTER Softmax converts counts to physical source Hz and preserves reference mean dose. This is not a fitted neuron weight or a choice-loss parameter.',
        clock='30 bins observed50..550ms,causal output66.7..566.7ms; a future native consumer gate must stay open through566.7ms.',
        evaluation_code=pin(__file__),registration=pin(HERE/'registration.json')))


if __name__=='__main__':main()
