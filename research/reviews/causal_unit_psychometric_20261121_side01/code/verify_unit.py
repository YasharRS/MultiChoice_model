"""Independent all-image audit of equal neuron coefficients and causal rates."""
import csv
import numpy as np
from run_unit_selection import HERE,ROOT,OUT,SOURCE,read,write,sha,pin,archive
import unit_causal_generator as gen


def main():
    report=read(OUT/'report.json');reg=read(HERE/'registration.json')
    assert reg['optimizer']['sha256']==sha(HERE/'unit_optimizer.py') and reg['runner']['sha256']==sha(HERE/'run_unit_selection.py')
    amendment=HERE/'registration_v2.json'
    if amendment.exists():
        revised=read(amendment)
        for key,name in (('optimizer','unit_optimizer_v2.py'),('runner','run_interleaved_selection.py'),('exact_cache','cached_lookup.py'),('base_optimizer','unit_optimizer.py')):
            assert revised[key]['sha256']==sha(HERE/name)
        assert not revised['objective_changed'] and revised['all_neuron_coefficients_one'] and not revised['candidate_set_changed']
    assert report['all_neuron_coefficients_one'] and not report['continuous_neuron_weights_fitted'] and not report['image_loss_used']
    assert report['new_Wang_runs']==report['remote_submissions']==0 and not report['parent_files_or_jobs_modified']
    assert np.all(gen.OUTPUT_TICK_EDGES[:-1]>=gen.OBSERVATION_TICK_EDGES[1:])
    tasks={};suffix_tests=0
    for task in ('3class','4class'):
        folder=OUT/task;meta=archive(SOURCE/'source_reference'/task/'conv3_first_bin.npz');first=meta['first_bin'];a=archive(folder/'evaluated_arrays.npz')
        selected=archive(folder/'selected_pools.npz');cap=gen.load_capsule(OUT/'candidate_packet'/task/'input_capsule.npz')
        pattern='interleaved_start_' if task=='4class' and amendment.exists() else 'start_'
        checkpoints=[read(folder/f'{pattern}{j}.json') for j in range(6)]
        chosen=min(range(6),key=lambda j:checkpoints[j]['MSE'])
        assert chosen==report['tasks'][task]['selected_start']
        n=len(first);k=int(task[0]);assert n==180*k
        assert not any(key.endswith('_weights') or 'bias_by' in key for key in selected)
        assert selected['all_neuron_coefficients_one'].item() and float(selected['softmax_temperature'])==1 and not selected['fitted_continuous_coefficients'].item()
        events=np.zeros((n,30,k),np.int32);allids=[]
        for c,name in enumerate(selected['classes']):
            ids=selected[f'{name}_neuron_ids_0'];assert len(ids)>0 and len(ids)==len(np.unique(ids)) and np.all((ids>=0)&(ids<90000))
            np.testing.assert_array_equal(ids,checkpoints[chosen]['supports'][c])
            for neuron in ids:
                bins=first[:,neuron];rows=np.flatnonzero(bins)
                np.add.at(events[:,:,c],(rows,bins[rows]-1),1)
            allids.extend(ids.tolist())
        np.testing.assert_array_equal(events,a['unit_events']);np.testing.assert_array_equal(events,cap['unit_first_event_by_bin'])
        counts=np.cumsum(events,axis=1,dtype=np.int64);z=np.exp(counts-counts.max(axis=2,keepdims=True));p=z/z.sum(axis=2,keepdims=True)
        np.testing.assert_allclose(p,a['prefix_probability'],rtol=0,atol=1e-14)
        gain=float(cap['task_output_unit_gain']);rates=np.zeros_like(p)
        for b in range(30):rates[:,b]=gain*events[:,b].sum(axis=1)[:,None]*p[:,b]/gen.SECONDS[b]
        np.testing.assert_allclose(rates,a['rates_hz'],rtol=0,atol=1e-10)
        dose=np.einsum('b,nbk->nk',gen.SECONDS,rates);q=dose/dose.sum(axis=1,keepdims=True)
        np.testing.assert_allclose(dose.sum(axis=1).mean(),report['tasks'][task]['reference_mean_dose'],rtol=0,atol=1e-12)
        assert np.isfinite(rates).all() and rates.min()>=0 and rates.max()*1e-4<=1
        np.testing.assert_allclose(q,a['integrated_share'],rtol=0,atol=2e-14)
        rng=np.random.default_rng(2026112185+k)
        for b in range(1,30):
            mutated=events.copy();mutated[:,b:]=rng.integers(0,4,mutated[:,b:].shape,dtype=np.int32)
            new=gen.rates_from_events(mutated,output_unit_gain=gain)
            np.testing.assert_array_equal(new[:,:b],gen.rates_from_events(events,output_unit_gain=gain)[:,:b]);suffix_tests+=1
        assert not gen.rates_from_events(np.zeros((2,30,k),np.int32),output_unit_gain=gain).any()
        pad=gen.bin_rates(cap,np.array([n-1,-1,0]));assert not pad[1].any();np.testing.assert_array_equal(pad[[0,2]],gen.bin_rates(cap,np.array([n-1,0])))
        forbidden={'labels','noise','human_choice_fraction','target_fraction','human_DT_s','human_RT_s'};assert not forbidden.intersection(cap)
        # Rebuild the human pooling directly from retained canonical trial rows.
        correct=np.zeros(k*5);total=np.zeros(k*5);subjects=set()
        with (SOURCE/'source_reference'/task/'behavioral_DT3_C1.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                i=int(row['vision_sample_index']);c=int(row['true_label_vision']);level=round(float(row['noise_level'])*100)
                assert row['valid_choice'].lower()=='true' and row['source_id']==a['source_id'][i]
                assert c==a['labels'][i] and level==a['noise'][i]
                cell=c*5+[68,74,80,86,92].index(level);total[cell]+=1;correct[cell]+=int(int(row['choice_vision'])==c);subjects.add(row['subject_id'])
        human=correct/total;assert len(subjects)==20
        np.testing.assert_allclose(human,a['human_pooled_target_fraction'],rtol=0,atol=1e-15)
        values=[]
        for c in range(k):
            for level in (68,74,80,86,92):
                use=(a['labels']==c)&(a['noise']==level);assert use.sum()==36;values.append(q[use,c].mean())
        error=(np.array(values)-human)*100;task_report=report['tasks'][task]
        np.testing.assert_allclose(abs(error).mean(),task_report['metrics']['unit_reselected']['MAE_pp'],rtol=0,atol=1e-12)
        sampled=archive(folder/'sampled_input_statistics.npz');assert not sampled['zero_draw_fraction'].any()
        variance=np.einsum('b,nbk->nk',gen.WIDTHS,rates*1e-4*(1-rates*1e-4))/(k*120)
        mean_z=float((sampled['mean_dose']-dose).sum()/np.sqrt(variance.sum()/4096))
        assert abs(mean_z)<7 and .97<sampled['variance_dose'].sum()/variance.sum()<1.03
        tasks[task]=dict(images=n,cells=k*5,all_coefficients_exactly_one=True,no_neuron_weight_arrays=True,temperature=1,bias=0,
            neuron_counts=task_report['selected_counts'],unique_physical_neurons=len(set(allids)),MAE_pp=float(abs(error).mean()),
            max_error_pp=float(abs(error).max()),new_memberships=task_report['new_memberships'],
            dose_mean_preserved=True,all_integer_events_verified=True,source_moments_passed=True,zero_source_draws=0)
    source_manifest=read(SOURCE/'delivery_manifest.json')
    for item in source_manifest['files']:assert sha(SOURCE/item['path'])==item['sha256']
    write(OUT/'numerical_QA.json',dict(status='passed',images=1260,class_noise_cells=35,future_suffix_tests=suffix_tests,
        tasks=tasks,source_delivery_unchanged=True,parent_files_or_jobs_modified=False,new_Wang_runs=0,remote_submissions=0,
        independent_scalar_event_reconstruction=True,code=pin(__file__)))
    print(dict(status='passed',images=1260,future_suffix_tests=suffix_tests,all_coefficients_one=True))


if __name__=='__main__':main()
