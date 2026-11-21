"""Verify frozen neuron IDs, causal source rates and aggregate fit; no search."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import sys
sys.dont_write_bytecode=True
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import csv
import importlib.util
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
LEVELS=np.array([68,74,80,86,92])
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def archive(path):
    with np.load(path,allow_pickle=False) as values:return {key:values[key] for key in values.files}
def sha(path):
    with Path(path).open('rb') as stream:return file_digest(stream,'sha256').hexdigest()


def events_from_ids(first,ids_by_option):
    result=np.zeros((len(first),30,len(ids_by_option)),np.int32)
    for option,ids in enumerate(ids_by_option):
        assert len(ids)>0 and len(ids)==len(np.unique(ids)) and np.all((ids>=0)&(ids<90000))
        for neuron in ids:
            bins=first[:,neuron];rows=np.flatnonzero(bins)
            np.add.at(result[:,:,option],(rows,bins[rows]-1),1)
    return result


def probability_and_share(events):
    scores=np.cumsum(events,axis=1,dtype=np.int64)
    values=np.exp(scores-scores.max(axis=2,keepdims=True));p=values/values.sum(axis=2,keepdims=True)
    dose=(events.sum(axis=2)[:,:,None]*p).sum(axis=1)
    assert np.all(dose.sum(axis=1)>0)
    return p,dose/dose.sum(axis=1,keepdims=True)


def main():
    parser=ArgumentParser();parser.add_argument('--report',type=Path);args=parser.parse_args()
    manifest=read(ROOT/'archive_manifest.json');provenance=read(ROOT/'archive_provenance.json')
    assert not provenance['participant_trial_data_included'] and not provenance['subject_level_count_arrays_included']
    forbidden=('subject','trial','human_choice_fraction')
    for item in manifest['files']:
        path=ROOT/item['path'];assert path.is_file() and sha(path)==item['sha256'],item['path']
        if path.suffix=='.npz':
            with np.load(path,allow_pickle=False) as values:
                assert not [key for key in values.files if any(word in key.lower() for word in forbidden)],item['path']
    for item in provenance['byte_identical_copies']:
        assert sha(ROOT/item['archived_relative'])==item['sha256']
    for item in provenance['derived_files']:assert sha(ROOT/item['path'])==item['sha256']
    spec=importlib.util.spec_from_file_location('unit_generator',ROOT/'candidate_packet/unit_causal_generator.py')
    generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)
    report=read(ROOT/'report.json');tasks={};suffix_tests=0
    with (ROOT/'class_noise_comparison.csv').open(encoding='utf-8-sig',newline='') as stream:table=list(csv.DictReader(stream))
    for task in ('3class','4class'):
        source=ROOT/'source_reference'/task;folder=ROOT/task;task_report=report['tasks'][task]
        meta=archive(source/'conv3_first_bin.npz');first=meta['first_bin'];ref=archive(source/'fit_reference.npz')
        selected=archive(folder/'selected_pools.npz');cap=generator.load_capsule(ROOT/'candidate_packet'/task/'input_capsule.npz')
        values=archive(folder/'evaluated_arrays.npz');human=archive(source/'pooled_human_targets_aggregate.npz')
        n=len(first);k=int(task[0]);assert first.shape==(180*k,90000) and first.dtype==np.uint8 and first.max()<=30
        assert selected['all_neuron_coefficients_one'].item() and selected['bias_is_zero'].item()
        assert not selected['fitted_continuous_coefficients'].item() and not selected['nominal_noise_required'].item()
        assert float(selected['softmax_temperature'])==1 and not any(key.endswith('_weights') for key in selected)
        np.testing.assert_array_equal(selected['classes'],ref['classes']);np.testing.assert_array_equal(selected['classes'],cap['classes'])
        np.testing.assert_array_equal(cap['source_id'],ref['source_id']);np.testing.assert_array_equal(values['source_id'],ref['source_id'])
        for key in ('checkpoint_sha256','activation_sha256'):assert selected[key].item()==meta[key].item()==cap[key].item()
        assert cap['selected_pools_sha256'].item()==sha(folder/'selected_pools.npz')
        assert cap['source_activity_sha256'].item()==sha(source/'conv3_first_bin.npz')
        assert not {'labels','noise','target_fraction','human_choice_fraction'}.intersection(cap)
        ids=[selected[f'{name}_neuron_ids_0'] for name in ref['classes']]
        assert list(map(len,ids))==task_report['selected_counts']
        assert len(set(np.concatenate(ids).tolist()))==task_report['unique_neurons']
        events=events_from_ids(first,ids);np.testing.assert_array_equal(events,values['unit_events'])
        np.testing.assert_array_equal(events,cap['unit_first_event_by_bin']);p,q=probability_and_share(events)
        np.testing.assert_allclose(p,values['prefix_probability'],rtol=0,atol=1e-14)
        gain=float(cap['task_output_unit_gain']);rates=gain*events.sum(axis=2)[:,:,None]*p/generator.SECONDS[None,:,None]
        np.testing.assert_allclose(rates,values['rates_hz'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(rates,generator.bin_rates(cap,np.arange(n)),rtol=0,atol=1e-10)
        np.testing.assert_allclose(q,values['integrated_share'],rtol=0,atol=2e-14)
        dose=np.einsum('b,nbk->nk',generator.SECONDS,rates)
        np.testing.assert_allclose(dose.sum(axis=1).mean(),task_report['reference_mean_dose'],rtol=0,atol=1e-12)
        target=human['correct_by_cell']/human['valid_by_cell']
        assert np.all(human['valid_by_cell']>0) and np.all((human['correct_by_cell']>=0)&(human['correct_by_cell']<=human['valid_by_cell']))
        np.testing.assert_array_equal(target,human['target_fraction'])
        np.testing.assert_allclose(target,values['human_pooled_target_fraction'],rtol=0,atol=1e-15)
        group=ref['labels']*5+np.searchsorted(LEVELS,ref['noise']);indices=[np.flatnonzero(group==j) for j in range(k*5)]
        assert all(len(index)==36 for index in indices)
        sampled=archive(folder/'sampled_input_statistics.npz');assert int(sampled['repeats'])==4096 and not sampled['zero_draw_fraction'].any()
        previous=archive(source/'previous_unit_pool_ids.npz');old_ids=[previous[f'{name}_neuron_ids_0'] for name in ref['classes']]
        _,old_q=probability_and_share(events_from_ids(first,old_ids))
        weighted=archive(folder/'weighted_reference_outputs.npz')['weighted_causal_reference']
        modes=dict(unit_reselected=q,unit_drop_no_reselection=old_q,weighted_causal_reference=weighted,unit_reselected_Poisson_mean=sampled['mean_current_share'])
        for name,output in modes.items():
            means=np.array([output[index,ref['labels'][index]].mean() for index in indices]);error=means-target
            score=task_report['metrics'][name]
            np.testing.assert_allclose(means,score['means'],rtol=0,atol=2e-14)
            for key,value in (('MAE_pp',abs(error).mean()*100),('RMSE_pp',np.sqrt(np.mean(error**2))*100),('max_error_pp',abs(error).max()*100),('Pearson_r_class_noise',np.corrcoef(means,target)[0,1])):
                np.testing.assert_allclose(value,score[key],rtol=0,atol=1e-10)
        pattern='start_' if task=='3class' else 'interleaved_start_'
        checkpoints=[read(folder/f'{pattern}{j}.json') for j in range(6)];winner=min(range(6),key=lambda j:checkpoints[j]['MSE'])
        assert winner==task_report['selected_start']
        for option in range(k):np.testing.assert_array_equal(ids[option],checkpoints[winner]['supports'][option])
        inside=0
        for j,(option,level) in enumerate((c,int(level)) for c in range(k) for level in LEVELS):
            row=next(row for row in table if row['task']==task and row['class_name']==str(ref['classes'][option]) and int(row['noise_percent'])==level)
            point=q[indices[j],option].mean()*100
            inside+=int(float(row['human_range_low_percent'])<=point<=float(row['human_range_high_percent']))
        assert inside==task_report['cells_within_human_95_percent_resampling_range']['unit_reselected']==k*5
        variance=np.einsum('b,nbk->nk',generator.WIDTHS,rates*1e-4*(1-rates*1e-4))/(k*120)
        z=float((sampled['mean_dose']-dose).sum()/np.sqrt(variance.sum()/4096));ratio=float(sampled['variance_dose'].sum()/variance.sum())
        assert abs(z)<7 and .97<ratio<1.03
        rng=np.random.default_rng(2026112185+k)
        for cut in range(1,30):
            changed=events.copy();changed[:,cut:]=rng.integers(0,4,changed[:,cut:].shape,dtype=np.int32)
            np.testing.assert_allclose(generator.rates_from_events(changed,output_unit_gain=gain)[:,:cut],rates[:,:cut],rtol=0,atol=1e-10);suffix_tests+=1
        assert np.all(generator.OUTPUT_TICK_EDGES[:-1]>=generator.OBSERVATION_TICK_EDGES[1:])
        native=generator.materialize_schedule(cap,np.array([0,n-1,-1]))
        assert native.shape==(30000,3,k) and not native[:,2].any() and not native[:667].any() and not native[5667:].any()
        assert not generator.rates_from_events(np.zeros((2,30,k),np.int32),output_unit_gain=gain).any()
        tasks[task]=dict(images=n,classes=ref['classes'].tolist(),selected_counts=list(map(len,ids)),unique_neurons=task_report['unique_neurons'],
            MAE_pp=task_report['metrics']['unit_reselected']['MAE_pp'],max_error_pp=task_report['metrics']['unit_reselected']['max_error_pp'],
            cells_inside_human_range=inside,source_mean_z=z,source_variance_ratio=ratio)
    result=dict(status='passed',files_verified=len(manifest['files']),images=1260,class_noise_cells=35,future_suffix_tests=suffix_tests,
        all_coefficients_one=True,Softmax_enabled=True,participant_trial_data_included=False,subject_level_count_arrays_included=False,
        new_optimization_runs=0,new_Wang_runs=0,manifest_sha256=sha(ROOT/'archive_manifest.json'),tasks=tasks)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
