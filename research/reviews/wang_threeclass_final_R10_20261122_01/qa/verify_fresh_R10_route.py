"""Offline50-raw verifier for exactly one prelocked fresh142 R10 experiment.

Default invocation performs source checks only. --verify is refused until a
completed selective download exposes all50 canonical raw batches. No APIs,
simulation, source draws, fitting, reader selection or replacement repeats.
"""
from argparse import ArgumentParser
from pathlib import Path,PurePosixPath
from hashlib import sha256
from datetime import datetime,timezone
import io,json,re,sys,zipfile
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];NATIVE=HERE/'native'
OUTPUT=ROOT/'output/threeclass_142_locked_R10_20261122_01'
APPROVED=ROOT/'output/threeclass_new_input_single540_20261122_01'
CAP='04a0dc35d2551bf3057b664a9aec2b1b8050adc8caa9083360834a351c1c9593'
POOLS='d80ffc7601f30684f1a9ae50b501ed30de19616d888e3198f69339dd4633bbdd'
NOTEBOOK='567739744fb3ca04170c4403706bbbbed4a70807908faeb4b4a6bc18a05ab7d6'
BUNDLE='f25145608a50b6e0ee8c09449bf43ba5f4fbde1d65d4aa547d03f0a2fd43964c'
READER=dict(window_ms=20.,threshold_hz=.1,gap_hz=2.,gate_ms=114.7,dwell_ms=0.)
sys.path.insert(0,str(ROOT/'work/threeclass_wang_native_sensitivity_20261122_01'))
import verify_native_campaign as q

def load_bytes(data):
    with np.load(io.BytesIO(data),allow_pickle=False)as z:return{k:z[k]for k in z.files}

def local_path(root,value):
    value=str(value).replace('\\','/');parts=PurePosixPath(value)
    assert not parts.is_absolute()and parts.parts and all(p not in['..','.','']and':'not in p for p in parts.parts)
    result=(Path(root)/Path(*parts.parts)).resolve();assert result.is_relative_to(Path(root).resolve())
    return result

def package_check():
    package=q.read(NATIVE/'package_manifest.json')
    assert package['notebook_sha256']==q.digest(package['notebook'])==NOTEBOOK
    assert package['bundle_sha256']==q.digest(NATIVE/'bundle.zip')==BUNDLE
    with zipfile.ZipFile(NATIVE/'bundle.zip')as z:files={n:z.read(n)for n in z.namelist()}
    index=json.loads(files['bundle_manifest.json'])['files'];assert index==package['files']
    for name,pin in index.items():assert sha256(files[name]).hexdigest()==pin,name
    for name in ['locked_R10_protocol.json','seed_registration.json','locked_profile.json']:
        assert files[name]==(NATIVE/name).read_bytes(),name
    protocol=json.loads(files['locked_R10_protocol.json']);seeds=json.loads(files['seed_registration.json'])
    assert q.digest(NATIVE/'locked_R10_protocol.json')==package['protocol_sha256']
    assert q.digest(NATIVE/'seed_registration.json')==package['seed_registration_sha256']==protocol['seed_registration_sha256']
    assert q.digest(NATIVE/'locked_profile.json')==package['locked_profile_sha256']==protocol['locked_profile_sha256']
    assert protocol['candidate']==package['candidate']
    assert protocol['candidate']['capsule_sha256']==CAP and protocol['candidate']['pools_sha256']==POOLS
    assert sha256(files['candidates/locked142/input_capsule.npz']).hexdigest()==CAP
    assert sha256(files['candidates/locked142/selected_pools.npz']).hexdigest()==POOLS
    cap=load_bytes(files['candidates/locked142/input_capsule.npz']);pools=load_bytes(files['candidates/locked142/selected_pools.npz'])
    names=['cow','dog','horse'];ids=[pools[n+'_neuron_ids_0']for n in names]
    assert list(map(len,ids))==[39,44,59]and len(set(np.concatenate(ids).tolist()))==141
    assert cap['unit_first_event_by_bin'].shape==(540,30,3)
    assert float(cap['task_output_unit_gain'])==.06689561310594624
    assert bool(cap['all_neuron_coefficients_one'])and bool(cap['bias_is_zero'])and float(cap['softmax_temperature'])==1.
    before=q.read(APPROVED/'qa/single_full540_new_input_verification.json')
    assert protocol['parameters']==before['parameters']and protocol['mu0']==before['mu0']==7.269928053606943
    assert protocol['reader']==READER and protocol['readers_tested']==1 and not protocol['reader_fit']
    assert protocol['confidence_window_ms']==50. and protocol['DT_offset_s']==q.DT_OFFSET
    q.eq(q.MAPPING,protocol['confidence_mapping'],'frozen mapping')
    assert protocol['original_stimulus_on_ms']==50. and protocol['decision_deadline_ms']==566.7
    assert protocol['native_neurons']==3000 and protocol['native_decision_pool_size']==360
    assert protocol['native_duration_ms']==3000. and protocol['actual_native_ticks_required']==30000
    assert protocol['data_images']==540 and protocol['repeats_per_image']==10
    assert protocol['data_launches_required']==50 and protocol['technical_neural_launches']==0
    for key in ['prefix_optimization_enabled','behavior_pilot','neural_parameter_search','source_search','reader_grid',
                'repeat_extension','repeat_selection','repeat_replacement','historical_repeats_included']:
        assert protocol[key]is False,key
    assert [p['repeat_ids']for p in protocol['workers']]==[list(range(5)),list(range(5,10))]
    assert [p['physical_gpu']for p in protocol['workers']]==[0,1]
    entries=seeds['launches'];assert len(entries)==50 and len({e['seed']for e in entries})==50
    assert {(e['repeat'],e['batch'])for e in entries}=={(r,b)for r in range(10)for b in range(5)}
    for e in entries:
        assert e['seed']==seeds['data_seed_base']+e['repeat']*100003+e['batch']*101
        assert 0<=e['seed']<2**32 and e['worker_id']==(0 if e['repeat']<5 else 1)
    history_path=Path(seeds['historical_audit_file'])
    assert q.digest(history_path)==seeds['historical_audit_sha256']and seeds['zero_historical_overlap']
    history=q.read(history_path);assert history['status']=='passed_accessible_historical_metadata_nonoverlap'
    item=next(e for e in history['candidate_bases']if e['seed_base']==seeds['data_seed_base'])
    assert item['distinct_seeds']==50 and item['uint32_safe']and not item['historical_overlaps']
    return package,protocol,seeds,cap,files

def download_gate(packet,allow_recovery):
    """Metadata-only first gate; never inspect fresh raw without full transfer."""
    packet=Path(packet).resolve();path=packet/'native_download_receipt.json'
    if not path.is_file():raise RuntimeError('No completed50-raw download receipt; native verification was not started.')
    receipt=q.read(path);status=str(receipt.get('status','')).lower()
    complete=status in['complete','downloaded_pending_independent_raw_qa','downloaded_complete_pending_independent_qa']
    error_complete=allow_recovery and status=='partial_error_evidence_preserved'
    if not(complete or error_complete):raise RuntimeError('Download not complete; no raw verification performed: '+status)
    count=receipt.get('data_raw_files',receipt.get('raw_unique_SHA_fetched_once',receipt.get('raw_files')))
    if count!=50:raise RuntimeError('Exactly50 fully transferred raw batches required; received '+str(count))
    if len(list((packet/'native_raw').glob('r*_b*.npz')))!=50:raise RuntimeError('Canonical50raw exposure incomplete.')
    assert Path(receipt['packet_root']).resolve()==packet
    return receipt

def known_metadata_failure(failure):
    """Only the frozen runner's final result JSON numpy-scalar failure qualifies."""
    if failure.get('status')!='failed'or failure.get('error_type')!='TypeError':return False
    if not re.fullmatch(r'Object of type (?:bool|bool_|int32|int64|float32|float64) is not JSON serializable',failure.get('error','')):return False
    trace=failure.get('traceback','')
    if not all(x in trace for x in ['locked_r10_runner.py','native_session.py','in main','in write_json','json.dump']):return False
    if not re.search(r'write_json\(root\s*/\s*[\'\"]result\.json[\'\"]',trace):return False
    if any(x in trace for x in ['in _run_native_batch','in _launch','in prepare','in combine','in load_locked_bank']):return False
    return True

def verify(packet=OUTPUT,evidence=None,out=None,allow_recovery=False):
    packet=Path(packet).resolve();download=download_gate(packet,allow_recovery)
    evidence=Path(evidence or download['evidence_root']).resolve()
    target=Path(out or packet/'qa')/'independent_fresh_R10_route.json'
    if target.exists():raise RuntimeError('Preserve completed QA receipt; use a separate output directory.')
    package,protocol,seeds,cap,payload_files=package_check()
    assert(evidence/'locked_R10_protocol.json').read_bytes()==(NATIVE/'locked_R10_protocol.json').read_bytes()
    payload=evidence/'payload'
    for name,pin in package['files'].items():assert q.digest(payload/name)==pin,('Downloaded payload changed',name)
    result_path=evidence/'result.json';failure_path=evidence/'failure.json';recovery=False;failure=None
    if result_path.is_file():
        if str(download.get('status','')).lower()=='partial_error_evidence_preserved':
            raise RuntimeError('Terminal ERROR is only recoverable here for the exact known missing-result JSON failure; inspect other cloud errors separately.')
        cloud_result=q.read(result_path);assert cloud_result['status']=='complete'
        assert cloud_result['mode']=='prelocked142_fresh_actual_R10'
        assert cloud_result['native_data_trials']==5400 and cloud_result['native_data_launches']==50
        assert cloud_result['technical_neural_launches']==0 and cloud_result['no_new_fit_or_selection']
        assert cloud_result['no_historical_repeats_included']and not failure_path.exists()
    else:
        if not allow_recovery or not failure_path.is_file():raise RuntimeError('Cloud result missing; recovery not authorized or no failure evidence.')
        failure=q.read(failure_path)
        if not known_metadata_failure(failure):raise RuntimeError('Unrecognized cloud failure; no metadata recovery or QA pass allowed.')
        recovery=True;cloud_result=None
    rawdir=packet/'native_raw';analysis=packet/'native_analysis'
    manifest_path=rawdir/'dataset_manifest.json';summary_path=analysis/'summary.json'
    expected_files=download.get('files_sha256',{})
    assert expected_files.get('native_raw/dataset_manifest.json')==q.digest(manifest_path),'Downloaded manifest hash receipt missing/mismatched'
    assert expected_files.get('native_analysis/summary.json')==q.digest(summary_path),'Downloaded safe summary hash receipt missing/mismatched'
    manifest=q.read(manifest_path);summary=q.read(summary_path)
    assert manifest['status']=='complete_verified'and manifest['repeat_ids']==list(range(10))and manifest['image_indices']==list(range(540))
    assert manifest['schema']=='locked_R10_two_worker_combined_native_dataset_v1'
    assert manifest['actual_native_ticks']==30000 and manifest['actual_native_duration_ms']==3000.
    assert manifest['prefix_optimization_enabled']is False and len(manifest['batches'])==50
    assert manifest['parameters']==protocol['parameters']and manifest['mu0']==protocol['mu0']
    assert summary['status']=='complete_pending_independent_raw_QA_and_uncertainty'
    assert summary['mode']=='prospectively_locked142_fresh_actual_R10'
    assert summary['readers_tested']==1 and summary['reader_config']==READER
    assert summary['native_trials']==5400 and summary['repeats_per_image']==10 and summary['data_launches']==50
    assert summary['dataset_manifest_sha256']==q.digest(manifest_path)
    for key in ['circuit_refitted','input_refitted','reader_refitted','confidence_mapping_refitted','DT_offset_refitted','repeat_selection','repeat_replacement']:
        assert summary[key]is False,key
    assert summary['no_historical_repeat_included']and summary['confidence_C1_mask_fixed']
    assert summary['confidence_window_ms']==50. and summary['DT_offset_s']==q.DT_OFFSET and summary['decision_deadline_ms']==566.7
    q.eq(q.MAPPING,summary['confidence_mapping'],'summary map')
    if cloud_result is not None:q.eq(summary,cloud_result['summary'],'top-level summary')
    hardware=q.read(evidence/'cuda_toolchain_probe.json')
    assert len(hardware['devices'])==2 and all(d['name']=='Tesla T4'and d['runtime']==12080 for d in hardware['devices'])
    assert 'V12.8.93'in hardware['nvcc']
    # Distinguish each original worker identity from the new combined identity.
    workers={};batch_origins={};worker_pins={}
    for ref in manifest['worker_datasets']:
        wid=int(ref['worker_id']);assert wid in[0,1]and wid not in workers
        path=local_path(evidence,ref['relative_path']);wm=q.read(path)
        assert q.digest(path)==ref['sha256']
        assert wm['dataset_identity_sha256']==ref['worker_dataset_identity_sha256']
        assert wm['status']=='complete_verified'and wm['repeat_ids']==protocol['workers'][wid]['repeat_ids']
        assert wm['actual_native_ticks']==30000 and len(wm['batches'])==25
        assert wm['parameters']==protocol['parameters']and wm['mu0']==protocol['mu0']
        assert wm['engine_identity']['input_capsule_sha256']==CAP and wm['engine_identity']['selected_pools_sha256']==POOLS
        assert wm['config']==manifest['config']and wm['engine_identity']==manifest['engine_identity']
        result=q.read(evidence/'native'/('worker_'+str(wid))/'worker_result.json')
        assert result['status']=='complete'and result['worker_id']==wid and result['dataset_manifest_sha256']==ref['sha256']
        assert result['data_launches']==25 and result['data_trials']==2700 and result['technical_neural_launches']==0
        assert result['actual_native_ticks']==30000
        assert result['repeat_ids']==wm['repeat_ids']and result['logical_gpu_id']==0
        assert str(result['physical_gpu_visible_device'])==str(protocol['workers'][wid]['physical_gpu'])
        workers[wid]=dict(manifest=wm,path=path,root=evidence/'native'/('worker_'+str(wid)),ref=ref)
        worker_pins[wid]=ref['sha256']
        for b in wm['batches']:
            key=(b['repeat'],b['batch']);assert key not in batch_origins;batch_origins[key]=(wid,b)
    assert set(workers)=={0,1}and len(batch_origins)==50
    # Verify the frozen runtime handoff without claiming GPU parameter readback.
    native_text=(payload/'code/native_session.py').read_text()
    full_text=(payload/'code/full_native_session.py').read_text()
    ext_text=(payload/'native_source/decision/extended.py').read_text()
    graph_text=(payload/'native_source/decision/synaptic_precision_graph.py').read_text()
    assert 'config=dict(self.config.to_dict(), w_plus=canonical["w_plus"], w_minus=canonical["w_minus"])'in native_text
    assert 'run_args=self.model.run_args(schedule,parameters)'in full_text
    assert "self.E.fit_wp:v['wp'],self.E.fit_wm:v['wm']"in ext_text
    assert 'selective*(fit_wm*nmda_total+(fit_wp-fit_wm)*nmda_pool)'in graph_text
    assert 'selective*(fit_wm*arrivals_e_total+(fit_wp-fit_wm)*arrivals_e_pool)'in graph_text
    sys.path.insert(0,str(payload/'native_source'))
    from decision.config import WangConfig
    from decision.synaptic_precision import SynapticCircuit,parameter_vectors
    base=workers[0]['manifest']['engine_identity']['config']
    config=WangConfig(**{k:base[k]for k in ['n_choices','batch_size','dt_ms','duration_ms','stim_on_ms','stim_off_ms','seed','total_neurons']})
    theta=SynapticCircuit.from_dict(protocol['parameters']);assert theta.to_dict()==protocol['parameters']
    packed=parameter_vectors(config,theta);vector_ranges={}
    for key,value in [('wp',theta.w_plus),('wm',theta.w_minus),('inhibition_e',theta.inhibition_scale),('inhibition_i',theta.inhibition_scale),
      ('tau_nmda_ms',theta.tau_nmda_ms),('excitatory_tau_ms',theta.excitatory_tau_ms)]:
        assert np.all(packed[key]==value)
        vector_ranges[key]=dict(shape=list(packed[key].shape),minimum=float(packed[key].min()),maximum=float(packed[key].max()))
    del packed
    combined_expected=q.canonical_sha(dict(worker_datasets=manifest['worker_datasets'],locked_protocol_sha256=q.digest(evidence/'locked_R10_protocol.json')))
    assert combined_expected==manifest['dataset_identity_sha256']
    assert manifest['dataset_identity_sha256']not in{w['manifest']['dataset_identity_sha256']for w in workers.values()}
    checker=q.Campaign.__new__(q.Campaign);checker.raw={};checker.decode_cache={}
    checker.ref=q.load(APPROVED/'data/human_reference_3class.npz')
    for key in['human_accuracy','human_DT_s','human_confidence']:checker.ref[key]=checker.ref[key].reshape(-1)
    checker.mapping=summary['confidence_mapping'];assert checker.ref['confidence_C1_mask'].sum()==418
    ref=q.load(payload/'reference/aggregate_reference.npz')
    for key in['labels','noise','source_id','confidence_C1_mask','human_accuracy','human_DT_s','human_confidence']:
        q.eq(checker.ref[key].reshape(-1),ref['3class__'+key].reshape(-1),'reference '+key)
    rates=q.old.source_rates(cap,protocol['mu0']);edges=cap['output_tick_edges'];expected=q.batches_for(range(540))
    registered={(b['repeat'],b['batch']):b for b in seeds['launches']}
    checks=[];seen=set();data_keys=set();seed_values=set();count_hashes=[];contracts={};compile_checks={};rng_paths=set();max_rate_error=0.
    batches=sorted(manifest['batches'],key=lambda b:(b['repeat'],b['batch']))
    for batch in batches:
        rep,bi=int(batch['repeat']),int(batch['batch']);key=(rep,bi);assert key not in seen;seen.add(key)
        wid,original=batch_origins[key];worker=workers[wid];wm=worker['manifest'];wr=worker['root']
        assert batch['worker_id']==wid and batch['worker_manifest_sha256']==worker_pins[wid]
        assert batch['worker_dataset_identity_sha256']==wm['dataset_identity_sha256']
        assert batch['name']==f'r{rep:02d}_b{bi:02d}'and batch['raw_sha256']==original['raw_sha256']
        source_alias=local_path(evidence,batch['original_relative_raw_path'])
        assert source_alias==worker['path'].parent/(batch['name']+'.npz')
        path=rawdir/(batch['name']+'.npz');pin=q.digest(path)
        assert pin==batch['raw_sha256']==expected_files.get('native_raw/'+path.name)
        if source_alias.exists():assert q.digest(source_alias)==pin
        z=q.load(path);counts=z['pool_counts']
        assert counts.dtype==np.uint16 and counts.shape==(128,3,30000)and counts.min()>=0 and counts.max()<=360
        assert int(z['actual_native_ticks'])==int(z['collector_observed_ticks'])==int(z['collector_preallocated_ticks'])==30000
        assert int(z['collector_discarded_unobserved_ticks'])==0
        assert float(z['actual_native_duration_ms'])==float(z['compiled_horizon_ms'])==3000.
        q.eq(z['time_ms'],np.arange(30000)*.1,'full clock',1e-9)
        q.eq(z['image_indices_0'],expected[bi]['ids'],'IDs',0);q.eq(z['phase'],expected[bi]['phase'],'phases')
        seed=int(z['seed']);assert seed==int(z['compiled_executable_reported_seed'])==registered[key]['seed']==batch['seed']
        assert registered[key]['worker_id']==wid and seed not in seed_values;seed_values.add(seed)
        assert int(z['repeat'])==rep and int(z['pool_size'])==360 and float(z['mu0'])==protocol['mu0']
        assert json.loads(z['parameters_json'].item())==protocol['parameters']
        # Raw identity MUST equal its original worker, never the combined ID.
        assert z['dataset_identity_sha256'].item()==wm['dataset_identity_sha256']==batch['worker_dataset_identity_sha256']
        assert bool(z['all_neuron_coefficients_one'])and float(z['Gaussian_sigma_hz'])==0.
        assert z['source_commit'].item()==protocol['source_commit']
        assert z['causal_input_adapter'].item()=='causal_unit_neuron_psychometric_v1'
        physical=q.old.batch_rates(rates,z['image_indices_0'],z['phase'])
        np.testing.assert_allclose(z['input_bin_rates_hz'],physical,rtol=1e-12,atol=1e-24)
        max_rate_error=max(max_rate_error,float(abs(z['input_bin_rates_hz']-physical).max()))
        assert np.isfinite(physical).all()and physical.min()>=0 and physical.max()*.0001<1.
        q.eq(z['input_rate_tick_edges'],edges,'input clock',0)
        assert q.old.schedule_sha(z['input_bin_rates_hz'],edges)==z['input_schedule_sha256'].item()==batch['input_sha256']
        contract_path=local_path(wr,z['prefix_equivalence_receipt_relative'].item());contract_pin=z['prefix_equivalence_sha256'].item()
        assert q.digest(contract_path)==contract_pin
        if wid not in contracts:
            contract=q.read(contract_path)
            assert contract['status']=='full_duration_native_required_no_prefix_test'
            assert contract['selected_runtime_ticks']==30000 and contract['selected_runtime_duration_ms']==3000.
            assert contract['compiled_horizon_ms']==contract['unchanged_network_run_duration_ms']==3000.
            assert not contract['prefix_optimization_enabled']and contract['prefix_callback_count']==0 and contract['technical_neural_launches']==0
            assert contract['data_launches_required']==25 and contract['global_R10_data_launches_required']==50
            assert contract['worker_id']==wid and contract['worker_repeat_ids']==protocol['workers'][wid]['repeat_ids']
            assert str(contract['physical_GPU_visible_device'])==str(protocol['workers'][wid]['physical_gpu'])
            contracts[wid]=dict(contract=contract,sha256=contract_pin,path=str(contract_path))
        assert contracts[wid]['sha256']==contract_pin and contracts[wid]['contract']['executable_sha256']==z['executable_sha256'].item()
        rngpath=local_path(wr,z['rng_receipt_relative'].item());rngpin=z['rng_receipt_sha256'].item()
        assert q.digest(rngpath)==rngpin==batch['rng_receipt_sha256']and rngpath not in rng_paths;rng_paths.add(rngpath)
        rng=q.read(rngpath);stdout=local_path(rngpath.parent,rng['stdout_filename']);assert q.digest(stdout)==rng['stdout_sha256']
        assert rng['seed']==seed and rng['stop_ticks']==0 and rng['worker_id']==wid and rng['parameters']==protocol['parameters']
        assert rng['mu0']==protocol['mu0']and rng['input_capsule_sha256']==CAP and not rng['exact_source_events_verified']
        assert rng['schedule_sha256']==z['input_schedule_sha256'].item()and rng['executable_sha256']==z['executable_sha256'].item()
        assert q.canonical_sha(rng['geometry'])==rng['geometry_sha256']and rng['geometry']==wm['engine_identity']['config']
        assert dict(rng['geometry'],w_plus=rng['parameters']['w_plus'],w_minus=rng['parameters']['w_minus'])==wm['config']
        text=stdout.read_text()
        assert re.findall(r'^\s*NATIVE_RNG_SEED (\d+)\s*$',text,re.M)==[str(seed)]
        assert re.findall(r'^\s*NATIVE_STOP_AFTER_TICKS (\d+)\s*$',text,re.M)==['0']
        parsed=[]
        for match in re.finditer(r'^\s*INFO generating (\d+) (\w+) every (\d+) clock cycles for (\S+)\s*$',text,re.M):
            count,kind,interval,obj=match.groups();parsed.append(dict(generation_order=len(parsed),codeobject=obj,distribution=kind,numbers_per_generation=int(count),clock_cycles_per_generation=int(interval)))
        assert parsed==rng['ordered_rng_layout']and q.canonical_sha(parsed)==rng['rng_layout_sha256']and rng['rng_layout_valid']
        if wid not in compile_checks:
            candidates=list((wr/'_compile_receipts').rglob('compile_receipt.json'))
            matches=[p for p in candidates if q.digest(p)==z['compile_receipt_sha256'].item()];assert len(matches)==1
            cp=matches[0];compiled=q.read(cp);main=cp.parent/'generated_main_runtime_seed_full_duration.cu'
            assert compiled['config']==rng['geometry']and compiled['logical_gpu_id']==0
            assert compiled['brian2_version']=='2.10.1'
            assert str(compiled['cuda_visible_devices'])==str(protocol['workers'][wid]['physical_gpu'])
            assert compiled['prefix_callback_count']==0 and not compiled['prefix_optimization_enabled']and compiled['extra_technical_neural_launches']==0
            assert compiled['network_run_duration_still_3000ms']and compiled['neural_equations_templates_unchanged']and not compiled['generated_codeobjects_changed']
            assert q.digest(main)==compiled['runtime_seed_full_duration_main_sha256']
            source=main.read_text();assert source.count('network.run(3.0, NULL, 10.0);')==1
            assert source.index('set_from_command_line(args);')<source.index('network.run(3.0, NULL, 10.0);')
            assert q.canonical_sha(q.read(cp.parent/'generated_codeobject_hashes.json'))==rng['codeobjects_sha256']
            compile_checks[wid]=dict(path=str(cp),sha256=q.digest(cp),executable_sha256=compiled['executable_sha256'],
              codeobjects_sha256=rng['codeobjects_sha256'])
        assert compile_checks[wid]['sha256']==z['compile_receipt_sha256'].item()
        assert compile_checks[wid]['executable_sha256']==z['executable_sha256'].item()
        assert compile_checks[wid]['codeobjects_sha256']==rng['codeobjects_sha256']
        keys={(rep,int(i))for i in z['image_indices_0'][z['phase']=='data']}
        assert not(data_keys&keys);data_keys.update(keys)
        countpin=sha256(counts.tobytes()).hexdigest();count_hashes.append(countpin)
        checks.append(dict(name=batch['name'],repeat=rep,batch=bi,worker_id=wid,raw_sha256=pin,pool_counts_sha256=countpin,
          seed=seed,worker_dataset_identity_sha256=wm['dataset_identity_sha256'],rng_receipt_sha256=rngpin))
        checker.raw[pin]=dict(path=str(path),ids=z['image_indices_0'],phase=z['phase'],repeat=rep,seed=seed)
        del z,counts
    assert seen=={(r,b)for r in range(10)for b in range(5)}and len(seed_values)==len(rng_paths)==50
    assert data_keys=={(r,i)for r in range(10)for i in range(540)}and len(set(count_hashes))==50
    assert len(contracts)==len(compile_checks)==2
    assert all(sum(c['worker_id']==w for c in checks)==25 for w in[0,1])
    # Independently decode precisely ONE frozen reader, pooled and every repeat.
    checker.raw_decodes(dict(manifest,batches=batches),[READER])
    computed,arrays=checker.aggregate(dict(manifest,batches=batches),READER)
    saved_path=analysis/'locked_reader_arrays.npz';saved=q.load(saved_path)
    assert expected_files.get('native_analysis/locked_reader_arrays.npz')==q.digest(saved_path)
    remote=summary['fixed_reader'];assert q.config(remote)==READER
    fields=['accuracy_MAE_pp','DT_MAE_ms','confidence_MAE_points','response_fraction','confidence_C1_coverage','C1_defined','C1_total',
      'native_trials','pre_stimulus_crossings','all_cells_defined','technical_eligible','per_repeat_metrics','choice_constraint_pass','accuracy_percent','class_recalls']
    q.eq({k:computed[k]for k in fields},remote,'independent pooled and repeat metrics',1e-9)
    for key,value in arrays.items():
        if key in saved:q.eq(value,saved[key],'capture '+key,1e-9)
    assert computed['native_trials']==5400 and computed['C1_total']==4180 and len(computed['per_repeat_metrics'])==10
    assert set(arrays['repeat_ids'])==set(range(10))
    numeric=bool(computed['accuracy_MAE_pp']<=protocol['acceptance']['choice_MAE_pp']and computed['DT_MAE_ms']<=protocol['acceptance']['DT_MAE_ms'])
    q.eq(dict(primary_numeric_pass=numeric,stricter_choice_8p14_pass=computed['accuracy_MAE_pp']<8.14,
      confidence_secondary=True,formal_final_acceptance_claimed=False,independent_raw_QA_and_uncertainty_report_required=True),summary['acceptance'],'acceptance')
    basic_all=[];C1_all=[]
    assert len(summary['repeat_guards'])==10
    for row in computed['per_repeat_metrics']:
        basic=bool(row['controls']['eligible']and row['response_fraction']>=.95 and row['pre_stimulus_crossings']==0 and row['all_cells_defined']and row['accuracy_percent']>100/3 and min(row['class_recalls'])>0)
        cg=row['confidence_C1_coverage']>=.95;basic_all.append(basic);C1_all.append(cg)
        guard=next(x for x in summary['repeat_guards']if x['repeat']==row['repeat'])
        q.eq(dict(native_controls_and_response_pass=basic,confidence_C1_guard_pass=cg,complete_registered_reader_guard_pass=row['technical_eligible'],C1_defined=row['C1_defined'],C1_total=418,choice_strict_8p14_pass=row['accuracy_MAE_pp']<8.14),guard,'repeat guard')
    q.eq(dict(native_controls_and_response_all_repeats_pass=all(basic_all),confidence_C1_guard_all_repeats_pass=all(C1_all),complete_registered_reader_guards_all_repeats_pass=computed['technical_eligible']),summary['acceptance'],'separate guard outcomes')
    target.parent.mkdir(parents=True,exist_ok=True)
    independent_path=target.parent/'independent_fresh_locked_reader_arrays.npz';assert not independent_path.exists()
    np.savez_compressed(independent_path,**arrays)
    recovery_receipt=None
    if recovery:
        recovered=analysis/'result_recovered.json'
        value=dict(status='complete_neural_data_with_documented_cloud_metadata_error',recovered_locally=True,cloud_job_status='ERROR',
          original_cloud_result_missing=True,known_error=failure['error'],original_failure_sha256=q.digest(failure_path),
          actual_data_images=540,actual_repeats=10,actual_native_trials=5400,actual_data_launches=50,technical_neural_launches=0,
          dataset_manifest_sha256=q.digest(manifest_path),safe_original_summary_sha256=q.digest(summary_path),safe_original_summary=summary,
          independent_replay_passed=True,no_new_fits_or_neural_runs=True,formal_fit_acceptance_claimed=False,
          elapsed_s_not_reconstructed=True,original_cloud_files_modified=False)
        if recovered.exists():q.eq(q.safe(value),q.read(recovered),'Existing explicitly recovered metadata')
        else:recovered.write_text(json.dumps(q.safe(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')
        recovery_receipt=dict(status='known_final_metadata_JSON_failure_recovered_locally',failure_path=str(failure_path),failure_sha256=q.digest(failure_path),
          original_cloud_status='ERROR',original_result_json_absent=True,independent_all50raw_and_reader_replay_passed=True,
          safe_original_summary_sha256=q.digest(summary_path),recovered_path=str(recovered),recovered_sha256=q.digest(recovered),
          no_original_result_or_source_overwritten=True,no_neural_rerun=True,no_fit_or_repeat_replacement=True)
        (target.parent/'fresh_R10_metadata_recovery_receipt.json').write_text(json.dumps(recovery_receipt,indent=2)+'\n',encoding='utf-8')
    report=dict(status='passed',validation_scope='Exact prelocked142/p006 freshR10, all540 eachrepeat, full3s, ONE reader independently replayed.',
      native_data_and_reader_replay_passed=True,cloud_result_complete=not recovery,cloud_metadata_failure_recovery_used=recovery,
      cloud_job_status='ERROR'if recovery else'COMPLETE',
      cloud_metadata_failure=failure,recovery=recovery_receipt,packet_root=str(packet),evidence_root=str(evidence),
      actual_data_images=540,actual_repeats=10,actual_native_trials=5400,actual_data_launches=50,technical_neural_launches=0,
      memberships=[39,44,59],unique_visual_units=141,source_capsule_sha256=CAP,source_pools_sha256=POOLS,
      p006_parameters=protocol['parameters'],mu0=protocol['mu0'],reader=READER,readers_evaluated=1,
      confidence_mapping=protocol['confidence_mapping'],confidence_window_ms=50.,fixed_C1_images_per_repeat=418,DT_offset_s=q.DT_OFFSET,
      actual_native_ticks=30000,actual_native_duration_ms=3000.,reader_deadline_ms=566.7,prefix_optimization_enabled=False,
      raw_batch_checks=checks,all50count_arrays_unique=True,all540_image_repeat_keys_unique=True,all50registered_seeds_verified=True,
      worker_manifest_sha256=worker_pins,full_duration_contracts=contracts,compile_checks=compile_checks,
      raw_identity_semantics='Raw identities remain each original worker dataset identity; combined identity separately validated from worker-manifest hashes. No raw==combined identity assumption.',
      compile_geometry_semantics='RNG/compile geometry contain immutable1.6/.894 base defaults; actual canonicalp006 parameters and manifestwp/wm overlay checked separately; no CUDA parameter readback claimed.',
      runtime_handoff_verified_by_pinned_source_main_and_launch_records=True,runtime_parameter_vector_ranges=vector_ranges,
      actual_CUDA_parameter_readback_performed=False,
      actual_sensory_event_fingerprints_recorded=False,maximum_source_rate_formula_error_hz=max_rate_error,
      fixed_reader_result={k:computed[k]for k in fields},independent_arrays=str(independent_path),
      independent_arrays_sha256=q.digest(independent_path),original_locked_arrays_sha256=q.digest(saved_path),
      primary_numeric_pass=numeric,complete_reader_guard_all_repeats_pass=computed['technical_eligible'],formal_fit_success_not_asserted=True,
      uncertainty_inference_still_separate=True,new_image_holdout=False,new_neural_runs=0,new_fits=0,source_sampling_runs=0,remote_actions=0,
      no_failed_repeat_dropped_or_replaced=True,no_historical_neural_repeats_included=True,
      package_notebook_sha256=NOTEBOOK,bundle_sha256=BUNDLE,protocol_sha256=package['protocol_sha256'],
      source_independent_decoder_sha256=q.digest(q.old.INDEPENDENT),verifier_sha256=q.digest(__file__))
    target.write_text(json.dumps(q.safe(report),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report,target

def source_check():
    package,protocol,seeds,cap,files=package_check()
    # Pure predicate fixtures: no fresh native data are opened.
    trace='File "locked_r10_runner.py", line1, in main\n    write_json(root/\'result.json\', ...)\nFile "native_session.py", line2, in write_json\n    json.dump(value, stream)'
    failure=dict(status='failed',error_type='TypeError',error='Object of type bool is not JSON serializable',traceback=trace)
    assert known_metadata_failure(failure)
    assert not known_metadata_failure(dict(failure,error_type='RuntimeError'))
    assert not known_metadata_failure(dict(failure,traceback=trace+'\nin _launch'))
    assert not known_metadata_failure(dict(failure,error='Some other TypeError'))
    try:download_gate(HERE/'qa/nonexistent_no_download_fixture',False)
    except RuntimeError:pass
    else:raise AssertionError('Missing-download gate was bypassed')
    result=dict(status='prepared_source_check_passed',actual_fresh_data_verification_executed=False,notebook_sha256=NOTEBOOK,bundle_sha256=BUNDLE,
      package_files_checked=len(package['files']),registered_seeds=50,one_reader=READER,
      known_final_JSON_error_predicate_fixtures_passed=True,no_download_gate_bypass=True,
      raw_identity_checked_against_original_worker_not_combined=True,remote_actions=0,new_neural_runs=0,new_fits=0,
      verifier_sha256=q.digest(__file__))
    path=HERE/'qa/fresh_R10_verifier_preparation.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');return result,path

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('--verify',action='store_true')
    parser.add_argument('--source-check',action='store_true');parser.add_argument('--packet-root',type=Path,default=OUTPUT)
    parser.add_argument('--evidence-root',type=Path);parser.add_argument('--out',type=Path)
    parser.add_argument('--allow-known-metadata-recovery',action='store_true')
    args=parser.parse_args()
    if args.verify:
        report,path=verify(args.packet_root,args.evidence_root,args.out,args.allow_known_metadata_recovery)
        print(json.dumps(dict(status=report['status'],report=str(path),cloud_recovery=report['cloud_metadata_failure_recovery_used'],native_trials=5400)))
    else:
        report,path=source_check();print(json.dumps(dict(status=report['status'],preparation_receipt=str(path),fresh_data_evaluated=False)))
