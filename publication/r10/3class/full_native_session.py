"""Full3.0-second native Wang execution with audited runtime seeds.

No prefix stopping, no technical neural pre-runs: exactly the five full data
launches. The historical class name and raw receipt field names are retained
only for schema compatibility; no prefix equivalence is claimed.
"""
from pathlib import Path
from hashlib import sha256
import json,os,re,shutil,subprocess,time
import numpy as np
from native_session import NativeSession,identity_sha,wrap_runtime_seed,file_sha,write_json,now,batches_for
from rng_pairing_audit import build_launch_rng_record,write_launch_rng_record


def observed_monitor_full(counts,clock,expected_ticks):
    """Use actual recorded times to delimit CUDA's preallocated StateMonitor."""
    counts=np.asarray(counts);clock=np.asarray(clock)
    assert counts.ndim==3 and counts.shape[:2]==(128,3) and clock.ndim==1
    assert np.issubdtype(counts.dtype,np.integer)
    observed=len(clock);allocated=counts.shape[-1]
    assert observed==expected_ticks and 0<observed<=30000 and observed<=allocated<=30000
    measured=counts[:,:,:observed]
    assert measured.min()>=0 and measured.max()<=360
    np.testing.assert_allclose(clock,np.arange(observed)*.1,rtol=0,atol=1e-9)
    info=dict(preallocated_monitor_ticks=int(allocated),observed_clock_ticks=int(observed),
      unobserved_tail_discarded_ticks=int(allocated-observed),
      policy='First len(actual monitor.t) columns; remaining preallocated columns are not observed activity.')
    return measured,clock,info

def add_full_duration_audit_marker(source):
    invocation='network.run(3.0, NULL, 10.0);'
    if source.count(invocation)!=1:raise RuntimeError('Unexpected generated native main')
    # Logging only. No clock callback, early stop, RNG call or neural mutation.
    marker='std::cout << "NATIVE_STOP_AFTER_TICKS 0" << std::endl;\n        '
    return source.replace(invocation,marker+invocation,1)

class FullNativeSession(NativeSession):
    def run_dataset(self,*args,**kwargs):
        folder=super().run_dataset(*args,**kwargs)
        p=folder/'dataset_manifest.json';manifest=json.loads(p.read_text())
        manifest.update(compiled_network_horizon_ms=3000.,actual_native_ticks=self.runtime_ticks,
          actual_native_duration_ms=self.runtime_ticks*.1,reader_deadline_ms=566.7,
          prefix_optimization_enabled=False,
          observation_contract='Actual full3.0second trajectory; all30000native ticks measured; prefix optimization disabled.')
        write_json(p,manifest);return folder

    def prepare(self):
        if self.model is not None:return
        started=time.monotonic()
        import brian2 as br
        import brian2cuda
        from decision.synaptic_precision import build_synaptic_network
        if br.__version__!='2.10.1':raise RuntimeError('Expected pinned Brian2==2.10.1')
        br.prefs.devices.cuda_standalone.cuda_backend.gpu_id=0
        br.prefs.devices.cpp_standalone.extra_make_args_unix=['-j2']
        p,_=self.canonical_parameters(self.spec['candidates'][0]['parameters'])
        # Preserve original graph's safe initial values; actual candidate rates
        # are supplied through run_args, without temporary mu16 scaling.
        current_cap=self.cap;self.cap=self.original_cap
        initial=self._schedule(self.spec['batches'][0],float(self.spec['candidates'][0]['mu0']))
        self.cap=current_cap
        scratch=(Path('/kaggle/temp')/('unit_temporal_prefix_'+identity_sha(str(self.output))[:16])).resolve()
        scratch.mkdir(parents=True,exist_ok=True);build=scratch/('build_'+self.task)
        assert build.is_relative_to(scratch) and build!=scratch
        if build.exists():shutil.rmtree(build)
        build.mkdir();proofroot=self.output/'_compile_receipts';proofroot.mkdir(exist_ok=True)
        gen=0
        while (proofroot/('generation_'+str(gen).zfill(3))).exists():gen+=1
        proof=proofroot/('generation_'+str(gen).zfill(3));proof.mkdir()
        print('NATIVE_COMPILING '+json.dumps(dict(task=self.task,neurons=3000,batch_size=128,compiled_horizon_ms=3000.,prefix_optimization=False,actual_data_horizon_ms=3000.)),flush=True)
        model=build_synaptic_network(self.config,parameters=p,backend='cuda_standalone',stimulus_rates_hz=initial,
          build_directory=build,monitor_state=False,implementation='population_exact')
        model.run();br.device.build(directory=str(build),compile=False,run=False)
        main=build/'main.cu';original=main.read_text();seeded=wrap_runtime_seed(original,self.config.seed)
        patched=add_full_duration_audit_marker(seeded)
        (proof/'generated_main_original.cu').write_text(original)
        (proof/'generated_main_runtime_seed.cu').write_text(seeded)
        (proof/'generated_main_runtime_seed_full_duration.cu').write_text(patched);main.write_text(patched)
        codeobjects={str(p.relative_to(build)):file_sha(p) for p in (build/'code_objects').glob('*') if p.is_file()}
        write_json(proof/'generated_codeobject_hashes.json',codeobjects)
        for name in ['network.cu','network.h','rand.cu','rand.h','brianlib/clocks.h']:
            src=build/name
            if src.is_file():
                dst=proof/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        with (proof/'compile.log').open('w')as log:
            subprocess.run(['make','-j2'],cwd=build,stdout=log,stderr=subprocess.STDOUT,check=True)
        binary=build/'main';assert binary.is_file()
        receipt=dict(status='compiled_not_executed',created_at_utc=now(),config=self.config.to_dict(),
          elapsed_s=time.monotonic()-started,executable_sha256=file_sha(binary),
          original_main_sha256=file_sha(proof/'generated_main_original.cu'),
          runtime_seed_main_sha256=file_sha(proof/'generated_main_runtime_seed.cu'),
          runtime_seed_full_duration_main_sha256=file_sha(main),rng_seed_replacement_count=1,
          prefix_callback_count=0,prefix_optimization_enabled=False,extra_technical_neural_launches=0,network_run_duration_still_3000ms=True,neural_equations_templates_unchanged=True,
          generated_codeobjects_changed=False,source_manifest_sha256=file_sha(self.registration_path),
          cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),brian2_version=br.__version__,logical_gpu_id=0)
        write_json(proof/'compile_receipt.json',receipt)
        self.br=br;self.model=model;self.build=build;self.executable_sha256=file_sha(binary)
        self.compile_receipt=proof/'compile_receipt.json';self.compile_elapsed_s=receipt['elapsed_s']
        self.generated_codeobjects_sha256=identity_sha(codeobjects)
        self._declare_full_duration(proof)

    def _launch(self,schedule,parameters,seed,stop_ticks,label):
        assert stop_ticks==0,'This full-duration study forbids early stopping'
        name='results_'+identity_sha(dict(label=label,seed=seed,stop_ticks=stop_ticks))[:24]
        run_dir=(self.build/name).resolve();assert run_dir.is_relative_to(self.build) and run_dir!=self.build
        if run_dir.exists():shutil.rmtree(run_dir)
        os.environ['WANG_NATIVE_SEED']=str(seed);os.environ['WANG_NATIVE_STOP_AFTER_TICKS']=str(stop_ticks)
        started=time.monotonic()
        self.br.device.run(directory=str(self.build),results_directory=name,run_args=self.model.run_args(schedule,parameters),with_output=False)
        stdout=(run_dir/'stdout.txt').read_text()
        assert re.findall(r'NATIVE_RNG_SEED (\d+)',stdout)==[str(seed)]
        assert re.findall(r'NATIVE_STOP_AFTER_TICKS (\d+)',stdout)==[str(stop_ticks)]
        rng_record=build_launch_rng_record(stdout,seed=int(seed),stop_ticks=int(stop_ticks),
          executable_sha256=self.executable_sha256,schedule_sha256=schedule.sha256,
          parameters=parameters.to_dict(),geometry=self.config.to_dict(),
          worker_id=getattr(self,'worker_id',None),mu0=self.validation_fixed_mu0,
          input_capsule_sha256=self.engine_identity['input_capsule_sha256'],
          codeobjects_sha256=self.generated_codeobjects_sha256)
        self.last_rng=write_launch_rng_record(self.output/'_rng_launches'/name,rng_record,stdout)
        # Read current monitor values directly; do not cast the allocated tail
        # or collect unrelated rasters. The t vector defines observed columns.
        monitor=self.model.monitors['pool_counts']
        counts=np.asarray(monitor.count[:]).reshape(128,3,-1)
        clock=np.asarray(monitor.t[:]/self.br.ms)
        # Brian2CUDA1.0b1 allocates recorded buffers to clock.i_end (30000),
        # while t only appends observed ticks. Discard the unobserved tail.
        counts,clock,self.last_collection=observed_monitor_full(counts,clock,stop_ticks if stop_ticks else 30000)
        runtime=time.monotonic()-started;shutil.rmtree(run_dir)
        return counts.astype(np.uint16),clock,runtime

    def _declare_full_duration(self,proof):
        # Declare the full duration without any additional neural launch.
        self.runtime_ticks=30000
        contract=dict(status='full_duration_native_required_no_prefix_test',created_at_utc=now(),
          executable_sha256=self.executable_sha256,compiled_horizon_ms=3000.,
          unchanged_network_run_duration_ms=3000.,selected_runtime_ticks=30000,
          selected_runtime_duration_ms=3000.,prefix_optimization_enabled=False,
          prefix_callback_count=0,technical_neural_launches=0,data_launches_required=5,
          scope='Full3.0s on all540 data images once. No prefix test or neural activity before the five data batches.',
          collector_fix='Actual monitor.t must contain exactly30000ticks; preallocated buffer handling retained.',
          legacy_raw_field_note='Raw prefix_equivalence_receipt fields pin this full_duration_contract for schema compatibility; no equivalence claim.')
        self.prefix_receipt=proof/'full_duration_contract.json'
        write_json(self.prefix_receipt,contract)
        print('FULL_DURATION_CONTRACT '+json.dumps(contract),flush=True)

    def _check_raw(self,path,batch,seed,repeat,parameters,mu0,schedule,dataset_identity):
        with np.load(path,allow_pickle=False)as a:
            counts=a['pool_counts'];ticks=int(a['actual_native_ticks'])
            assert counts.dtype==np.uint16 and counts.shape==(128,3,ticks) and ticks==self.runtime_ticks
            assert counts.min()>=0 and counts.max()<=360
            np.testing.assert_allclose(a['time_ms'],np.arange(ticks)*.1,rtol=0,atol=1e-9)
            for key,val in [('image_indices_0',batch['image_indices']),('phase',batch['phase']),('input_rate_tick_edges',self.edges)]:np.testing.assert_array_equal(a[key],val)
            assert int(a['seed'])==seed and int(a['repeat'])==repeat and int(a['pool_size'])==360
            assert int(a['compiled_executable_reported_seed'])==seed and float(a['mu0'])==mu0
            assert json.loads(a['parameters_json'].item())==parameters and a['input_schedule_sha256'].item()==schedule.sha256
            assert a['dataset_identity_sha256'].item()==dataset_identity and a['causal_input_adapter'].item()=='causal_unit_neuron_psychometric_v1'
            bins=np.stack([schedule.rates_hz[t]for t in self.edges[:-1]],axis=1);np.testing.assert_array_equal(a['input_bin_rates_hz'],bins)
            receipt=(self.output/a['prefix_equivalence_receipt_relative'].item()).resolve()
            assert receipt.is_relative_to(self.output) and file_sha(receipt)==a['prefix_equivalence_sha256'].item()
            qa=json.loads(receipt.read_text());assert qa['selected_runtime_ticks']==ticks
            assert ticks==30000 and qa['status']=='full_duration_native_required_no_prefix_test'
            rng=(self.output/a['rng_receipt_relative'].item()).resolve()
            assert rng.is_relative_to(self.output) and file_sha(rng)==a['rng_receipt_sha256'].item()
            record=json.loads(rng.read_text())
            assert record['seed']==seed and record['schedule_sha256']==schedule.sha256 and record['parameters']==parameters
            assert record['executable_sha256']==a['executable_sha256'].item()
            stdout=(rng.parent/record['stdout_filename']).resolve()
            assert stdout.is_relative_to(self.output)and file_sha(stdout)==record['stdout_sha256']
            return dict(executable_sha256=a['executable_sha256'].item(),compile_receipt_sha256=a['compile_receipt_sha256'].item(),
              prefix_equivalence_sha256=a['prefix_equivalence_sha256'].item(),actual_native_ticks=ticks,runtime_s=float(a['runtime_s']),
              rng_receipt_relative=a['rng_receipt_relative'].item(),rng_receipt_sha256=a['rng_receipt_sha256'].item())

    def _run_native_batch(self,path,batch,seed,repeat,parameters_object,parameters,mu0,schedule,dataset_identity):
        assert self.model is not None and self.runtime_ticks==30000
        stop_ticks=0
        counts,clock,runtime=self._launch(schedule,parameters_object,seed,stop_ticks,dataset_identity+'_'+path.name)
        assert counts.shape==(128,3,self.runtime_ticks)
        bins=np.stack([schedule.rates_hz[t]for t in self.edges[:-1]],axis=1)
        temp=path.with_name(path.name+'.part')
        with temp.open('wb')as stream:
            np.savez_compressed(stream,pool_counts=counts,time_ms=clock,image_indices_0=np.asarray(batch['image_indices'],np.int64),phase=np.asarray(batch['phase']),
              seed=np.array(seed,np.int64),repeat=np.array(repeat,np.int64),pool_size=np.array(360),parameters_json=np.array(json.dumps(parameters,sort_keys=True)),mu0=np.array(mu0),
              input_bin_rates_hz=bins,input_schedule_sha256=np.array(schedule.sha256),input_rate_tick_edges=self.edges,
              causal_input_adapter=np.array('causal_unit_neuron_psychometric_v1'),executable_sha256=np.array(self.executable_sha256),compiled_executable_reported_seed=np.array(seed),
              dataset_identity_sha256=np.array(dataset_identity),compile_receipt_sha256=np.array(file_sha(self.compile_receipt)),runtime_s=np.array(runtime),
              source_commit=np.array('2e50fdf21b609fc3668b2eb6e2a3c6c4a34c5171'),all_neuron_coefficients_one=np.array(True),Gaussian_sigma_hz=np.array(0.),
              actual_native_ticks=np.array(self.runtime_ticks),actual_native_duration_ms=np.array(self.runtime_ticks*.1),compiled_horizon_ms=np.array(3000.),
              collector_preallocated_ticks=np.array(self.last_collection['preallocated_monitor_ticks']),
              collector_observed_ticks=np.array(self.last_collection['observed_clock_ticks']),
              collector_discarded_unobserved_ticks=np.array(self.last_collection['unobserved_tail_discarded_ticks']),
              rng_receipt_relative=np.array(str(Path(self.last_rng['receipt_path']).relative_to(self.output))),
              rng_receipt_sha256=np.array(self.last_rng['receipt_sha256']),
              prefix_equivalence_sha256=np.array(file_sha(self.prefix_receipt)),prefix_equivalence_receipt_relative=np.array(str(self.prefix_receipt.relative_to(self.output))))
            stream.flush();os.fsync(stream.fileno())
        temp.replace(path)
        return dict(executable_sha256=self.executable_sha256,compile_receipt_sha256=file_sha(self.compile_receipt),
          prefix_equivalence_sha256=file_sha(self.prefix_receipt),actual_native_ticks=self.runtime_ticks,runtime_s=runtime,
          rng_receipt_relative=str(Path(self.last_rng['receipt_path']).relative_to(self.output)),rng_receipt_sha256=self.last_rng['receipt_sha256'])
