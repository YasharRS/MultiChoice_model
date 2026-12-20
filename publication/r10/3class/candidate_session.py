from pathlib import Path
from hashlib import file_digest
import numpy as np
from full_native_session import FullNativeSession

def sha(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()

class CandidateSession(FullNativeSession):
    def install_input(self,entry,packet):
        """Retain compiled graph; pin an explicit candidate capsule and pools."""
        packet=Path(packet).resolve()
        paths=[]
        for key in ['capsule','pools']:
            p=(packet/entry[key]).resolve()
            if not p.is_relative_to(packet):raise ValueError('Candidate input escapes packet')
            if sha(p)!=entry[key+'_sha256']:raise RuntimeError('Candidate file hash mismatch')
            paths.append(p)
        cap_path,pools_path=paths
        with np.load(cap_path,allow_pickle=False)as z:cap={k:z[k]for k in z.files}
        with np.load(pools_path,allow_pickle=False)as z:
            if not bool(z['all_neuron_coefficients_one']) or not bool(z['bias_is_zero']):raise RuntimeError('Weighted/bias input supplied')
            if float(z['softmax_temperature'])!=1 or bool(z['fitted_continuous_coefficients']):raise RuntimeError('Non-unit Softmax input')
            classes=z['classes']
            if classes.tolist()!=['cow','dog','horse']:raise RuntimeError('Candidate class order differs')
            pool_sizes=[]
            for c in classes:
                ids=z[str(c)+'_neuron_ids_0'];pool_sizes.append(len(ids))
                if not np.issubdtype(ids.dtype,np.integer) or len(ids)!=len(np.unique(ids)) or np.any(ids<0) or np.any(ids>=90000):raise RuntimeError('Invalid physical neuron membership')
        if cap['selected_pools_sha256'].item()!=sha(pools_path):raise RuntimeError('Capsule membership pin differs')
        for key,value in [('all_neuron_coefficients_one',True),('bias_is_zero',True),('softmax_temperature',1.),('default_sigma_hz',0.),('native_total_neurons',3000),('native_pool_size',360)]:
            if cap[key].item()!=value:raise RuntimeError('Candidate invariant changed: '+key)
        if cap['rate_adapter'].item()!='causal_unit_neuron_psychometric_v1':raise RuntimeError('Different input adapter')
        if cap['classes'].tolist()!=['cow','dog','horse'] or len(cap['source_id'])!=540:raise RuntimeError('Not canonical full540 input')
        e=cap['unit_first_event_by_bin']
        if e.shape!=(540,30,3) or not np.issubdtype(e.dtype,np.integer) or np.any(e<0):raise RuntimeError('Non-unit event counts')
        for key in ['checkpoint_sha256','activation_sha256','source_activity_sha256']:
            if cap[key].item()!=self.original_cap[key].item():raise RuntimeError('Candidate changed source identity: '+key)
        np.testing.assert_array_equal(cap['source_id'],self.original_cap['source_id'])
        for key in ['observation_tick_edges','output_tick_edges']:
            np.testing.assert_array_equal(cap[key],self.original_cap[key])
        if float(cap['task_output_unit_gain'])!=float(self.original_cap['task_output_unit_gain']):
            raise RuntimeError('Frozen task-wide physical output-unit conversion changed')
        self.cap=cap
        self.engine_identity=dict(self.original_identity,input_capsule_sha256=sha(cap_path),selected_pools_sha256=sha(pools_path),
           candidate_input=dict(id=entry['id'],pool_sizes=pool_sizes,capsule_sha256=sha(cap_path),pools_sha256=sha(pools_path)),
           dynamic_input_schema='unit_membership_capsule_swap_v1',
           dynamic_worker_module_sha256=sha(__file__),
           full_engine_module_sha256=sha(Path(__file__).with_name('full_native_session.py')),
           actual_native_ticks=getattr(self,'runtime_ticks',None),
           prefix_contract='full_3s_required_no_prefix_stop_or_equivalence_runs_v1')
