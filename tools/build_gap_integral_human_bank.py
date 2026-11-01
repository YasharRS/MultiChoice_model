"""Extend a numerically replayed matched bank with causal gap-area readouts.

All old496 views and physical data remain byte/value unchanged. Twenty-four
prespecified gap-integral policies are derived from the actual native spikes of
all16 physical candidates, including the historical reference. No human trial
rows, optimizer, neuronal simulation or SNN training is used here.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.research.gap_integral_readout import configurations,evaluate_integral
from behavioral.research.dominance_readout import population_order
from decision.readout import causal_rates
from tools.build_frozen_case_human_bank import checked_source,FIELDS


def added_specs(base):
    configs=configurations()
    if len(configs)!=24 or len(base['models'])!=16:raise ValueError('Registered24policies and16physical models required')
    result=[]
    for component in base['models']:
        old=next(v for v in base['views'] if v['physical_candidate']==component)
        result.extend(dict(c,id=component+'__'+c['id'],readout_id=c['id'],physical_candidate=component,
            snn_case=old['snn_case'],setting=base['components'][component]['setting']) for c in configs)
    return result


def check_hypothesis(path):
    value=read(path)
    if (value.get('schema')!='registered_gap_integral_readout_hypothesis_v1'
            or value.get('status')!='registered_no_new_human_fit_started'
            or value.get('configs')!=configurations()
            or value.get('code_sha256')!=sha(ROOT/'behavioral/research/gap_integral_readout.py')
            or value.get('human_outcomes_used_for_config_values') is not False
            or value.get('independent_final_test') is not False):
        raise ValueError('Unchanged, previously registered causal gap-integral hypothesis required')
    return value


def compare_arrays(left_path,right_path):
    errors={}
    with np.load(left_path,allow_pickle=False) as left,np.load(right_path,allow_pickle=False) as right:
        if set(left.files)!=set(right.files):raise ValueError('Readout replay fields changed')
        for field in left.files:
            a,b=left[field],right[field]
            if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('Readout replay shape/dtype changed')
            if a.dtype.kind in 'biu':
                if not np.array_equal(a,b):raise ValueError('Discrete readout replay changed: '+field)
                errors[field]=0.
            else:
                if not np.allclose(a,b,rtol=1e-10,atol=1e-10,equal_nan=True):raise ValueError('Numerical readout replay changed: '+field)
                finite=np.isfinite(a)&np.isfinite(b)
                errors[field]=float(np.max(np.abs(a[finite]-b[finite]))) if np.any(finite) else 0.
    return errors


def lossless_cast(field,values,dtype):
    """Align optional backend integer widths without changing any outcomes."""
    values=np.asarray(values);dtype=np.dtype(dtype)
    if values.dtype.kind not in 'biuf' or dtype.kind not in 'biuf':raise ValueError('Non-numeric readout output type')
    if field=='choice' and (values.dtype.kind not in 'iu' or dtype.kind not in 'iu'):
        raise ValueError('Choices require integer arrays')
    if field in ('tie','timeout') and (values.dtype.kind!='b' or dtype.kind!='b'):
        raise ValueError('Tie/timeout outcomes require boolean arrays')
    if values.dtype.kind=='f' and np.isinf(values).any():raise ValueError('Infinite readout outcome')
    if dtype.kind in 'iu':
        bounds=np.iinfo(dtype)
        if np.any(values<bounds.min) or np.any(values>bounds.max):raise ValueError('Readout values exceed archived dtype range')
    converted=values.astype(dtype,copy=False)
    if not np.array_equal(values,converted.astype(values.dtype),equal_nan=True):
        raise ValueError('Readout dtype conversion would alter numerical outcomes')
    return converted


def replay_base(base,output,seconds):
    from tools.build_frozen_case_human_bank import derive
    if (base.get('schema')!='matched_frozen_SNN_Wang_human_bank_v1' or base.get('status')!='derived'
            or len(base['views'])!=496 or len(base['models'])!=16
            or base['code_sha256']!=sha(ROOT/'tools/build_frozen_case_human_bank.py')
            or base['physical_rows_sha256']!=sha(base['physical_rows']) or base['outcomes_sha256']!=sha(base['outcomes'])):
        raise ValueError('Complete, unchanged original496-view matched bank required')
    proofs={}
    for component in base['components'].values():
        case=component['snn_case']
        if case in ('original','physical_initial','trained'):
            value=(component['proof'],component['proof_sha256'])
            if case in proofs and proofs[case]!=value:raise ValueError('One SNN case has inconsistent native source proofs')
            proofs[case]=value
    if set(proofs)!={'original','physical_initial','trained'}:raise ValueError('All three original SNN cases required')
    replay=Path(output).with_name(Path(output).name+'_base_replay')
    if replay.exists():raise FileExistsError('Inspect existing immutable base replay')
    rebuilt=derive(base['components']['reference']['proof'],[proofs[c][0] for c in ('original','physical_initial','trained')],
        base['task'],base['protocol'],replay,seconds=seconds)
    fields=('schema','status','task','models','views','components','rows_per_model','cohort_sha256',
        'protocol_sha256','gated_hypothesis_sha256','gated_algorithm_sha256','legacy_readout_sha256','native_readout_sha256',
        'neural_repeats_per_image','new_neural_trials','human_outcomes_used')
    if any(base[key]!=rebuilt[key] for key in fields):raise ValueError('Original native model/settings/view metadata did not replay')
    if read(base['physical_rows'])!=read(rebuilt['physical_rows']):raise ValueError('Original physical rows did not replay')
    errors=compare_arrays(base['outcomes'],rebuilt['outcomes'])
    return dict(manifest=str((replay/'manifest.json').resolve()),manifest_sha256=sha(replay/'manifest.json'),
        original_models_replayed=16,original_policy_views_replayed=496,physical_rows_exact=True,
        max_absolute_errors=errors,new_neural_trials=0,new_optimized_calibrations=0)


def derive(base_bank,hypothesis,output,seconds=900):
    base_bank,hypothesis,output=(Path(p).resolve() for p in (base_bank,hypothesis,output))
    if output.exists():raise FileExistsError('Keep every gap-area extension immutable')
    if not 0<seconds<=900:raise ValueError('At most900seconds per readout derivation')
    check_hypothesis(hypothesis);base=read(base_bank);started=time.monotonic()
    proof=replay_base(base,output,seconds)
    output.mkdir(parents=True);task=base['task'];k=int(task[0]);configs=configurations();source_cache={};derived={}
    canonical=read(base['physical_rows']);added=added_specs(base)
    for number,component in enumerate(base['models']):
        entry=base['components'][component];path=entry['proof']
        if path not in source_cache:source_cache[path]=checked_source(path,task)
        job,_,inv,binding=source_cache[path]
        if any(entry.get(key)!=value for key,value in binding.items()):raise ValueError('Actual native source binding changed')
        rows=canonical[component];expected={(r['batch'],r['slot']) for r in rows};found={}
        batches=[b for b in job['native_plan']['batches'] if b['setting']==entry['setting']]
        if not batches:raise ValueError('Actual source circuit/input schedule missing')
        for batch in batches:
            if time.monotonic()-started>=seconds:raise TimeoutError('Gap-integral derivation budget; existing files preserved')
            prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";metadata=inv.json(prefix+'batch.json')
            if any(metadata[key]!=batch[key] for key in ('index','items','setting','phase')):raise ValueError('Actual batch plan changed')
            with np.load(inv.bound(prefix+'activity.npz',metadata['artifacts']['activity.npz']),allow_pickle=False) as a:
                counts=a['pool_counts'];clock=a['time_ms'];rates=causal_rates(counts)
            if (counts.shape!=(20,k,30000) or counts.dtype.kind not in 'iu' or np.any(counts>240)
                    or not np.allclose(clock,np.arange(30000)*.1,rtol=0,atol=1e-8)):
                raise ValueError('Actual native counts/clock changed')
            values=evaluate_integral(population_order(rates),clock,configs,stimulus_on_ms=50.)
            if not set(FIELDS)<=set(values) or any(values[field].shape!=(24,20) for field in FIELDS):
                raise ValueError('Registered gap-integral output dimensions changed')
            for slot,item in enumerate(batch['items']):
                if item is None:continue
                key=batch['index'],slot
                if key not in expected or key in found:raise ValueError('Native path duplicated or padding counted as data')
                row=next(r for r in rows if (r['batch'],r['slot'])==key)
                if any(row.get(field)!=value for field,value in item.items()):raise ValueError('Image/control/noise/native-slot alignment changed')
                found[key]={field:values[field][:,slot].copy() for field in FIELDS}
        if set(found)!=expected:raise ValueError('Native gap-integral path coverage incomplete')
        derived[component]={field:np.stack([found[r['batch'],r['slot']][field] for r in rows],axis=1) for field in FIELDS}
        progress=dict(status='running',task=task,phase='derive_gap_integral_views',physical_candidate=component,
            models_done=number+1,models_total=16,new_neural_trials=0,remaining_seconds=max(0,seconds-(time.monotonic()-started)))
        write(output/'progress.json',progress);print('GAP_INTEGRAL_VIEWS '+json.dumps(progress),flush=True)
    arrays=output/'views.npz'
    with np.load(base['outcomes'],allow_pickle=False) as original:
        if set(original.files)!=set(FIELDS):raise ValueError('Base output fields changed')
        combined={field:np.concatenate([original[field],*[lossless_cast(field,derived[c][field],original[field].dtype)
            for c in base['models']]],axis=0) for field in FIELDS}
        if any(a.shape!=(880,base['rows_per_model']) for a in combined.values()):raise ValueError('Extended880-view shape changed')
        if any(combined[field].dtype!=original[field].dtype or not np.array_equal(combined[field][:496],original[field],equal_nan=True) for field in FIELDS):
            raise ValueError('An original496 policy array changed')
    np.savez_compressed(arrays,**combined)
    manifest=dict(schema='gap_integral_extended_human_bank_v1',status='derived',task=task,
        base_bank=str(base_bank),base_bank_sha256=sha(base_bank),base_view_count=496,added_view_count=384,added_views_per_model=24,
        base_replay=proof,models=base['models'],components=base['components'],views=base['views']+added,
        component_metadata_scope='Unchanged base native/source metadata; views counts there refer to original496 only',
        rows_per_model=base['rows_per_model'],physical_rows=base['physical_rows'],physical_rows_sha256=base['physical_rows_sha256'],
        outcomes=str(arrays),outcomes_sha256=sha(arrays),cohort_sha256=base['cohort_sha256'],
        code_sha256=sha(__file__),readout_code_sha256=sha(ROOT/'behavioral/research/gap_integral_readout.py'),
        hypothesis=str(hypothesis),hypothesis_sha256=sha(hypothesis),
        native_readout_sha256=sha(ROOT/'decision/readout.py'),base_loader_sha256=sha(ROOT/'tools/frozen_case_human_bank_data.py'),
        new_neural_trials=0,neural_repeats_per_image=1,views_are_not_neural_repetitions=True,
        human_outcomes_used=False,human_fit_accepted=False,goal_complete=False,wall_seconds=time.monotonic()-started)
    write(output/'manifest.json',manifest);write(output/'progress.json',dict(status='derived',task=task,phase='gap_integral_extension_complete'))
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-bank',type=Path,required=True)
    parser.add_argument('--hypothesis','--protocol',dest='hypothesis',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--seconds',type=float,default=900)
    args=parser.parse_args();value=derive(args.base_bank,args.hypothesis,args.output,args.seconds)
    print(json.dumps(dict(task=value['task'],views=len(value['views']),new_neural_trials=0)))
