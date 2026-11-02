"""Prepare native-only calibration data from already verified full-Wang paths.

Only reference paths and the matching human-TRAIN head may enter a context.
No participant responses, new simulations or surrogate probability input.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import argparse,json,shutil,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule
from bridge.native_link_capsule import NativeLinkEvidenceCapsule
from bridge.input_compression_capsule import transform
from tools.extract_current_decision_features import physical_id,exposure
from tools.confidence_transfer_common import require
from tools.fit_human_bridge_native import binding
from tools.fit_pooled_observation import read_native
from tools.kaggle_parallel_vision import write_json


def prepare(registration,output):
    tick=time.monotonic();cpu=time.process_time();registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve native calibration preparations')
    reg=read(registration)
    for key in ('TRAIN_trigger','reference_bank'):require(reg[key])
    for n,h in reg['source_sha256'].items():
        if sha(ROOT/n)!=h:raise ValueError('Registered on-policy preparation source changed')
    if shutil.disk_usage(ROOT.anchor).free<reg['output_forecast_bytes']+reg['save_reserve_bytes']:raise OSError('Native calibration outputs plus reserve do not fit')
    output.mkdir();tasks={};reference=read(reg['reference_bank']['path'])
    if reference['status']!='verified':raise ValueError('Preserved verified reference R10 required')
    for task in ('3class','4class'):
        require(reg['origin_jobs'][task]);origin=read(reg['origin_jobs'][task]['path'])['jobs'][0]
        cap=(HumanBridgeEvidenceCapsule if task=='3class' else NativeLinkEvidenceCapsule)(Path(origin['evidence_origin_manifest']).parent,origin['evidence_origin_manifest_sha256'],task,origin['expected_checkpoint_sha256'][task]);k=int(task[0])
        ref=next(j for j in reference['jobs'] if j['task']==task);require(dict(path=ref['endpoint_path'],sha256=ref['endpoint_sha256']))
        groups=[('reference','reference',read_native(ref['endpoint_path']))]
        for spec in reg['human_banks'][task]:
            require(spec);bank=read(spec['path'])
            if bank['status']!='verified':raise ValueError('Only verified native human-head banks allowed')
            for candidate in bank['candidates']:
                require(dict(path=candidate['endpoint_path'],sha256=candidate['endpoint_sha256']))
                if not candidate['readout_eligible'] or candidate['native_repeats_per_image']!=1:raise ValueError('Native case scope changed')
                rows=read_native(candidate['endpoint_path']);setting=rows[0]['setting'];c=setting.get('input_compression',dict(gain_fraction=1.,contrast_fraction=1.))
                profile=candidate['context']+f"_g{c['gain_fraction']}_c{c['contrast_fraction']}"
                groups.append((candidate['context'],profile,rows))
        metadata=[];early=[];full=[];amplitude=[];choices=[];memo={};seen=set()
        for context,profile,rows in groups:
          print('NATIVE_LINK_PREP '+json.dumps(dict(task=task,profile=profile,completed_paths=len(metadata),total_expected=reg['expected_paths'][task])),flush=True)
          for r in rows:
            uid=physical_id(r)
            if uid in seen:raise ValueError('Duplicate native path, not another repetition')
            seen.add(uid);s=r['setting'];c=s.get('input_compression',dict(gain_fraction=1.,contrast_fraction=1.))
            if (r['split']!='test_noisy' or r['native_seed']!=2026110201 or r['threshold_hz']!=20. or r['readout_rule']!='gated_sustained_same_winner'
                    or r['readout_dwell_ms']!=50. or r['readout_margin_hz']!=0. or r['readout_gate_fraction']!=reg['gate_fraction'][task]
                    or s['gain']!={'3class':16.,'4class':8.}[task] or s['window_ms']!=1000. or s['contrast']!=1.):raise ValueError('One exact native physics/readout scope required')
            defaults=dict(w_plus=1.6,inhibition_scale=1.,tau_nmda_ms=100.,background_scale=1.,selective_recurrence_scale=1.,excitatory_tau_ms=20.)
            if any(s['circuit'].get(n,v)!=v for n,v in defaults.items()):raise ValueError('Old intrinsic/noise variants cannot contaminate this transfer table')
            if s['mapping_sha256']!=cap.cases[s['evidence_case']]['mapping_sha256']:raise ValueError('Frozen head identity changed')
            cache_key=(s['mapping_sha256'],s['evidence_case'],c['gain_fraction'],c['contrast_fraction'],r['index'])
            if cache_key not in memo:
                e=transform(cap.evidence(s['evidence_case'],r),c)*cap.gain_hz(s['evidence_case'],s['gain']);p,_=exposure(e)
                q=lambda v:(v+1e-9)/(v.sum()+k*1e-9)-1/k
                memo[cache_key]=(q(p[0]),q(p[-1]),float(np.log1p(p[-1].sum()/(40.*k))),p[-1])
            e,f,a,rates=memo[cache_key];np.testing.assert_allclose(rates,r['input_mean_hz'],rtol=0,atol=1e-8)
            early.append(e);full.append(f);amplitude.append(a);choices.append(r['choice'])
            metadata.append(dict(physical_id=uid,head_context=context,profile=profile,source_id=r['source_id'],noise_level=r['noise_level'],image_label=r['label'],image_index=r['index'],
                native_stream=f"{r['native_seed']}:{r['slot']}",repeat=r['repeat'],physical_native_path=r['physical_native_path'],
                choice_unique=r['choice']>=0,actual_recorded_choice=r['choice'],tie=r['tie'],timeout=r['timeout'],mapping_sha256=s['mapping_sha256']))
        if len(metadata)!=reg['expected_paths'][task]:raise ValueError('Registered native path coverage differs')
        folder=output/task;folder.mkdir();array=folder/'native_arrays.npz';np.savez_compressed(array,early=np.array(early),full=np.array(full),amplitude=np.array(amplitude),choice=np.array(choices,dtype=np.int16))
        metapath=folder/'native_paths.json';write_json(metapath,metadata)
        tasks[task]=dict(arrays=binding(array),metadata=binding(metapath),actual_native_paths=len(metadata),unique_observed_choices=int(sum(c>=0 for c in choices)),
            profiles=sorted({m['profile'] for m in metadata}),streams=sorted({m['native_stream'] for m in metadata}),
            human_head_contexts=sorted(cap.human_contexts),checkpoint_sha256=origin['expected_checkpoint_sha256'][task],
            raw_human_rows_or_targets_included=False,actual_native_repetitions_created=0)
    result=dict(schema='onpolicy_conditional_native_calibration_inputs_v1',status='prepared',registration=binding(registration),tasks=tasks,
        features=['centred_first5bin_fractions','centred_full30bin_fractions','log1p(total_mean_physicalHz/(40*K))'],
        future_program_features_are_surrogate_only_not_causal_readout=True,raw_human_uploaded=False,new_fits=0,new_native_paths=0,
        prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,goal_complete=False)
    write_json(output/'manifest.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=prepare(a.registration,a.output)
    print(json.dumps(dict(status=r['status'],paths={t:d['actual_native_paths'] for t,d in r['tasks'].items()})))
