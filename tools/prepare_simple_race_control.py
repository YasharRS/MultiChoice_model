"""Prospective same-input simpler temporal control; no behavioral fit/upload."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
import scipy
from scipy.stats import qmc
from behavioral.pilot.common import read,sha
from behavioral.research.bernoulli_race import RaceSetting,stream_template,simulate,bin_edges
from tools.fit_wang_bo_observers import checked_inputs
from tools.kaggle_parallel_vision import write_json

REG=ROOT/'research/SIMPLE_TEMPORAL_RACE_CONTROL_20261103_v29.json'
def bind(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def bound(b):
    if bind(b['path'])!=b:raise ValueError('Registered immutable input changed')
    return read(b['path'])

def register():
    if REG.exists():raise FileExistsError('Preserve prospective temporal-control design')
    goal=ROOT/'research/HUMAN_FIT_GOAL_20261103_v29.json'
    result=dict(schema='prospective_simpler_temporal_Bernoulli_race_v29',registered_at=datetime.now(timezone.utc).isoformat(),
        goal=bind(goal),added_value_design=bind(ROOT/'research/WANG_ADDED_VALUE_DESIGN_20261103_v29.json'),
        observation_registration=bind(ROOT/'research/WANG_BO_OBSERVER_SCORE_20261103_v29.json'),
        source_sha256={n:sha(ROOT/n) for n in ('tools/prepare_simple_race_control.py','behavioral/research/bernoulli_race.py')},
        mechanism='K independent positive Bernoulli sensory counters; first common integer bound wins; explicit same-tick ties and no-hit timeouts. No leak/inhibition/recurrent state/background/forced answer.',
        exact_vs_approximate='Geometric skips exactly simulate independent Bernoulli trials within each constant-rate bin on0.1msgrid. This is a custom simpler control, not full/reduced Wang or an exact LBA/LCA replication.',
        input='Same frozen visual-only raw class evidence, static cleanvisualTRAINq95,30orderedbins and50–1050ms envelope. r=40*g*(c*e+(1-c)*mean(e))/q95 Hz; p=r*.0001; error if p>1, no clipping/image normalization.',
        parameter_order=['log2_gain_multiplier','contrast','log2_integer_count_bound'],bounds=[[-2.,1.],[1/16,1.],[0.,7.]],
        initial_unit_points=qmc.Sobol(3,scramble=True,seed=0).random_base2(3).tolist(),count_bound_rounding='floor(2**log2bound+.5), integer1..128',
        initial_points=8,initial_points_use_no_human_outcomes=True,
        fairness='Same initial8point count plus next ownTRAIN adaptive comparison opportunity as Wang; original folds/masks/margins, same matched7parameter empirical reporting and no held selection. Report3counterparameters versus4Wang parameters and actual tuning cost; initial-control data alone are not a tuned comparison.',
        observer='Use the unchanged parametric primary and histogram secondary observer; theta geometry/limits and3TRAINconfidence starts identical. No confidence means may hide failed choices.',
        confidence='Chosen-minus-largest-other50mscounter event rate in Hz, rectified at0 to retain the original positive-gap observer; raw signed margin saved. Counter confidence is not biological neuron firing or calibrated human confidence.',
        clock='Edges round(linspace(500,10500,31)) ticks; event at bin_start+geometric_wait-1. Unresolved counters at3s remain missing, not guessed.',
        sampling='Same preselected12sources/class/all5noises and3reference repeat/slot assignments. CPU PCG64streams are paired across simpler-model candidates/images, not claimed bit-identical to CUDA input noise.',
        stream_seed=2026110307,stream_generator='numpy.PCG64 SeedSequence([seed,K]); saved full uniform template hash is authoritative',
        versions={'numpy':np.__version__,'scipy':scipy.__version__},
        qualification='Exact p0/p1/tie/unit tests, binomial moment law, future-bin/replica/permutation isolation, bound-prefix invariance and strict Poisson/Bernoulli domain. Different counter bound is not subjected to a Wang-specific firing-rate control threshold.',
        target_scope='Model-discrimination control for independent accumulators versus recurrence; predictive comparison does not by itself isolate a specific Wang connection. Separate true recurrence ablation is still required for a necessity claim.',
        primary_sources=[dict(title='Testing Multi-Alternative Decision Models with Non-Stationary Evidence',url='https://pmc.ncbi.nlm.nih.gov/articles/PMC3093747/',doi='10.3389/fnins.2011.00063',relation='Primary empirical comparison of race/diffusion/LCA with changing multi-alternative evidence; their Gaussian process differs from this explicit Bernoulli control.'),
            dict(title='The simplest complete model of choice response time: linear ballistic accumulation',url='https://pubmed.ncbi.nlm.nih.gov/18243170/',doi='10.1016/j.cogpsych.2007.12.002',relation='Independent-accumulator comparator motivation; no claim of implementing LBA.')],
        raw_human_uploaded=False,new_SNN_or_connector_training=False,full_native_Wang=False,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,result);return result

def prepare(output):
    output=Path(output).resolve();reg=read(REG);tick,cpu=time.monotonic(),time.process_time()
    if output.exists():raise FileExistsError('Never replace raw comparator banks')
    for n,d in reg['source_sha256'].items():
        if sha(ROOT/n)!=d:raise ValueError('Registered comparator source changed')
    obs=bound(reg['observation_registration']);goal=bound(reg['goal']);output.mkdir(parents=True);tasks=[]
    for task,spec in goal['tasks'].items():
        _,ids,samples,arms=checked_inputs(obs,task);n=len(ids);k=int(task[0]);folder=output/task;folder.mkdir()
        from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule
        cap=FrozenCaseEvidenceCapsule(Path(spec['capsule_manifest']['path']).parent,spec['capsule_manifest']['sha256'],task,spec['identity']['checkpoint_sha256'])
        e=cap.arrays['causal-kernel']['test_noisy'][ids];q95=spec['visual_connector']['positive_scale95'];gain0=spec['reference_candidate']['gain']
        slots=np.full((n,3),-1,np.int32);at={i:j for j,i in enumerate(ids)}
        for row in arms['reference']['rows']:slots[at[row['index']],row['repeat']]=row['physical_native_path']['slot']
        if np.any(slots<0) or any(len(set(s))!=3 for s in slots):raise ValueError('Three distinct matched physical slot assignments required')
        template=stream_template(k,seed=reg['stream_seed']);path=folder/'stream_template.npy';np.save(path,template,allow_pickle=False)
        meta=dict(task=task,status='generating_no_human_fit',classes=cap.classes,checkpoint_sha256=spec['identity']['checkpoint_sha256'],mapping_sha256=spec['visual_connector']['mapping_sha256'],
            capsule=spec['capsule_manifest'],positive_scale95=q95,image_indices=ids,samples=[samples[i] for i in ids],stream_template=bind(path),slots=slots.tolist(),bin_edges_ticks=bin_edges().tolist(),candidates=[],full_native_Wang=False)
        for number,unit in enumerate(reg['initial_unit_points']):
            limits=np.asarray(reg['bounds']);values=limits[:,0]+np.array(unit)*np.diff(limits,axis=1).ravel()
            setting=RaceSetting(float(gain0*2**values[0]),float(values[1]),int(np.floor(2**values[2]+.5)));name=f'race-init-{number:02d}';start=time.process_time()
            item=dict(id=name,unit_point=unit,setting=dict(gain=setting.gain,contrast=setting.contrast,bound=setting.bound),status='started')
            try:
                result=simulate(e,slots,q95,setting,template);path=folder/(name+'.jsonl')
                with path.open('x',encoding='utf-8') as f:
                    for j,i in enumerate(ids):
                        for repeat in (0,1,2):
                            sample=samples[i];r=dict(index=i,source_id=sample['source_id'],label=sample['label'],noise_level=sample['noise_level'],repeat=repeat,slot=int(slots[j,repeat]),
                                choice=int(result['choice'][j,repeat]),tie=bool(result['tie'][j,repeat]),timeout=bool(result['timeout'][j,repeat]),
                                model='independent_Bernoulli_race_control',full_native_Wang=False,candidate=name,setting=item['setting'],CPU_stream_template_sha256=meta['stream_template']['sha256'])
                            for field in ('L_s','gap_hz','signed_gap_hz'):r[field]=float(result[field][j,repeat]) if np.isfinite(result[field][j,repeat]) else None
                            r['causal_counter_rates_hz']=result['causal_counter_rates_hz'][j,repeat].tolist() if r['choice']>=0 else None
                            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
                item.update(status='generated_requires_independent_check',endpoint=bind(path),actual_counter_paths=3*n)
            except ValueError as exc:item.update(status='invalid_model_domain_preserved',error=str(exc),endpoint=None,actual_counter_paths=0)
            item['actual_process_seconds']=time.process_time()-start;meta['candidates'].append(item);write_json(folder/'manifest.json',meta)
            print(json.dumps(dict(task=task,candidate=name,status=item['status'])),flush=True)
        meta['status']='raw_counter_bank_requires_independent_verification';write_json(folder/'manifest.json',meta);tasks.append(bind(folder/'manifest.json'))
    result=dict(schema='raw_simpler_temporal_counter_bank_v29',status='raw_counter_bank_requires_independent_verification',registration=bind(REG),tasks=tasks,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,prior_local_ledger=bind(ROOT.parent/'work/pooled_human_fit_20261103_v29/Wang_BO_CPU_costs_through_reference_01.json'),
        human_outcomes_parsed_or_used=False,raw_human_file_hashed_for_protocol_integrity=True,held_outcomes_used=False,new_Wang_paths=0,new_human_fits=0,remote_submissions=0,human_fit_accepted=False,goal_complete=False)
    write_json(output/'manifest.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args();r=register() if a.register else prepare(a.output);print(json.dumps(dict(status=r.get('status'),schema=r['schema'])))
