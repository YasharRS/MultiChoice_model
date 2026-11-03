"""Describe verified native control failure without fitting human outcomes.

Reuse exact cached reference streams for timeout diagnostics. E/I raster rates
are one explicitly identified equal-input circuit, not population estimates.
No valid accuracy, DT, RT or confidence is assigned to ineligible candidates.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from tools.vision_artifacts import _io_path,sha256_file


def read(path):return json.loads(_io_path(Path(path)).read_text(encoding='utf-8'))
def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha256_file(path))
def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Registered diagnostic input changed')
    return read(spec['path'])


def run(registration,output):
    cpu,tick=time.process_time(),time.monotonic()
    reg=read(registration);review=bound(reg['native_review']);jobs=bound(reg['jobs']);reference=bound(reg['reference_bank'])
    for n,d in reg['source_sha256'].items():
        if sha256_file(ROOT/n)!=d:raise ValueError('Registered diagnostic source changed')
    if (review['status']!='scientific_controls_ineligible_preserved'
            or not review['actual_CUDA_CPU_anchor_concurrency_verified']
            or len(review['entries'])!=2 or any(x['status']!='verified' for x in review['entries'])
            or reference['status']!='verified'):
        raise ValueError('Independent complete native proofs and unchanged negative controls required')
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Retain each diagnostic execution')
    output.mkdir();controls=[];timeouts=[];pair_counts={};sensory={};background={}
    for task in ('3class','4class'):
        k=int(task[0]);job=next(j for j in jobs['jobs'] if j['tasks']==[task])
        entry=next(e for e in review['entries'] if e['task']==task)
        if sha256_file(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Verified native rows changed')
        rows=[json.loads(line) for line in _io_path(Path(entry['endpoint_path'])).read_text().splitlines()]
        images=[x for x in rows if x['phase']=='background_variance_paired_R3_images']
        keys={(x['index'],x['repeat']) for x in images};old={}
        for record in reference['jobs']:
            if record['task']!=task:continue
            if sha256_file(record['endpoint_path'])!=record['endpoint_sha256']:raise ValueError('Cached reference changed')
            for line in _io_path(Path(record['endpoint_path'])).read_text().splitlines():
                x=json.loads(line);key=x['index'],x['repeat']
                if x.get('split')=='test_noisy' and key in keys:
                    if key in old:raise ValueError('Duplicate reference path')
                    old[key]=x
        if set(old)!=keys:raise ValueError('Exact reference R3 support missing')
        for x in images:
            a=old[x['index'],x['repeat']]
            if any(x[n]!=a[n] for n in ('index','repeat','slot','native_seed','source_id','label','noise_level')):
                raise ValueError('Canary/reference physical streams or stimuli differ')
        pair_counts[task]=len(keys)
        inv=bound(reg['inventories'][task]);files={x['name']:x for x in inv['files']}
        def artifact(name):
            x=files[name];p=_io_path(Path(x['local_path']))
            if sha256_file(p)!=x['sha256'] or p.stat().st_size!=x['downloaded_bytes']:
                raise ValueError('Preserved native control bytes changed')
            return p
        report=read(artifact('human_outputs/report.json'));cfg=report['config']
        on,off=cfg['stim_on_ms'],cfg['stim_off_ms'];duration=(off-on)/1000
        for arm,eta in (('bgvar-reference',1.),('bgvar-1p5',1.5),('bgvar-2',2.)):
            batch=next(b for b in job['native_plan']['batches'] if b['phase']=='rotating_control' and b['setting']['id']==arm)
            if batch['items'][0]['control']!='equal':raise ValueError('Example raster is not equal-input control')
            prefix=f'human_outputs/batches/batch_{batch["index"]:04d}/'
            with np.load(artifact(prefix+'activity.npz'),allow_pickle=False) as z:
                if set(np.unique(z['raster_trial_ids']))!={0} or set(np.unique(z['raster_i_trial_ids']))!={0}:
                    raise ValueError('Explicit circuit-zero full E/I raster required')
                signal=z['input_evidence'].copy();gain=z['gain_hz'].copy()
                if task not in sensory:sensory[task]=(signal,gain)
                if not np.array_equal(signal,sensory[task][0]) or not np.array_equal(gain,sensory[task][1]):
                    raise ValueError('Control sensory schedule changed across eta')
                e=float(np.count_nonzero((z['raster_times_ms']>=on)&(z['raster_times_ms']<off)))/(cfg['n_e']*duration)
                i=float(np.count_nonzero((z['raster_i_times_ms']>=on)&(z['raster_i_times_ms']<off)))/(cfg['n_i']*duration)
            with np.load(artifact(prefix+'background_arguments.npz'),allow_pickle=False) as a:
                means={label:(a[label+'_hz']*a[label+'_jump']).copy() for label in ('background_e','background_i')}
            if task not in background:background[task]=means
            error=max(float(np.max(abs(means[n]-background[task][n]))) for n in means)
            for n in means:np.testing.assert_allclose(means[n],background[task][n],rtol=2e-15,atol=0)
            preferred=entry['preferred_controls'][arm]['20.0']
            controls.append(dict(task=task,eta=eta,example_slot=0,stimulus_start_ms=on,stimulus_end_ms=off,
                example_E_Hz=e,example_I_Hz=i,expected_background_mean_max_abs_change=error,
                nominal_control_trials=preferred['n'],unique_decision_fraction=preferred['unique_fraction'],
                control_eligible=preferred['eligible'],raster_example_is_not_population_estimate=True))
            subset=list(old.values()) if eta==1. else [x for x in images if x['candidate']==arm]
            for noise in sorted({x['noise_level'] for x in subset}):
                group=[x for x in subset if x['noise_level']==noise]
                timeouts.append(dict(task=task,eta=eta,noise=noise,n=len(group),
                    timeouts=sum(x['timeout'] for x in group),ties=sum(x['tie'] for x in group),
                    timeout_fraction=float(np.mean([x['timeout'] for x in group])),
                    scope='Raw model-only paired canary R3 diagnostic; no human outcomes/valid accuracy'))
    for name,data in (('control_rates.csv',controls),('image_timeouts.csv',timeouts)):
        with (output/name).open('x',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13.2,7.4),sharex='col',sharey='col')
    colors={1.:'#333333',1.5:'#e07a24',2.:'#b32945'}
    for row,task in enumerate(('3class','4class')):
        c=[x for x in controls if x['task']==task];etas=[x['eta'] for x in c]
        axes[row,0].plot(etas,[x['example_E_Hz'] for x in c],'o-',label='Excitatory')
        axes[row,0].plot(etas,[x['example_I_Hz'] for x in c],'s-',label='Inhibitory')
        axes[row,0].set_ylabel(task[0]+' choices\nMean spikes / neuron / s')
        axes[row,0].set_title('Equal-input example: circuit 0')
        axes[row,1].bar(etas,[100*x['unique_decision_fraction'] for x in c],width=.25,color=[colors[x] for x in etas])
        axes[row,1].set_title('Preferred-input control: unique decisions')
        axes[row,1].set_ylabel('Percent of control trials');axes[row,1].set_ylim(0,100)
        for x in c:axes[row,1].text(x['eta'],max(3,100*x['unique_decision_fraction']-7),f"n={x['nominal_control_trials']}",ha='center',fontsize=8)
        for eta in etas:
            group=[x for x in timeouts if x['task']==task and x['eta']==eta]
            axes[row,2].plot([x['noise'] for x in group],[100*x['timeout_fraction'] for x in group],
                            'o-',color=colors[eta],label=f'eta={eta:g}')
        axes[row,2].set_title('Paired image subset: no decision');axes[row,2].set_ylabel('Percent of native paths');axes[row,2].set_ylim(0,100)
        for ax in axes[row]:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    for ax in axes[:,0]:ax.set_ylim(0,max(x['example_I_Hz'] for x in controls)*1.18)
    axes[0,0].legend(fontsize=8);axes[0,2].legend(fontsize=8)
    axes[1,0].set_xlabel('Background jump multiplier eta');axes[1,1].set_xlabel('Background jump multiplier eta');axes[1,2].set_xlabel('Image-noise level')
    fig.suptitle('Native background-variance control: responsiveness and missing decisions',fontsize=13)
    fig.text(.5,.015,'Frozen vision and connector; full 2000-neuron circuits. Canary subset, R3. Sensory schedules and expected background means match.\nE/I panel is one equal-input example; no human-fit accuracy, DT, RT or confidence is inferred.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.95));fig.savefig(output/'control_diagnosis.png',dpi=160);fig.savefig(output/'control_diagnosis.pdf');plt.close(fig)
    result=dict(schema='native_background_variance_control_diagnosis_v29',recorded_at=datetime.now(timezone.utc).isoformat(),
        registration=bind(registration),native_review=reg['native_review'],reference_bank=reg['reference_bank'],
        status='verified_descriptive_control_failure',controls=controls,image_timeouts=timeouts,
        exact_paired_reference_image_paths=pair_counts,all_control_sensory_schedules_identical=True,
        expected_background_mean_preserved=True,interpretation='Changed background variance shifts E/I responsiveness despite fixed expected input; this example does not identify inhibition alone as the cause.',
        tested_eta_points_rejected_under_registered_40Hz_controls=True,raw_timeout_diagnostic_is_not_valid_model_accuracy=True,
        human_outcomes_read=False,new_simulations=0,new_behavioral_fits=0,held_evaluation_performed=False,
        process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        human_fit_accepted=False,goal_complete=False,
        artifacts={p.name:bind(p) for p in output.iterdir() if p.is_file()})
    (output/'report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=run(a.registration,a.output);print(json.dumps(dict(status=r['status'],process_seconds=r['process_seconds'],new_fits=0)))
