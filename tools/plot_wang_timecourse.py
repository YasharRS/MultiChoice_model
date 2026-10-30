"""Plot verified native state diagnostics separately from behavioral decisions."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha


def plot(round_id,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve each figure review')
    root=ROOT.parent/'work/iterative_human_fit'/round_id;path=root/'timecourse_activation_s1.json';data=read(path)
    proof=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-activation-intrinsic-s1')/'verified/comparison.json'
    if sha(proof)!=data['native_bank_sha256']:raise ValueError('Time-course/native binding changed')
    bank=read(proof);output.mkdir(parents=True);fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained');bindings={str(path):sha(path)}
    for task,ax in zip(('3class','4class'),axes):
        fit_path=root/'cpu'/task/'activation-intrinsic-s1/result.json';fit=read(fit_path);bindings[str(fit_path)]=sha(fit_path)
        entry=next(j for j in bank['jobs'] if j['task']==task)
        if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Native outcomes changed')
        rows=[r for r in map(json.loads,Path(entry['endpoint_path']).read_text().splitlines()) if r['candidate']=='original-circuit' and r['threshold_hz']==fit['original']['threshold_hz'] and r['noise_level']>0]
        records=sorted([r for r in data['tasks'][task] if r['candidate']=='original-circuit'],key=lambda r:r['latency_ms'])
        t=[r['latency_ms'] for r in records];score=[r['state_choice']['accuracy'] for r in records]
        native=np.mean([r['choice']==r['label'] and not r['tie'] and not r['timeout'] for r in rows]);median=float(np.median([r['L_s']*1000 for r in rows if r['choice']>=0]));full=records[0]['full_input_accuracy']
        ax.axvspan(0,1000,color='#d9e2e5',alpha=.45,label='Assumed evidence window')
        ax.plot(t,score,'o-',color='#087b8e',lw=2,label='Causal population-state decoder')
        ax.axhline(full,color='#4a7250',ls='--',label=f'Complete-input decoder: {full:.1%}')
        ax.axhline(native,color='#b24b43',ls=':',lw=2,label=f'Original first crossing: {native:.1%}')
        ax.axvline(median,color='#b24b43',ls='-.',alpha=.8)
        ax.annotate(f'Median original decision\n{median:.0f} ms',xy=(median,native),xytext=(700,.16),arrowprops=dict(arrowstyle='->',color='#b24b43'),fontsize=9,color='#8e3e37')
        ax.set(title=f'{task}: same {len(rows)} noisy images',xlabel='Neural time after input onset (ms)',ylabel='Diagnostic decoding accuracy',ylim=(0,1),xlim=(0,3000))
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.legend(loc='lower right',fontsize=8)
    fig.suptitle('Class information arrives after the original decision readout\nFull 2,000-neuron Wang circuits; frozen convolution weights',fontsize=13)
    fig.supxlabel('State/input decoders are diagnostics, not revised behavioral scores or information bounds. One native path/image; neural ms are not human RT.',fontsize=8)
    fig.savefig(output/'timecourse.png',dpi=180);fig.savefig(output/'timecourse.svg');plt.close(fig)
    write(output/'provenance.json',dict(inputs=bindings,native_proof_sha256=sha(proof),source_sha256=sha(__file__),neural_simulation_changed=False,behavioral_readout_changed=False));return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--round-id',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(plot(a.round_id,a.output))
