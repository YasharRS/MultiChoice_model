"""Show original stimulus JPEGs next to exact frozen Wang sensory schedules."""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from bridge.incumbent_wang_capsule import EvidenceCapsule
from bridge.frozen_case_capsule import FrozenCaseEvidenceCapsule


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def render(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve previous exports')
    work=ROOT.parent/'work'
    prior=work/'pooled_human_fit_20261104_v30/best_fit_neural_explanations_02'
    manifest_path=prior/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    seal=json.loads((ROOT/'research/BEST_FIT_NEURAL_FIGURES_20261104_v30.json').read_text())
    if sha(manifest_path)!=seal['manifest']['sha256']:raise ValueError('Reviewed example manifest changed')
    archive=Path(manifest['array_export']['path'])
    if sha(archive)!=manifest['array_export']['sha256']:raise ValueError('Verified input arrays changed')
    images=json.loads((prior/'image_provenance.json').read_text())['images']
    lookup={(v['task'],v['index']):v for v in images}
    capsules={
        '3class':EvidenceCapsule(work/'kaggle_parallel_vision/20261031t201300z-incumbent-wang-20261103t103824z/portable/human_evidence',
            '6dea6d71660810c74a6aa2839c2b4a597fbdbc56f9766e0f5c130f551f351bb4','3class','616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966'),
        '4class':FrozenCaseEvidenceCapsule(work/'iterative_human_fit/20261031t201300z/frozen_case_capsules/4class-trained',
            '8886b21926b73ea1868c22f4dfdcc9501a3025f82f243f1f204bd6f26e2705e6','4class','295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b')}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image
    colors={'car':'#3769ae','cow':'#008b95','dog':'#e68a00','horse':'#9850ac','cup':'#9352a3','pear':'#23834e'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    boundaries=np.rint(np.linspace(50,1050,31)/.1)*.1
    output.mkdir(parents=True)
    receipt=dict(schema='original_stimulus_exact_sensory_schedule_examples_v32',source_manifest=dict(path=str(manifest_path),sha256=sha(manifest_path)),
        source_arrays=dict(path=str(archive),sha256=sha(archive)),tasks={},new_fits=0,new_native_paths=0,
        held_human_outcomes_read=False,selection='Reuse all14 original outcome-independent SHA-ranked source0-held examples; no new example selection.',
        units='Sensory Poisson rate Hz per selective neuron, not membrane current nA.',
        window='Assumed neural embedding50--1050ms, not measured experimental display duration.')
    with np.load(archive,allow_pickle=False) as arrays:
        for task,spec in manifest['tasks'].items():
            cap=capsules[task];classes=spec['classes'];rows=spec['selected'];case='source_0' if task=='3class' else 'causal-kernel'
            rates={};checks=[]
            for row in rows:
                index=row['row_index'];im=lookup[task,index];path=Path(im['path'])
                if sha(path)!=im['expected_sha256']:raise ValueError('Original stimulus pixels changed')
                item=dict(cap.samples['test_noisy'][index],index=index)
                if any(item[k]!=row[k] for k in ('source_id','label','noise_level')):raise ValueError('Image/input alignment differs')
                evidence=cap.evidence(case,item);c=spec['contrast']
                expected=(c*evidence+(1-c)*evidence.mean(axis=1,keepdims=True))*cap.gain_hz(case,spec['gain'])
                actual=arrays[f'{task}_image_{index}_sensory_Hz'].copy()
                np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-9)
                if actual.shape!=(30,len(classes)) or not np.isfinite(actual).all() or np.any(actual<0):raise ValueError('Invalid actual input rates')
                rates[index]=actual
                checks.append(dict(index=index,source_id=row['source_id'],label=row['label'],noise_level=row['noise_level'],image_path=str(path),
                    image_sha256=sha(path),input_reconstruction_max_abs_error=float(np.max(np.abs(actual-expected)))))
            fig=plt.figure(figsize=(16,2.65*len(classes)+1.6))
            grid=fig.add_gridspec(len(classes),4,width_ratios=[1,2.75,1,2.75],left=.035,right=.985,bottom=.095,top=.88,wspace=.30,hspace=.42)
            ymax=max(v.max() for v in rates.values())*1.10
            for number,row in enumerate(rows):
                group=number//2;side=number%2;index=row['row_index'];source=row['source_id'].split('/')[-1]
                ax=fig.add_subplot(grid[group,side*2]);im=lookup[task,index]
                with Image.open(im['path']) as original:ax.imshow(original.convert('L'),cmap='gray',vmin=0,vmax=255)
                ax.set_axis_off();ax.set_title(classes[row['label']].title()+f" | {row['noise_level']:.0%} noise",fontsize=11,weight='bold',pad=8)
                ax.text(.5,-.055,source,transform=ax.transAxes,ha='center',fontsize=8,color='#4c5e73')
                line=fig.add_subplot(grid[group,side*2+1]);line.axvspan(50,1050,color='#ebf3f6',zorder=0)
                for k,name in enumerate(classes):line.stairs(np.r_[0.,rates[index][:,k],0.],np.r_[0.,boundaries,1100.],color=colors[name],lw=1.9)
                line.set(xlim=(0,1100),ylim=(0,ymax),ylabel='Sensory input (Hz)',xticks=[0,250,500,750,1000]);line.grid(alpha=.18)
                if group==len(classes)-1:line.set_xlabel('Model time (ms)')
            fig.suptitle(f'{len(classes)} choices | original images and their frozen Wang inputs',y=.982,fontsize=18,weight='bold')
            fig.text(.5,.94,f"Same class weights across images | 30 bins | gain {spec['gain']:g}, contrast {spec['contrast']:g} | fixed TRAIN scale",ha='center',color='#43556a',fontsize=11)
            fig.legend([Line2D([],[],color=colors[c],lw=2) for c in classes],[c.title() for c in classes],loc='upper center',bbox_to_anchor=(.5,.925),ncol=len(classes),frameon=False)
            fig.text(.035,.025,'Original ETH-animal v32 stimuli; left column 68% noise, right column 92%. No per-image scaling.\nThese are prescribed sensory rates (Hz), not electrical currents (nA). Sensory window 50--1050ms; no new fitting or neural simulation.',fontsize=9,color='#43556a')
            paths=[]
            for ext in ('png','svg'):
                p=output/(task+'_images_and_sensory_inputs.'+ext);fig.savefig(p,dpi=180,facecolor='white');paths.append(dict(path=str(p),sha256=sha(p)))
            plt.close(fig);receipt['tasks'][task]=dict(classes=classes,head_sha256=cap.cases[case]['mapping_sha256'],gain=spec['gain'],contrast=spec['contrast'],checks=checks,figures=paths)
    (output/'manifest.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=render(a.output);print(json.dumps(dict(status='rendered_exact_inputs',images=sum(len(x['checks']) for x in result['tasks'].values()))))
