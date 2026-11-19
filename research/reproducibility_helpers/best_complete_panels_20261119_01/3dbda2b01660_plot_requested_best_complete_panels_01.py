"""Display locked raw native accuracy/DT and existing fixed primary confidence."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as stats
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0, str(R))


def pin(path):
    p = Path(path).resolve(); raw = p.read_bytes()
    return dict(path=str(p), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(receipt):
    assert pin(receipt['path'])['sha256'] == receipt['sha256']
    return read(receipt['path'])


def save(path, value):
    with Path(path).open('x', encoding='utf8', newline='\n') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n')


def main(regpath):
    cpu, wall = time.process_time(), time.monotonic()
    reg = read(regpath); assert pin(__file__)['sha256'] == reg['source']['sha256']
    for receipt in reg['pins']:
        assert pin(receipt['path'])['sha256'] == receipt['sha256']
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    from tools.plot_filtered_intrinsic_r3 import human_cells
    with numerical_slot(state_lock, Path(reg['coordination_root'])):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
        frozen = checked(reg['previous_numeric']); tasks = []
        for spec in frozen['tasks']:
            task = spec['task']; target = checked(spec['sources']['target']); scores = {
                r: checked(p) for r,p in spec['sources']['scores'].items()}
            human, delta = human_cells(target, {})
            assert delta < 1e-12
            cells = []
            for old in spec['cells']:
                label, noise = old['label'], old['noise_percent'] / 100
                h = next(c for c in human if c['label'] == label and c['noise_level'] == noise)
                arms = {}
                for role in ('reference', 'candidate'):
                    c = next(c for c in scores[role]['conditions'] if c['label'] == label and c['noise_level'] == noise)
                    assert abs(c['model_accuracy']*100-old[role][0]) < 1e-12
                    arms[role] = [old[role][0], c['model']['DT'], old[role][1]]
                cells.append(dict(label=label, noise_percent=old['noise_percent'],
                    human_mean=[old['human_mean'][0], h['DT']['mean'], old['human_mean'][1]],
                    human_SEM=[old['human_SEM'][0], h['DT']['SEM'], old['human_SEM'][1]], **arms))
            pooled = []
            for old in spec['pooled']:
                part = [c for c in cells if c['noise_percent'] == old['noise_percent']]
                hs = [c for c in human if round(c['noise_level']*100) == old['noise_percent']]
                persons = [stats.fmean(v) for v in zip(*(h['DT']['person_means'] for h in hs), strict=True)]
                pooled.append(dict(noise_percent=old['noise_percent'],
                    human_mean=[old['human_mean'][0], stats.fmean(persons), old['human_mean'][1]],
                    human_SEM=[old['human_SEM'][0], stats.stdev(persons)/math.sqrt(20), old['human_SEM'][1]],
                    **{r: [stats.fmean(c[r][m] for c in part) for m in range(3)] for r in ('reference','candidate')}))
            mae = [stats.fmean(abs(c['candidate'][m]-c['human_mean'][m]) for c in cells) for m in range(3)]
            assert abs(mae[0]/100-scores['candidate']['metrics']['accuracy_mae']) < 1e-12
            assert abs(mae[1]-scores['candidate']['metrics']['DT_mean_mae_s']) < 1e-12
            assert abs(mae[2]-spec['confidence_MAE']['sigmoid']['candidate']) < 1e-12
            tasks.append(dict(task=task, classes=spec['classes'], images=spec['images'], human_rows=spec['human_rows'],
                C1_images=spec['C1_images'], cells=cells, pooled=pooled, MAE=mae,
                source=spec['sources'], confidence='previous reference-only sigmoid; no refit'))
        out = Path(reg['output']); out.mkdir()
        plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.spines.top':False,
            'axes.spines.right':False, 'figure.facecolor':'white', 'svg.fonttype':'none'})
        titles = ['Raw Wang choice accuracy', 'Mean decision time', 'Confidence | fixed primary map']
        limits = []

        def draw(ax, part, metric, label):
            x = [c['noise_percent'] for c in part]
            ax.errorbar(x,[c['human_mean'][metric] for c in part], yerr=[c['human_SEM'][metric] for c in part],
                fmt='o-',color='#223247',lw=2,ms=5,capsize=3,label='Human mean +/- SEM (20 people)',zorder=4)
            ax.plot(x,[c['reference'][metric] for c in part],'^--',color='#929bab',lw=2,ms=6,label='Paired reference (R1)',zorder=2)
            ax.plot(x,[c['candidate'][metric] for c in part],'-s',color='#008b91',lw=2,ms=5,label='Lowest registered accuracy/DT cost (R1)',zorder=3)
            lo = min(min(c[r][metric] for r in ('reference','candidate')) if c['human_mean'][metric]-c['human_SEM'][metric] > min(c[r][metric] for r in ('reference','candidate')) else c['human_mean'][metric]-c['human_SEM'][metric] for c in part)
            hi = max(max(c[r][metric] for r in ('reference','candidate')) if c['human_mean'][metric]+c['human_SEM'][metric] < max(c[r][metric] for r in ('reference','candidate')) else c['human_mean'][metric]+c['human_SEM'][metric] for c in part)
            pad = max(.02 if metric==1 else 3., .12*(hi-lo)); step = .05 if metric==1 else 5.
            lower=max(0,step*math.floor((lo-pad)/step)); upper=step*math.ceil((hi+pad)/step)
            if metric != 1: upper=min(100.,upper)
            ax.set(ylim=(lower,upper),xlim=(66,94),xticks=x,title=label+' | '+titles[metric],
                xlabel='Gray-pixel noise (%)',ylabel=['Correct choices (%)','DT (s)','Confidence (0-100)'][metric])
            ax.grid(alpha=.2); ax.yaxis.set_major_locator(MaxNLocator(6))
            limits.append(dict(panel=label,metric=titles[metric],Y_min=lower,Y_max=upper))

        configs=[('best_raw_fit_pooled',[(t,None) for t in tasks])]
        configs += [(t['task']+'_best_raw_fit_by_class',[(t,k) for k in range(len(t['classes']))]) for t in tasks]
        files=[]
        for stem, panels in configs:
            fig,axes=plt.subplots(len(panels),3,figsize=(17,3.05*len(panels)+1.55),squeeze=False)
            for r,(task,label) in enumerate(panels):
                part=task['pooled'] if label is None else [c for c in task['cells'] if c['label']==label]
                name=task['task'][0]+'-choice pooled' if label is None else task['classes'][label].capitalize()
                for m in range(3): draw(axes[r,m],part,m,name)
            handles,labels=axes[0,0].get_legend_handles_labels()
            fig.suptitle('Closest measured raw Wang fits under the registered accuracy / DT cost',fontsize=18,weight='bold',y=.99)
            fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.945 if len(panels)>2 else .93),ncol=3,frameon=False,fontsize=10.5)
            fig.tight_layout(rect=(.005,.09,.995,.91 if len(panels)>2 else .865),w_pad=2.2,h_pad=2.1)
            fig.text(.04,.023,'Accuracy and DT: all540 /720 images. Confidence: fixed C1 masks418 /558; previous sigmoid maps applied without refitting.\nHuman bars: SEM across20people. Models: one actual repeat; no model repeat SEM. Each panel has its own Y range. No accepted final fit.',fontsize=9,color='#566373')
            for ext in ('.png','.svg'):
                p=out/(stem+ext);fig.savefig(p,dpi=165,facecolor='white');files.append(pin(p))
            plt.close(fig)
        save(out/'plot_values.json',dict(schema='selected_raw_accuracy_DT_C_panels_v1',tasks=tasks,axis_limits=limits,
            individual_human_values_exported=False,original_numeric=reg['previous_numeric']))
        zpath=out/'best_raw_fit_plots.zip'
        with ZipFile(zpath,'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
            for p in out.glob('*.png'):z.write(p,arcname=p.name)
        save(out/'report.json',dict(schema='requested_best_registered_raw_fit_panels_v1',source=pin(__file__),
            registration=pin(regpath),original_numeric=reg['previous_numeric'],plots=files,download=pin(zpath),
            numeric=pin(out/'plot_values.json'),score_MAEs_reproduced=True,no_observer_refits=True,
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,
            no_new_fits=True,no_API=True,no_new_native_run=True,accepted=False,goal_remains_paused=True))
    print(json.dumps(dict(report=pin(out/'report.json'),figures=[f['path'] for f in files if f['path'].endswith('.png')])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registration',type=Path,required=True);main(p.parse_args().registration)
