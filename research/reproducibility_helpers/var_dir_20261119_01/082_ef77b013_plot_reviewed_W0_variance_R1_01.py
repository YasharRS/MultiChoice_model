"""Raw native choice/DT diagnostic; human SEM, no invented R1 neural SEM."""
import argparse,collections,csv,hashlib,json,math,os,statistics,sys,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
sys.path.insert(0,str(R));sys.dont_write_bytecode=True
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01'
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def read(p):return json.loads(Path(p).read_bytes())
def checked(p):assert pin(p['path'])['sha256']==p['sha256'];return read(p['path'])
def main(regpath):
    registration=read(regpath)
    assert pin(__file__)["sha256"]==registration["source"]["sha256"]
    for receipt in registration["pins"]:assert pin(receipt["path"])["sha256"]==receipt["sha256"]
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,R.parent/'work/native_intrinsic_observer_coordination'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        cpu,wall=time.process_time(),time.monotonic()
        reviewpath=O/'W0_sensory_variance_fixed_independent_native_review_02/report.json';review=read(reviewpath)
        assert review['status']=='passed' and review['actual_repeats']==[0] and not review['accepted']
        bank=checked(review['verified_bank']);target=checked(registration['target']);dataset=target['input_pins']['dataset']
        assert pin(dataset['path'])['sha256']==dataset['sha256']
        human=collections.defaultdict(lambda:collections.defaultdict(list));people=set();n=0
        with Path(dataset['path']).open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                p=r['subject_id'];noise=round(float(r['noise_level']),2);label=int(r['true_label_vision'])
                human[label,noise][p].append((int(r['choice_vision'])==label,float(r['decision_time_s'])));people.add(p);n+=1
        assert n==14324 and len(people)==20
        roles={role:checked(record['endpoints']) for role,record in zip(('reference','candidate'),bank['records'],strict=True)}
        noises=[.68,.74,.80,.86,.92];labels=['Car','Cow','Cup','Pear'];values={}
        for label in range(4):
            for noise in noises:
                h=human[label,noise];assert set(h)==people
                subject=[[statistics.fmean(v[k] for v in h[p]) for k in (0,1)] for p in sorted(people)]
                native={}
                for role,rows in roles.items():
                    group=[r for r in rows if r['label']==label and math.isclose(r['noise_level'],noise,abs_tol=1e-12)]
                    assert len(group)==36
                    native[role]=[sum(r['choice']==label for r in group)/36,statistics.fmean(r['L_s']+.40484409904298024 for r in group if r['choice']>=0)]
                values[label,noise]=dict(subjects=subject,native=native)
                t=next(c for c in target['cells'] if c['label']==label and math.isclose(c['noise_level'],noise,abs_tol=1e-12))
                assert abs(statistics.fmean(v[0] for v in subject)-t['choice'][label])<1e-12
                assert abs(statistics.fmean(v[1] for v in subject)-t['DT'])<1e-12
        out=O/'W0_variance_R1_figures_01';out.mkdir()
        plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
        numeric=[]
        for pooled,name in ((True,'W0_variance_R1_pooled'),(False,'W0_variance_R1_by_class')):
            selected=[None] if pooled else list(range(4));fig,axes=plt.subplots(len(selected),2,figsize=(12,4.4*len(selected)),squeeze=False)
            for row,label in enumerate(selected):
                for k,metric in enumerate(('Choice accuracy','Mean decision time')):
                    hv=[];hs=[];model={role:[] for role in roles}
                    for noise in noises:
                        cell=[values[l,noise] for l in (range(4) if label is None else [label])]
                        h=[statistics.fmean(c['subjects'][p][k] for c in cell) for p in range(20)]
                        scale=100 if k==0 else 1
                        hv.append(statistics.fmean(h)*scale);hs.append(statistics.stdev(h)/math.sqrt(20)*scale)
                        for role in roles:model[role].append(statistics.fmean(c['native'][role][k] for c in cell)*scale)
                    ax=axes[row,k];x=[round(noise*100) for noise in noises]
                    ax.errorbar(x,hv,yerr=hs,color='#202d3d',marker='o',capsize=4,label='Human mean +/- SEM (20 people)')
                    ax.plot(x,model['reference'],'s--',color='#07838b',label='Matched W0 reference, event scale1 (R1)')
                    ax.plot(x,model['candidate'],'^-',color='#d9781c',label='Mean-preserving event scale1.5 (R1)')
                    if k==0:ax.axhline(100/4,color='#9da5b0',ls=':',lw=1.5);ax.set_ylim(0,100)
                    else:ax.set_ylim(0,1.2)
                    ax.set_xticks(x);ax.grid(alpha=.2);ax.set_xlabel('Gray-pixel noise (%)');ax.set_ylabel('Correct responses (%)' if k==0 else 'Reported DT (s)')
                    ax.set_title(('Pooled' if label is None else labels[label])+' | '+metric)
                    numeric.append(dict(panel='pooled' if label is None else labels[label],metric=metric,noise_percent=x,human_mean=hv,human_SEM=hs,models=model))
            handles,legend=axes[0,0].get_legend_handles_labels();fig.legend(handles,legend,loc='upper center',ncol=3,bbox_to_anchor=(.5,.963),fontsize=9)
            fig.suptitle('W0: same frozen head and circuit; sensory-event variance control',fontsize=16,y=.998)
            fig.text(.06,.025,'All 720 noisy images; DT3+C1 cohort (14,324 rows). Native choices; fixed additive DT offset.\nOne actual neural repeat/arm: no neural SEM. Ties/timeouts remain accuracy errors; DT conditional on unique decisions.\nSame-cohort descriptive fit. Candidate worsens accuracy, JSD and bias; timeouts decrease, ties stay zero. No promotion. Neither model is accepted.',fontsize=9,color='#536175')
            fig.tight_layout(rect=(.02,.12,1,.90))
            fig.savefig(out/(name+'.png'),dpi=155);fig.savefig(out/(name+'.svg'));plt.close(fig)
        manifest=dict(schema='reviewed_W0_variance_raw_native_R1_figures_v1',source=pin(__file__),review=pin(reviewpath),numeric=pin(out/'numeric.json') if (out/'numeric.json').exists() else None,
            human_uncertainty='SEM of20participant means; pooled curve equally weights classes within each participant',neural_uncertainty='None from R1; not estimated from images/circuits as independent repetitions',
            process_CPU_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,no_new_fit=True,new_native_runs=0,accepted=False)
        with (out/'numeric.json').open('x',encoding='utf8',newline='\n') as f:json.dump(numeric,f,indent=2);f.write('\n')
        manifest['numeric']=pin(out/'numeric.json');manifest['plots']=[pin(p) for p in sorted(out.glob('*.png'))]+[pin(p) for p in sorted(out.glob('*.svg'))]
        manifest.update(status='completed',registration=pin(regpath),no_new_fits=True,no_API=True,no_new_native_run=True)
        with (out/'report.json').open('x',encoding='utf8',newline='\n') as f:json.dump(manifest,f,indent=2);f.write('\n')
        print(json.dumps(dict(manifest=pin(out/'report.json'),plots=[p['path'] for p in manifest['plots'] if p['path'].endswith('.png')])))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--registration',type=Path,required=True);main(parser.parse_args().registration)
