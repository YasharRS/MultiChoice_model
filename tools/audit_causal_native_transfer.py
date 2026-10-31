"""Locate loss between frozen class evidence, Wang rates and a fixed readout.

Uses independently verified native paths only. This is descriptive diagnosis
on previously used stimuli, not TRAIN selection or a new decision policy.
No fitting, extra neural samples, SNN changes or synthetic choices are made.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from decision.readout import causal_rates
from tools.collect_kaggle_wang_results import Inventory


def leader(values):
    values=np.asarray(values);top=values.max(axis=-1);unique=(values==top[...,None]).sum(axis=-1)==1
    return np.where((top>0)&unique,values.argmax(axis=-1),-1)


def summarize(rows,k):
    truth=np.array([r['label'] for r in rows]);pre=np.array([r['input_choice'] for r in rows]);post=np.array([r['legacy_choice'] for r in rows])
    end=np.array([r['end_of_input_rate_leader'] for r in rows]);matrix=np.zeros((k,k+2),int)
    for row,a,b in zip(rows,truth,post):matrix[a,b if b>=0 else k if row.get('legacy_tie') else k+1]+=1
    def rank_summary(predictions):
        table=np.zeros((k,k+1),int)
        for a,b in zip(truth,predictions):table[a,b if b>=0 else k]+=1
        return dict(confusion=table.tolist(),recall=(table[np.arange(k),np.arange(k)]/table.sum(axis=1)).tolist(),
            response_frequencies=(table.sum(axis=0)/len(rows)).tolist())
    return dict(n=len(rows),input_integral_accuracy=float(np.mean(pre==truth)),legacy_decision_accuracy=float(np.mean(post==truth)),
        end_of_input_rate_leader_accuracy=float(np.mean(end==truth)),legacy_confusion=matrix.tolist(),
        input_rank_summary=rank_summary(pre),end_rate_rank_summary=rank_summary(end),
        legacy_response_frequencies=(matrix.sum(axis=0)/len(rows)).tolist(),
        input_correct_native_wrong=int(((pre==truth)&(post>=0)&(post!=truth)).sum()),
        input_correct_native_unanswered=int(((pre==truth)&(post<0)).sum()),
        input_correct_end_rate_wrong=int(((pre==truth)&(end!=truth)).sum()),
        input_correct_end_rate_correct_but_legacy_wrong=int(((pre==truth)&(end==truth)&(post!=truth)).sum()),
        input_wrong_native_correct=int(((pre!=truth)&(post==truth)).sum()),
        unanswered=int((post<0).sum()),ties=sum(bool(r.get('legacy_tie')) for r in rows),
        timeouts=sum(bool(r.get('legacy_timeout')) for r in rows),
        legacy_recall=(matrix[np.arange(k),np.arange(k)]/matrix.sum(axis=1)).tolist())


def audit(bank_path,output):
    bank_path,output=Path(bank_path).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Keep transfer diagnoses immutable')
    m=read(bank_path);proof=read(m['source_proof']);task=m['task'];k=int(task[0]);jobs=read(m['source_jobs']);job=next(j for j in jobs['jobs'] if j['tasks']==[task])
    if job.get('controlled_coupling_design')!='causal_train_v1':raise ValueError('This audit requires the registered fixed1000ms/gain8 causal comparison')
    if (m['status']!='derived' or proof['status']!='verified' or sha(m['source_proof'])!=m['source_proof_sha256']
            or sha(m['source_jobs'])!=m['source_jobs_sha256'] or sha(m['physical_rows'])!=m['physical_rows_sha256']
            or sha(m['outcomes'])!=m['outcomes_sha256'] or sha(m['source_inventory'])!=m['source_inventory_sha256']):
        raise ValueError('Verified native source bindings changed')
    state_path=Path(m['source_inventory']).parent.parent/'deployment_causal_frozen.json';state=read(state_path)
    if sha(state_path)!=proof['deployment_sha256']:raise ValueError('Frozen native version state changed')
    inv=Inventory(m['source_inventory'],job,state['jobs'][job['job']],state_path.parent)
    physical=read(m['physical_rows']);lookups={name:{(r['batch'],r['slot']):(col,r) for col,r in enumerate(rows)} for name,rows in physical.items()}
    with np.load(m['outcomes'],allow_pickle=False) as z:
        choice=z['choice'].copy();ties=z['tie'].copy();timeouts=z['timeout'].copy()
    views={name:next(i for i,v in enumerate(m['views']) if v['physical_candidate']==name and v['readout_id']=='legacy-gate075') for name in m['models']}
    records=[];curves={};down=np.arange(0,30000,100);relative_time=(down*.1-50).tolist()
    for batch in job['native_plan']['batches']:
        if batch['phase']!='intrinsic_search':continue
        name=batch['setting']['id'];prefix=f"human_outputs/batches/batch_{batch['index']:04d}/";meta=inv.json(prefix+'batch.json')
        inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
        with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as z:
            evidence=z['input_evidence'].copy();gain=float(z['gain_hz']);rates=causal_rates(z['pool_counts'])
        durations=np.diff(meta['bin_boundaries_ms']);pre=leader((evidence*durations[None,:,None]).sum(axis=1))
        end_mask=(np.arange(30000)*.1>=meta['input_window_ms'][1]-50)&(np.arange(30000)*.1<meta['input_window_ms'][1])
        end=leader(rates[:,:,end_mask].mean(axis=2))
        for slot,item in enumerate(batch['items']):
            if item is None:continue
            col,row=lookups[name][batch['index'],slot]
            if (item['source_id'],item['noise_level'],item['label'])!=(row['source_id'],row['noise_level'],row['label']):
                raise ValueError('Image/label/noise/slot alignment changed')
            c=int(item['label']);level=float(item['noise_level'])
            rec=dict(model=name,evidence_case=batch['setting']['evidence_case'],source_id=item['source_id'],label=c,noise_level=level,
                batch=batch['index'],slot=slot,input_choice=int(pre[slot]),legacy_choice=int(choice[views[name],col]),
                legacy_tie=bool(ties[views[name],col]),legacy_timeout=bool(timeouts[views[name],col]),
                end_of_input_rate_leader=int(end[slot]),native_ref=job['kernel_slug'],native_version=1)
            records.append(rec);key=name,str(level)
            if key not in curves:curves[key]=dict(n=0,input_true=np.zeros(30),input_other=np.zeros(30),rate_true=np.zeros(len(down)),rate_other=np.zeros(len(down)))
            entry=curves[key];entry['n']+=1;other=[i for i in range(k) if i!=c]
            entry['input_true']+=evidence[slot,:,c]*gain;entry['input_other']+=evidence[slot][:,other].max(axis=1)*gain
            entry['rate_true']+=rates[slot,c,down];entry['rate_other']+=rates[slot,other][:,down].max(axis=0)
    summaries={name:dict(evidence_case=next(c['evidence_case'] for c in job['native_plan']['candidates'] if c['id']==name),
        all_noise=summarize([r for r in records if r['model']==name],k),
        by_noise={str(n):summarize([r for r in records if r['model']==name and r['noise_level']==n],k) for n in sorted({r['noise_level'] for r in records})}) for name in m['models']}
    expected=len(job['native_plan']['sources'])*len({r['noise_level'] for r in records})
    if any(s['all_noise']['n']!=expected for s in summaries.values()):
        raise ValueError('Incomplete matched image coverage')
    normalized={name:{level:{key:(value/entry['n']).tolist() for key,value in entry.items() if key!='n'}|{'n':entry['n']}
        for (model,level),entry in curves.items() if model==name} for name in m['models']}
    output.mkdir(parents=True)
    result=dict(schema='causal_native_transfer_audit_v2',status='diagnostic_verified_source',task=task,source_bank=str(bank_path),source_bank_sha256=sha(bank_path),code_sha256=sha(__file__),
        native_ref=job['kernel_slug'],native_version=1,models=summaries,curves=normalized,rate_time_relative_to_input_ms=relative_time,
        input_bin_centers_relative_ms=((np.array(meta['bin_boundaries_ms'][:-1])+meta['bin_boundaries_ms'][1:])/2-50).tolist(),
        records=records,new_neural_trials=0,parameters_changed=False,test_used_for_selection=False,human_fitting_performed=False,goal_complete=False,
        policy='Legacy comparison only: threshold20Hz for3class/30Hz for4class, gate0.75 of1000ms evidence;50ms causal population rates',
        interpretation='Evidence-integral class and end-of-input rate leader are diagnostics, not accepted decisions or information bounds. Previously used noisy images; one neural path/image; no neural uncertainty estimate.')
    write(output/'comparison.json',result);figures(result,output);return result


def figures(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none'})
    for noise in ('.68','.92'):
        level=str(float(noise));fig,axes=plt.subplots(2,len(result['models']),figsize=(13,7),layout='constrained',squeeze=False,sharex=True)
        for col,(name,summary) in enumerate(result['models'].items()):
            c=result['curves'][name][level];parts=summary['evidence_case'].split('__')
            base=parts[0].replace('reference-global-temporal','Global temporal').replace('regional-temporal','Regional temporal').replace('regional-shared','Regional shared').replace('global-shared','Global shared')
            label=base+('\n'+parts[1]+' / '+','.join(parts[2:]) if len(parts)>1 else '')
            top,bottom=axes[:,col];x=result['input_bin_centers_relative_ms'];clock=np.array(result['rate_time_relative_to_input_ms'])
            for key,color,label_key in (('true','#1976a3','True class'),('other','#c35735','Strongest alternative')):
                top.plot(x,c['input_'+key],color=color,label=label_key)
                bottom.plot(clock,c['rate_'+key],color=color,label=label_key)
            for ax in (top,bottom):
                ax.set_xlim(0,1250);ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.axvline(750,color='#666',ls=':',lw=1)
                ax.axvspan(1000,1250,color='#eee',alpha=.6);ax.set_xlabel('Modeled time since sensory onset (ms)')
            top.set_title(name+'\n'+label,fontsize=8,wrap=True);top.set_ylabel('Additional sensory input (Hz)');bottom.set_ylabel('Wang selective population (Hz)')
        axes[0,0].legend();fig.suptitle(result['task']+f' | input → full Wang | noise {100*float(level):.0f}%')
        n=next(iter(result['models'].values()))['all_noise']['n']
        fig.supxlabel(f'Same {n} noisy images per model; source/slot matched; R1 only. Dotted line: legacy readout availability gate.\nGray: after evidence ends. Rate leader is not a decision. Diagnostics do not select or refit a model.',fontsize=9)
        for suffix in ('png','svg'):fig.savefig(output/('input_circuit_noise'+str(round(100*float(level)))+'.'+suffix),dpi=160)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bank',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    from tools.cpu_fit_slots import reserve
    with reserve(ROOT.parent/'work/cpu_fit_slots',timeout=600):r=audit(a.bank,a.output)
    print(json.dumps(dict(task=r['task'],models={m:s['all_noise'] for m,s in r['models'].items()},goal_complete=False)))
