"""Display fixed best confidence reports on numeric and fixed 3/5-level scales.

Every actual human report and each of 64 frozen observation-quadrature draws
is quantized. Pooled means are never binned. No observer/model fit or model
selection is performed. Raw human trial rows are not exported.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
import argparse, csv, hashlib, json, sys, time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, rel_entr
from behavioral.pilot.observation import make_native, balanced_weights, quadrature
from behavioral.research.pooled_observation import endpoint_valid
from tools.confidence_transfer_common import load_task, require
from tools.compare_mean_confidence_transfer import route, require_TRAIN_review
from tools.fit_current_R10_human import checked_inputs
from tools.fit_human_bridge_native import binding

WORK = ROOT.parent / 'work'
POOLED = WORK / 'pooled_human_fit_20261101'
CUTS = {3: np.array([100./3.,200./3.]), 5: np.array([20.,40.,60.,80.])}
NAMES = {3: ['Low','Medium','High'], 5: ['Very low','Low','Medium','High','Very high']}
HUMAN, MODEL = '#24364b', '#008c95'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def quantize(values, levels):
    a = np.asarray(values, dtype=float)
    if levels not in CUTS or not np.isfinite(a).all() or np.any((a < 0) | (a > 100)):
        raise ValueError('Finite original0--100 reports and preregistered bins required')
    return np.searchsorted(CUTS[levels], a, side='right')


def confidence_draws(native, calibration, model=None):
    z = quadrature(0)[:, 2]
    if model is None:
        t = np.asarray(calibration['theta'], float)
        return 100 * expit(t[4] + t[5] * native.log_gap[:,None] + t[6] * z[None,:])
    x = (np.column_stack((native.log_gap,native.log_latency)) - model['scales']['mean']) / model['scales']['rms']
    t = np.asarray(model['theta'],float)
    a = t[0] + t[1] * x[:,0]
    if model['family'] == 'M1': a += t[2] * x[:,1]
    return 100 * expit(a[:,None] + t[-1] * z[None,:])


def group_mean(values, weights):
    return float(np.average(values, weights=weights))


def replay_fold(human, rows, draws, expected, k):
    native = make_native(rows,k)
    hr = [r for r in human if endpoint_valid(r,'C')]
    hw = balanced_weights(hr,True)
    if draws.shape != (len(native.valid_indices),64): raise ValueError('Frozen64 quadrature geometry differs')
    error=[]
    for curve in expected['curves']:
        noise,label=curve['noise_level'],curve['label']
        hi=np.array([float(r['noise_level'])==noise and int(r['true_label_vision'])==label for r in hr])
        ni=np.array([float(rows[i]['noise_level'])==noise and int(rows[i]['label'])==label for i in native.valid_indices])
        if not hi.any() or not ni.any(): raise ValueError('Missing report group cannot be imputed')
        h=group_mean(np.array([r['confidence_0_100'] for r in hr],float)[hi],hw[hi])
        m=group_mean(draws[ni].mean(1),native.weights[native.valid_indices][ni])
        np.testing.assert_allclose([h,m],[curve['human']['C'],curve['model']['C']],rtol=0,atol=1e-9)
        error.append(abs(h-m))
    np.testing.assert_allclose(np.mean(error),expected['metrics']['C_mean_mae'],rtol=0,atol=1e-9)
    return dict(fold=expected['fold'],validation_rows=len(human),raw_C_mean_MAE=float(np.mean(error)),groups=len(error))


def load_best():
    best_path=ROOT/'research/CURRENT_BEST_FIT_DISPLAY_20261103.json'
    best=read(best_path)
    if best['status']!='verified_display_only_not_accepted_fit' or best['selected']['3class']['pipeline']!='current_confidence_pipeline' or best['selected']['4class']['pipeline']!='current_reference_R10_comparison_01':
        raise ValueError('Use the exact protected displayed incumbents; no new ranking')
    require(best['manifest']); records={}; proofs={'protected_best':binding(best_path),'display_manifest':best['manifest']}

    cpath=POOLED/'mean_confidence_transfer_human_comparison_01/comparison.json'; c=read(cpath)
    require(c['registration']);require(c['TRAIN_review']);reg=read(c['registration']['path']);proof=read(c['TRAIN_review']['path'])
    require_TRAIN_review(proof,reg['fit_plan'],reg['fit_ledger'])
    plan=read(reg['fit_plan']['path']);require(plan['registration']);fitreg=read(plan['registration']['path'])
    fits=Path(reg['fit_plan']['path']).parent
    locked={(r['task'],r['context'],r['arm']):r['selected'] for r in proof['selection']}
    protocol,human,views=load_task(fitreg,'3class'); k=3; models=[];all_rows=[];checks=[];model_sources=[]
    for fold in protocol['tasks']['3class']['folds']['source']:
        name=f"source_{fold['fold']}";v=views[name,'pipeline'];held=[r for r in human if r['source_id'] in fold['validation_ids']]
        nv=[r for r in v['native'] if r['source_id'] in fold['validation_ids']];n=make_native(nv,k)
        m=route(fits,'3class',name,'pipeline','selected',locked['3class',name,'pipeline'])
        draw=confidence_draws(n,v['old_calibration'],m)
        expected=next(f for f in c['results']['3class']['source']['pipeline']['selected']['folds'] if f['fold']==fold['fold'])
        checks.append(replay_fold(held,nv,draw,expected,k))
        all_rows.extend(nv)
        for j,i in enumerate(n.valid_indices):models.append(dict(row=nv[i],fold=fold['fold'],draws=draw[j]))
        model_sources.append(dict(context=name,selected_family=locked['3class',name,'pipeline'],old_TRAIN=v['old_TRAIN_result'],new_TRAIN=binding(fits/'3class'/name/'pipeline/TRAIN_result.json')))
    records['3class']=dict(human=human,native_all=all_rows,modeled=models,checks=checks,classes=protocol['tasks']['3class']['classes'],actual_native_repeats_per_image_per_head=1,
        original_best_metrics=best['selected']['3class']['metrics'],model_sources=model_sources)
    proofs.update(K3_comparison=binding(cpath),K3_TRAIN_review=c['TRAIN_review'],protocol=binding(POOLED/'protocol_01.json'))

    rpath=POOLED/'current_reference_R10_comparison_01/comparison.json';comp=read(rpath);require(dict(path=comp['binding']['plan_path'],sha256=comp['binding']['plan_sha256']))
    p=read(comp['binding']['plan_path']); protocol,bank,tasks=checked_inputs(p['protocol'],p['bank'])
    from behavioral.research.pooled_protocol import read_rows
    human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='4class'];native=tasks['4class']['rows'];models=[];all_rows=[];checks=[];model_sources=[]
    source=comp['tasks']['4class']['source']['parametric']
    for fold in protocol['tasks']['4class']['folds']['source']:
        name=f"source_{fold['fold']}";held=[r for r in human if r['source_id'] in fold['validation_ids']];nv=[r for r in native if r['source_id'] in fold['validation_ids']]
        fpath=Path(p['output'])/'4class'/name/'parametric.json';fit=read(fpath)
        if fit['status']!='converged' or fit['calibration']['status']!='converged': raise ValueError('Invalid frozen R10 observer')
        n=make_native(nv,4);draw=confidence_draws(n,fit['calibration'])
        expected=next(f for f in source['folds'] if f['fold']==fold['fold']);checks.append(replay_fold(held,nv,draw,expected,4))
        all_rows.extend(nv)
        for j,i in enumerate(n.valid_indices):models.append(dict(row=nv[i],fold=fold['fold'],draws=draw[j]))
        model_sources.append(dict(context=name,selected_family='old_parametric_gap',TRAIN_calibration=binding(fpath)))
    records['4class']=dict(human=human,native_all=all_rows,modeled=models,checks=checks,classes=protocol['tasks']['4class']['classes'],actual_native_repeats_per_image_per_head=10,
        original_best_metrics=best['selected']['4class']['metrics'],model_sources=model_sources)
    proofs.update(K4_comparison=binding(rpath),K4_fit_plan=binding(comp['binding']['plan_path']),K4_native_bank=binding(p['bank']))
    for task,r in records.items():
        if len(r['human'])!=int(task[0])*3600 or len({x['subject_id'] for x in r['human']})!=20 or len(r['checks'])!=5:
            raise ValueError('All original observations/subjects/source folds required')
        weighted=np.average([x['raw_C_mean_MAE'] for x in r['checks']],weights=[x['validation_rows'] for x in r['checks']])
        np.testing.assert_allclose(weighted,r['original_best_metrics']['C_mean_mae'],rtol=0,atol=1e-9)
        keys=[(r['source_id'],float(r['noise_level']),int(r['repeat'])) for r in r['native_all']]
        if len(keys)!=len(set(keys)): raise ValueError('Repeated OOF physical views cannot be extra trials')
    return records,proofs


def probabilities(values,weights,levels):
    a=quantize(values,levels).reshape(-1)
    weights=np.asarray(weights,float).reshape(-1)
    if len(a)!=len(weights): raise ValueError('Draw/weight alignment differs')
    p=np.bincount(a,weights=weights,minlength=levels);p/=p.sum()
    np.testing.assert_allclose(p.sum(),1,rtol=0,atol=1e-12)
    return p


def summarize(task,r):
    hr=[x for x in r['human'] if endpoint_valid(x,'C')];hw=balanced_weights(hr,True)
    na=r['native_all'];nw=balanced_weights(na,False);index={id(x):i for i,x in enumerate(na)}
    valid=r['modeled'];mw=np.array([nw[index[id(x['row'])]] for x in valid])
    hc=np.array([float(x['confidence_0_100']) for x in hr]);draws=np.stack([x['draws'] for x in valid])
    records=[]
    for noise in sorted({float(x['noise_level']) for x in hr}):
      for label,cls in enumerate(r['classes']):
        hi=np.array([float(x['noise_level'])==noise and int(x['true_label_vision'])==label for x in hr]);mi=np.array([float(x['row']['noise_level'])==noise and int(x['row']['label'])==label for x in valid])
        ai=np.array([float(x['noise_level'])==noise and int(x['label'])==label for x in na])
        if not hi.any() or not mi.any():raise ValueError('Missing human/model condition cannot be fabricated')
        base=dict(task=task,label=label,class_name=cls,noise_level=noise,human_numeric_mean=group_mean(hc[hi],hw[hi]),
            model_numeric_mean=group_mean(draws[mi].mean(1),mw[mi]),human_valid_C=int(hi.sum()),model_valid_paths=int(mi.sum()),model_all_paths=int(ai.sum()),
            model_unique_fraction=float(mw[mi].sum()/nw[ai].sum()))
        base['ordinal']={}
        for levels in CUTS:
            h=probabilities(hc[hi],hw[hi],levels);m=probabilities(draws[mi],np.repeat(mw[mi]/64,64),levels)
            midpoint=(h+m)/2;jsd=float((.5*rel_entr(h,midpoint)+.5*rel_entr(m,midpoint)).sum()/np.log(2))
            base['ordinal'][str(levels)]=dict(human_probability=h.tolist(),model_probability=m.tolist(),
                human_expected_category=float(h@np.arange(1,levels+1)),model_expected_category=float(m@np.arange(1,levels+1)),
                total_variation=float(.5*np.abs(h-m).sum()),jsd_bits=jsd,normalized_ordinal_W1=float(np.abs(np.cumsum(h-m)[:-1]).mean()))
        records.append(base)
    metrics={}
    for levels in CUTS:
        metrics[str(levels)]={n:float(np.mean([x['ordinal'][str(levels)][n] for x in records])) for n in ('total_variation','jsd_bits','normalized_ordinal_W1')}
        edges=np.r_[0.,CUTS[levels],100.];reps=(edges[:-1]+edges[1:])/2
        metrics[str(levels)]['derived_midpoint_mean_MAE_points']=float(np.mean([abs(np.array(x['ordinal'][str(levels)]['human_probability'])@reps-np.array(x['ordinal'][str(levels)]['model_probability'])@reps) for x in records]))
    return records,metrics,draws,mw,valid


def aggregate(rows,field,levels=None,category=None):
    noises=sorted({x['noise_level'] for x in rows});values=[]
    for noise in noises:
        group=[x for x in rows if x['noise_level']==noise]
        if levels is None:values.append(float(np.mean([x[field] for x in group])))
        elif category is None:values.append(float(np.mean([x['ordinal'][str(levels)][field] for x in group])))
        else:values.append(float(np.mean([x['ordinal'][str(levels)][field][category] for x in group])))
    return np.array(noises)*100,np.array(values)


def figures(records,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    files=[];legend=[Line2D([],[],color=HUMAN,marker='o'),Line2D([],[],color=MODEL,marker='s',ls='--')]
    def save(fig,name):
        for ext in ('png','svg'):
            path=output/(name+'.'+ext);fig.savefig(path,dpi=180,facecolor='white');files.append(path)
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8));fig.subplots_adjust(left=.07,right=.98,top=.82,bottom=.20,wspace=.27,hspace=.45)
    for ri,task in enumerate(('3class','4class')):
      for ci,levels in enumerate((None,3,5)):
        ax=axes[ri,ci]
        for side,color,marker,line in [('human',HUMAN,'o','-'),('model',MODEL,'s','--')]:
            x,y=aggregate(records[task],side+'_numeric_mean' if levels is None else side+'_expected_category',levels)
            ax.plot(x,y,color=color,marker=marker,ls=line,lw=2)
        ax.set(title=task[0]+' choices | '+('Original numeric reports' if levels is None else f'{levels} categories'),xlabel='Gray-pixel noise (%)',xticks=x)
        if levels is None:ax.set(ylim=(0,100),ylabel='Mean confidence (0--100)')
        else:ax.set(ylim=(.8,levels+.2),yticks=np.arange(1,levels+1),yticklabels=NAMES[levels],ylabel='Expected reported category')
        ax.grid(alpha=.17)
    fig.suptitle('Same frozen best models | numeric and fixed ordinal confidence displays',fontsize=17,y=.97)
    fig.legend(legend,['Human','Model'],loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,frameon=False)
    fig.text(.07,.105,'Every human report and each frozen observer draw is categorized BEFORE averaging. No binning of pooled means.',fontsize=10)
    fig.text(.07,.072,'Raw source-held mean-C MAE remains 7.71 points (K3) / 7.42 points (K4). Categories do not change the fitted model.',fontsize=10)
    fig.text(.07,.039,'K3: fold-specific heads/R1. K4: fixed reference/R10. 64 observation draws are not extra neural repetitions. No new fit or uncertainty bands.',fontsize=9)
    save(fig,'best_confidence_numeric_3_5_levels')
    for levels in CUTS:
        fig,axes=plt.subplots(2,levels,figsize=(5*levels,7.5));fig.subplots_adjust(left=.055,right=.985,top=.80,bottom=.18,wspace=.25,hspace=.4)
        for ri,task in enumerate(('3class','4class')):
          for cat in range(levels):
            ax=axes[ri,cat]
            for side,color,marker,line in [('human',HUMAN,'o','-'),('model',MODEL,'s','--')]:
                x,y=aggregate(records[task],side+'_probability',levels,cat);ax.plot(x,y*100,color=color,marker=marker,ls=line,lw=2)
            ax.set(title=task[0]+' choices | '+NAMES[levels][cat],xlabel='Noise (%)',ylabel='Reported-category probability (%)',ylim=(0,100),xticks=x);ax.grid(alpha=.15)
        fig.suptitle(f'Fixed {levels}-level confidence | distributions of the same original reports',fontsize=17,y=.96)
        fig.legend(legend,['Human','Model'],loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
        fig.text(.055,.075,'Class-balanced pooled source-held views. Human actual reports; model frozen observation-quadrature distribution conditional on unique neural decisions.',fontsize=10)
        fig.text(.055,.039,'Cutpoints fixed independently of outcomes. This is a display quantization, not a learned ordinal observer; coarsening can hide discrepancies.',fontsize=10)
        save(fig,f'best_confidence_{levels}_category_probabilities')
        for task,rows in records.items():
            classes=[x['class_name'] for x in rows if x['noise_level']==min(r['noise_level'] for r in rows)]
            fig,axes=plt.subplots(len(classes),levels,figsize=(4.2*levels,2.6*len(classes)+1.7));fig.subplots_adjust(left=.07,right=.985,top=.87,bottom=.12,wspace=.27,hspace=.5)
            for ri,cls in enumerate(classes):
              for cat in range(levels):
                ax=axes[ri,cat];part=[x for x in rows if x['class_name']==cls]
                for side,color,marker,line in [('human',HUMAN,'o','-'),('model',MODEL,'s','--')]:
                    x,y=aggregate(part,side+'_probability',levels,cat);ax.plot(x,y*100,color=color,marker=marker,ls=line,lw=1.8)
                ax.set(title=cls.capitalize()+' | '+NAMES[levels][cat],xlabel='Noise (%)',ylabel='Category probability (%)',ylim=(0,100),xticks=x);ax.grid(alpha=.16)
            fig.suptitle(task[0]+f' choices | {levels}-level confidence by stimulus class',fontsize=17,y=.97)
            fig.legend(legend,['Human','Model'],loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False)
            fig.text(.07,.045,'Same frozen source-held best pipeline; fixed quantization before averaging. Unique-choice reports only; no new fitting or model selection.',fontsize=10)
            save(fig,f'{task}_confidence_{levels}_levels_by_class')
    return files


def run(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every display attempt')
    cpu,tick=time.process_time(),time.monotonic();data,proofs=load_best();output.mkdir(parents=True);records={};metrics={};summary={}
    for task,r in data.items():
        rows,m,draws,weights,valid=summarize(task,r);records[task]=rows;metrics[task]=m
        path=output/(task+'_frozen_model_reports.npz')
        np.savez_compressed(path,confidence_draws=draws,path_weights=weights,source_ids=np.array([x['row']['source_id'] for x in valid]),
            noise=np.array([x['row']['noise_level'] for x in valid]),labels=np.array([x['row']['label'] for x in valid]),fold=np.array([x['fold'] for x in valid]))
        summary[task]=dict(human_observations=len(r['human']),subjects=20,native_paths=len(r['native_all']),valid_native_reports=len(valid),
            original_best_metrics=r['original_best_metrics'],original_fold_numeric_replays=r['checks'],model_sources=r['model_sources'],
            actual_native_repeats_per_image_per_head=r['actual_native_repeats_per_image_per_head'])
    categories=[];numeric=[]
    for task,rows in records.items():
      for row in rows:
        numeric.append({k:v for k,v in row.items() if k!='ordinal'})
        for levels in CUTS:
          edges=np.r_[0.,CUTS[levels],100.]
          for cat in range(levels):
            v=row['ordinal'][str(levels)];categories.append(dict(task=task,class_name=row['class_name'],noise_level=row['noise_level'],levels=levels,
                category=cat+1,category_name=NAMES[levels][cat],lower_inclusive=edges[cat],upper=edges[cat+1],upper_inclusive=cat==levels-1,
                human_probability=v['human_probability'][cat],model_probability=v['model_probability'][cat],model_unique_fraction=row['model_unique_fraction']))
    for name,rows in [('confidence_numeric_curves.csv',numeric),('confidence_category_probabilities.csv',categories)]:
        with (output/name).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plotfiles=figures(records,output)
    result=dict(schema='protected_best_fixed_confidence_category_display_v1',status='numeric_replay_verified_figures_pending_visual_QA',
        created_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),inputs=proofs,task_summary=summary,conditions=records,
        ordinal_distribution_metrics=metrics,cuts={str(k):v.tolist() for k,v in CUTS.items()},category_names=NAMES,
        bin_rule='Lower inclusive, upper exclusive;100 belongs to final category; apply to actual reports and64 frozen observer draws before pooling.',
        interpretation='Pure quantization of existing numeric report distributions. Not a learned ordinal model, new fit, individual probability-of-correct calibration or evidence of improved raw-scale behavior.',
        observer_quadrature_points=64,quadrature_is_not_native_repetition=True,raw_human_rows_exported=False,
        human_rows_changed=False,new_fits=0,new_native_paths=0,new_GPU_jobs=0,new_model_selection=False,human_fit_accepted=False,goal_resumed=False,
        source=binding(Path(__file__)),actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
        files={p.name:binding(p) for p in output.iterdir() if p.is_file()})
    (output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(status=result['status'],output=str(output),figures=len(plotfiles)//2,raw_C_MAE={t:d['original_best_metrics']['C_mean_mae'] for t,d in summary.items()})))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.output)
