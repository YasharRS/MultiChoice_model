"""Locked one-fold held comparison after independent ordinal TRAIN verification.

No fit or model selection occurs. Ordinal3 stays primary, ordinal5 secondary.
This single original source fold must never be spliced into a five-fold best-fit
display and presented as a newly validated global model.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit
from behavioral.pilot.observation import balanced_weights,make_native,quadrature
from behavioral.research.pooled_observation import endpoint_valid,make_target,predict_means
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.case_locked_readout import require_row_policy
from behavioral.research import ordinal_confidence as ordinal
from tools.kaggle_parallel_vision import write_json,state_lock
from tools.fit_incumbent_ordinal_transfer import source_closure

WORK=ROOT.parent/'work'
BASE=WORK/'pooled_human_fit_20261105_v32'
TRAIN=BASE/'incumbent_ordinal_transfer_01/TRAIN_ledger.json'
PROOF=BASE/'incumbent_ordinal_transfer_TRAIN_review_01/TRAIN_verification.json'
REG=ROOT/'research/INCUMBENT_ORDINAL_HELD_COMPARISON_20261105_v32.json'
OUTPUT=BASE/'incumbent_ordinal_transfer_held_01'
PROOF_SHA='07099b1b5f890268ba9b291952c8f308fed9ac75e2cc5beaf5874a2bacd70e34'
HEAD='03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'
NAMES={3:['Low','Medium','High'],5:['Very low','Low','Medium','High','Very high']}
COLORS={'human':'#24364b','original_numeric':'#989fa9','ordinal3':'#008c95','ordinal5':'#cf8b22','noimage':'#8b66b4'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Registered artifact changed: '+spec['path'])
    return read(spec['path'])


def verified_TRAIN(proof,ledger,registration):
    if (proof['status']!='verified' or proof['producer']!=bind(TRAIN)
            or proof['registration']!=ledger['registration']
            or proof['original_held_outcomes_read'] or proof['held_scoring_performed']
            or proof['inner_selection']['winner']!='ordinal3'
            or proof['original_TRAIN_signature']!=ledger['training_signature']
            or registration['primary']!='ordinal3' or registration['secondary']!=['ordinal5']
            or any(proof['models'][name]['status']!='verified' for name in ('ordinal3','ordinal5'))):
        raise ValueError('Independent TRAIN seal and fixed family roles required before held access')


def register():
    if REG.exists():raise FileExistsError('Preserve prospective held-scoring registration')
    if sha(PROOF)!=PROOF_SHA:raise ValueError('Wrong independently sealed TRAIN proof')
    ledger=read(TRAIN);trainreg=bound(ledger['registration']);proof=read(PROOF)
    verified_TRAIN(proof,ledger,trainreg)
    for entry in ledger['models'].values():bound(entry['model'])
    # Hash-only until new held-scoring registration is frozen.
    if bind(ledger['original_numeric_observer']['path'])!=ledger['original_numeric_observer']:
        raise ValueError('Original protected observer changed')
    protocol=bound(trainreg['protocol']);fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    reg=dict(schema='prospective_locked_K4_source0_ordinal_held_comparison_v32',status='registered_after_TRAIN_proof_before_held_scoring',
        recorded_at=datetime.now(timezone.utc).isoformat(),task='4class',context='source_0',
        TRAIN_ledger=bind(TRAIN),TRAIN_verification=bind(PROOF),TRAIN_registration=ledger['registration'],
        models={n:v['model'] for n,v in ledger['models'].items()},primary='ordinal3',secondary=['ordinal5'],
        original_numeric_observer=ledger['original_numeric_observer'],noimage_TRAIN=ledger['noimage_model'],
        protocol=trainreg['protocol'],endpoint=trainreg['endpoint'],native_bank=trainreg['reference_native_bank'],
        expected_held_rows=3200,expected_held_subjects=20,expected_held_sources=32,expected_held_images=160,expected_actual_R10_paths=1600,
        held_scope='Only original4class/source0 validation sources; task/source metadata filtered before human outcomes. One fold and new source images in same adaptively studied cohort, not all five folds or new population.',
        original_human_human_C_margin=fold['norms']['C'],primary_metric='Arithmetic mean-C MAE in original0--100 points over20 class/noise conditions; original TRAIN human-human margin unchanged.',
        ordinal_metrics='Actual ordinal3 probabilities vs3-bin human reports; ordinal5 vs5-bin human reports. Numeric reference categorizes each of64 frozen observation draws before pooling. Same fixed equal-width bins; never bin pooled means. RPS/TV only compared within same resolution.',
        bins={'3':[100./3.,200./3.],'5':[20.,40.,60.,80.]},bin_convention='Lower-inclusive/upper-exclusive;100 belongs to final category.',
        noimage='Use independently verified same-ownTRAIN noise-only raw C means; categorical probabilities are balanced ownTRAIN report frequencies by noise, not class or image.',
        missing='Confidence conditional on actual unique native choices only; report omissions and group coverage, never manufacture confidence/decision for ties or timeouts.',
        locked='Ordinal3 is primary regardless of held results; ordinal5 is secondary. No held model selection, no global best promotion. Choices, DT/RT, original model and main6DGP objective unchanged.',
        source_sha256=source_closure(),prior_costs=bind(TRAIN),prior_review_costs=bind(PROOF),output=str(OUTPUT),
        new_fits=0,new_native_paths=0,best_replaced=False,human_fit_accepted=False,goal_complete=False)
    write_json(REG,reg);return reg


def scoped_rows(path,allowed,expected,task='4class'):
    rows=[]
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        for source in csv.DictReader(stream):
            if source['task']!=task or source['source_id'] not in allowed:continue
            row=dict(source)
            for name in ('decision_time_s','reaction_time_s','confidence_0_100','noise_level'):
                row[name]=float(row[name]) if row[name] else float('nan')
            for name in ('true_label_vision','choice_vision'):row[name]=int(row[name]) if row[name] else -1
            for name in ('valid_choice','valid_DT','valid_RT','valid_C'):
                if row[name] not in ('True','False'):raise ValueError('Original endpoint masks required')
                row[name]=row[name]=='True'
            rows.append(row)
    if len(rows)!=expected or len({r['subject_id'] for r in rows})!=20 or {r['source_id'] for r in rows}!=set(allowed):
        raise ValueError('Original scoped source/subject/row coverage differs')
    return rows


def bin_distribution(values,weights,levels):
    values=np.asarray(values,float).ravel();weights=np.asarray(weights,float).ravel()
    if len(values)!=len(weights) or not len(values) or not np.isfinite(weights).all() or np.any(weights<0) or weights.sum()<=0:
        raise ValueError('Aligned actual report values/positive weights required')
    counts=np.bincount(ordinal.bin_index(values,levels),weights=weights,minlength=levels)
    return counts/counts.sum()


def human_probabilities(rows,groups,levels):
    valid=[r for r in rows if endpoint_valid(r,'C')];w=balanced_weights(valid,True);out=[]
    for noise,label in groups:
        ids=[i for i,r in enumerate(valid) if (float(r['noise_level']),int(r['true_label_vision']))==(noise,label)]
        out.append(bin_distribution([valid[i]['confidence_0_100'] for i in ids],w[ids],levels))
    return np.asarray(out)


def noimage_probabilities(train,groups,levels):
    valid=[r for r in train if endpoint_valid(r,'C')];w=balanced_weights(valid,True);out=[]
    for noise,label in groups:
        ids=[i for i,r in enumerate(valid) if float(r['noise_level'])==noise]
        out.append(bin_distribution([valid[i]['confidence_0_100'] for i in ids],w[ids],levels))
    return np.asarray(out)


def numeric_probabilities(native,theta,levels):
    draws=100*expit(theta[4]+theta[5]*native.log_gap[:,None]+theta[6]*quadrature(0)[None,:,2])
    rows=[native.rows[i] for i in native.valid_indices];w=native.weights[native.valid_indices];out=[]
    for group in native.groups:
        ids=[i for i,r in enumerate(rows) if (float(r['noise_level']),int(r['label']))==group]
        out.append(bin_distribution(draws[ids],np.repeat(w[ids]/64,64),levels))
    return np.asarray(out)


def categorical_metrics(human,predicted):
    human,predicted=np.asarray(human,float),np.asarray(predicted,float)
    if human.shape!=predicted.shape or np.any(predicted<0) or not np.isfinite(predicted).all():raise ValueError('Aligned finite category probabilities required')
    np.testing.assert_allclose(predicted.sum(1),1,rtol=0,atol=1e-10)
    return dict(RPS=ordinal.ranked_score(human,predicted),mean_total_variation=float(np.mean(.5*np.abs(human-predicted).sum(1))))


def load_native(endpoint,allowed,policy):
    paths=[];seen=set();physical=set()
    with Path(endpoint).open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['source_id'] not in allowed:continue
            p=row['physical_native_path'];s=row['setting'];key=(row['index'],row['repeat'])
            actual=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
            require_row_policy(row,policy)
            if (row['task']!='4class' or row['split']!='test_noisy' or row['repeat'] not in range(10)
                    or key in seen or actual in physical or p['version']!=1 or p['seed']!=2026110201
                    or row['native_seed']!=p['seed'] or row['slot']!=p['slot'] or row['batch']!=p['batch']
                    or s['mapping_sha256']!=HEAD or (s['gain'],s['contrast'],s['window_ms'])!=(8.,1.,1000.)):
                raise ValueError('Exact protected native path/head/readout/stream identity changed')
            paths.append(row);seen.add(key);physical.add(actual)
    images={r['index'] for r in paths}
    if len(paths)!=1600 or len(images)!=160 or seen!={(i,r) for i in images for r in range(10)} or {r['source_id'] for r in paths}!=set(allowed):
        raise ValueError('Full32heldsources/160images/actualR10 required')
    return paths


def figures(records,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    families=('original_numeric','ordinal3','ordinal5','noimage');labels={'original_numeric':'Frozen numeric reference','ordinal3':'Learned 3-level (primary)','ordinal5':'Learned 5-level (secondary)','noimage':'TRAIN noise-only control'}
    files=[]
    def save(fig,name):
        for ext in ('png','svg'):
            p=output/(name+'.'+ext);fig.savefig(p,dpi=180,facecolor='white');files.append(bind(p))
        plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(16,12));fig.subplots_adjust(left=.07,right=.985,top=.83,bottom=.12,wspace=.25,hspace=.48)
    for label,cls in enumerate(('Car','Cow','Cup','Pear')):
        rr=[r for r in records if r['label']==label];x=np.array([r['noise_level'] for r in rr])*100
        for col,levels in enumerate((None,3,5)):
            ax=axes[label,col]
            h=np.array([r['human_raw_mean'] if levels is None else np.array(r['categories'][str(levels)]['human'])@np.arange(1,levels+1) for r in rr])
            ax.plot(x,h,color=COLORS['human'],marker='o',lw=2,label='Human')
            shown=families if levels is None else ('original_numeric','ordinal'+str(levels),'noimage')
            for family in shown:
                y=np.array([r['raw_means'][family] if levels is None else np.array(r['categories'][str(levels)][family])@np.arange(1,levels+1) for r in rr])
                ax.plot(x,y,color=COLORS[family],marker='s' if family.startswith('ordinal') else None,ls='--' if family!='noimage' else ':',lw=1.8,label=labels[family])
            ax.set(title=cls+' | '+('Original numeric means' if levels is None else f'{levels}-level report expectation'),xlabel='Gray-pixel noise (%)',xticks=x)
            if levels is None:ax.set(ylim=(0,100),ylabel='Confidence (0--100)')
            else:ax.set(ylim=(.8,levels+.2),yticks=np.arange(1,levels+1),yticklabels=NAMES[levels],ylabel='Expected reported category')
            ax.grid(alpha=.15)
    handles=[Line2D([],[],color=COLORS['human'],marker='o',lw=2)]+[Line2D([],[],color=COLORS[f],ls=':',lw=2) for f in families]
    fig.suptitle('Protected four-choice model | locked learned confidence transfer',fontsize=18,y=.97)
    fig.legend(handles,['Human']+[labels[f] for f in families],loc='upper center',bbox_to_anchor=(.5,.935),ncol=3,frameon=False)
    fig.text(.07,.065,'One original held-source fold only: 32 source images / 160 noisy images / 20 people / 3,200 human reports; actual native R10.',fontsize=10)
    fig.text(.07,.038,'Ordinal3 selected using inner TRAIN only; ordinal5 prespecified secondary. No held selection, new simulation, change to choices/time or global best promotion.',fontsize=9)
    fig.text(.07,.017,'Original0--100 mean error remains primary. Category probabilities come from reports/distributions before pooling; 64 observer draws are not native repeats.',fontsize=9)
    save(fig,'K4_source0_locked_confidence_by_class')
    fig,axes=plt.subplots(2,5,figsize=(20,7));fig.subplots_adjust(left=.05,right=.99,top=.79,bottom=.18,wspace=.3,hspace=.4)
    for row,levels in enumerate((3,5)):
        noises=sorted({r['noise_level'] for r in records})
        for cat in range(5):
            ax=axes[row,cat]
            if cat>=levels:ax.axis('off');continue
            for family in ('human','original_numeric','ordinal'+str(levels),'noimage'):
                y=[100*np.mean([r['categories'][str(levels)][family][cat] for r in records if r['noise_level']==noise]) for noise in noises]
                ax.plot(np.array(noises)*100,y,color=COLORS[family],lw=1.8,marker='o' if family=='human' else None,ls='-' if family=='human' else '--')
            ax.set(title=f'{levels} levels | '+NAMES[levels][cat],xlabel='Noise (%)',ylabel='Report probability (%)',ylim=(0,100),xticks=np.array(noises)*100);ax.grid(alpha=.15)
    fig.suptitle('Actual confidence category distributions | same locked held-source comparison',fontsize=17,y=.97)
    fig.legend(handles,['Human']+[labels[f] for f in families],loc='upper center',bbox_to_anchor=(.5,.925),ncol=3,frameon=False)
    fig.text(.05,.085,'Equal class weights; same human original reports. Numeric reference uses frozen report draws; each learned ordinal family uses its own natural3/5 probabilities.',fontsize=10)
    fig.text(.05,.045,'Noise-only distributions and raw confidence means use TRAIN outcomes only. This single-fold result is not a newly accepted all-fold fit.',fontsize=10)
    save(fig,'K4_source0_confidence_category_distributions')
    return files


def run(output):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every held comparison; no duplicate scoring')
    cpu,tick=time.process_time(),time.monotonic();reg=read(REG)
    if output!=Path(reg['output']).resolve() or reg['primary']!='ordinal3' or reg['secondary']!=['ordinal5']:
        raise ValueError('Locked output/family roles required')
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered scorer source changed: '+name)
    proof=bound(reg['TRAIN_verification']);ledger=bound(reg['TRAIN_ledger']);trainreg=bound(reg['TRAIN_registration'])
    if reg['TRAIN_verification']['sha256']!=PROOF_SHA:raise ValueError('Wrong independent TRAIN seal')
    verified_TRAIN(proof,ledger,trainreg)
    models={name:bound(spec) for name,spec in reg['models'].items()};noimage=bound(reg['noimage_TRAIN'])
    original=bound(reg['original_numeric_observer'])
    if original['status']!='converged' or original['calibration']['status']!='converged':raise ValueError('Original numeric observer invalid')
    protocol=bound(reg['protocol']);bank=bound(reg['native_bank']);oldreg=bound(trainreg['old_registration'])
    if bank['status']!='verified' or bind(reg['endpoint']['path'])!=reg['endpoint']:raise ValueError('Verified native endpoint required')
    data=protocol['dataset']
    if sha(data['trials_path'])!=data['trials_sha256']:raise ValueError('All original human rows changed')
    fold=next(f for f in protocol['tasks']['4class']['folds']['source'] if f['fold']==0)
    allowed=set(fold['validation_ids'])
    if len(allowed)!=32 or allowed&set(fold['train_ids']):raise ValueError('Original source split changed')
    train=scoped_rows(data['trials_path'],set(fold['train_ids']),11200)
    if training_signature(train)!=trainreg['original_TRAIN_signature']:raise ValueError('Original TRAIN signature changed')
    # The independently frozen TRAIN proof is checked above before any held read.
    human=scoped_rows(data['trials_path'],allowed,3200);paths=load_native(reg['endpoint']['path'],allowed,oldreg['native_policy'])
    target,native=make_target(human,4,norms=fold['norms']),make_native(paths,4)
    if target.groups!=native.groups or len(target.groups)!=20:raise ValueError('Original held class/noise alignment differs')
    valid=original['calibration'];numeric=predict_means(native,valid['theta'],valid['confidence'])['C']
    np.testing.assert_allclose(np.mean(abs(numeric-target.means['C'])),original['validation']['C_mean_mae'],rtol=0,atol=1e-9)
    raw={'original_numeric':numeric,'noimage':np.array([noimage['model'][str(g[0])]['C'] for g in target.groups])}
    probabilities={};catmetrics={}
    for levels in (3,5):
        family='ordinal'+str(levels);pred,means=ordinal.prediction(native,models[family]);raw[family]=means
        probs={'human':human_probabilities(human,target.groups,levels),'original_numeric':numeric_probabilities(native,np.asarray(valid['theta']),levels),family:pred,'noimage':noimage_probabilities(train,target.groups,levels)}
        probabilities[str(levels)]=probs;catmetrics[str(levels)]={name:categorical_metrics(probs['human'],p) for name,p in probs.items() if name!='human'}
    records=[]
    for i,(noise,label) in enumerate(target.groups):
        selected=[r for r in paths if (float(r['noise_level']),int(r['label']))==(noise,label)]
        records.append(dict(noise_level=noise,label=label,class_name=protocol['tasks']['4class']['classes'][label],
            human_raw_mean=float(target.means['C'][i]),raw_means={n:float(v[i]) for n,v in raw.items()},
            human_valid_C=target.counts['C'][i],native_all_paths=len(selected),native_unique_paths=sum(r['choice']>=0 for r in selected),
            native_unique_fraction=float(native.matrix[i,:4].sum()),categories={l:{n:p[i].tolist() for n,p in probs.items()} for l,probs in probabilities.items()}))
    metrics={name:dict(raw0_100_C_mean_MAE=float(np.mean(abs(value-target.means['C']))),
        original_C_margin=float(fold['norms']['C']),within_original_C_margin=bool(np.mean(abs(value-target.means['C']))<=fold['norms']['C']),
        missing_condition_groups=int(np.sum(~np.isfinite(value)))) for name,value in raw.items()}
    high=max(r['noise_level'] for r in records);diagnostics={}
    for levels in (3,5):
        rr=[r for r in records if r['noise_level']==high];probs=probabilities[str(levels)]
        diagnostics[str(levels)]=dict(noise_level=high,lowest_category=NAMES[levels][0],highest_category=NAMES[levels][-1],
            pooled_low_probability={name:float(np.mean([r['categories'][str(levels)][name][0] for r in rr])) for name in probs},
            pooled_high_probability={name:float(np.mean([r['categories'][str(levels)][name][-1] for r in rr])) for name in probs},
            byclass=[dict(class_name=r['class_name'],low_probability={n:r['categories'][str(levels)][n][0] for n in probs},high_probability={n:r['categories'][str(levels)][n][-1] for n in probs}) for r in rr])
    output.mkdir(parents=True)
    with state_lock(output/'comparison.json'):
        write_json(output/'condition_curves.json',records)
        columns=['class_name','noise_level','human_raw_mean','original_numeric','ordinal3','ordinal5','noimage','native_unique_fraction']
        with (output/'raw_confidence_curves.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            for r in records:writer.writerow({**{n:r[n] for n in ('class_name','noise_level','human_raw_mean','native_unique_fraction')},**r['raw_means']})
        images=figures(records,output)
        result=dict(schema='locked_one_source_fold_K4_ordinal_held_comparison_v32',status='held_comparison_complete_not_best_promotion',
            registration=bind(REG),TRAIN_verification=reg['TRAIN_verification'],locked_primary='ordinal3',prespecified_secondary='ordinal5',
            metrics=metrics,categorical_same_resolution_metrics=catmetrics,highest_noise_diagnostics=diagnostics,
            original_numeric_held_metric_replayed=True,original_HH_C_margin=fold['norms']['C'],
            scope=dict(context='source_0',held_sources=len(allowed),held_images=160,human_rows=len(human),human_subjects=20,
                actual_native_paths=len(paths),native_R=10,unique_native_confidence_paths=len(native.valid_indices),native_omissions_or_ties=len(paths)-len(native.valid_indices),
                held_source_ids=sorted(allowed),held_human_signature=training_signature(human)),
            condition_curves=bind(output/'condition_curves.json'),figures=images,
            new_fits=0,new_native_paths=0,held_model_selection=False,choices_DT_RT_unchanged=True,main6D_GP_objective_unchanged=True,
            prior_costs=reg['prior_costs'],prior_review_costs=reg['prior_review_costs'],actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick,
            limitations='Exactly one original source-held fold of same20people. Adaptive internal comparison, not independent cohort/all5fold result. Ordinal maps are empirical report calibration. No best promotion/fullhumanfit claim.',
            best_replaced=False,human_fit_accepted=False,goal_complete=False)
        write_json(output/'comparison.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--register',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=register() if args.register else run(args.output or OUTPUT)
    print(json.dumps(dict(status=result['status'],metrics=result.get('metrics'),output=str(OUTPUT))))
