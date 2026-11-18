"""Post-PASS fixed-half K3 R3 plots, with separate human/native SEM.

Missing independent completion is an ordinary wait: no partial bank is read,
output directory created, fit run or model selected. Use --validate-only to
check readiness without rendering. Native centers reproduce the locked scorer;
SEM uses aligned repeat means and retains cross-class covariance when pooled.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, statistics, sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
WORK=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=WORK/'output/filtered_wang_fit_20261118_01';IND=Path(__file__).resolve().parent
REVIEW=IND/'actual_shared_K3_half_R3_review_02/review.json'
REVIEWER=IND/'review_actual_shared_K3_half_R3_02.py'
REVIEWER_SHA='0ae1caa7eea6863ee5be17ac8246387652d035e91433f0541bfa3ce21b62116f'
CORE=REPO/'tools/plot_filtered_intrinsic_r3.py'
CORE_SHA='08ea65d339cbc4561e73719012fb2a76b56fa462dac476865b56b243b985e1ce'
PLAN_SHA='dc83516adf387fa1c19c65c769f9be82ad03b8d1c45c1a60c57e1df473ef8add'
OFFSET=.59814051609296
STYLES={
    'human':('Human (20 people)','#172c40','o','-'),
    'reference':('Working reference, theta0 (R3)','#89939e','^','--'),
    'candidate':('Half head, same theta0 (R3)','#008b99','s','-'),
    'neutral':('Original neutral reference (R3)','#a8754d','x',':'),
}


def read(path):return json.loads(Path(path).read_bytes())


def pin(path):
    path=Path(path).resolve();body=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(body).hexdigest(),bytes=len(body))


def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256'],('Changed pin',receipt['path'])
    return read(receipt['path'])


def close(a,b):assert math.isclose(a,b,rel_tol=0,abs_tol=1e-12),(a,b)


def sem(values):
    assert len(values)>=2 and all(math.isfinite(x) for x in values)
    return statistics.stdev(values)/math.sqrt(len(values))


def gate(review_path):
    """Do not open the native bank until a complete independent PASS exists."""
    review_path=Path(review_path).resolve()
    assert review_path==REVIEW.resolve(),'This helper is scoped to the one exact registered R3 review'
    if not review_path.is_file():return None
    review=read(review_path)
    assert review['status']=='passed' and review['schema']=='independent_actual_fixed_half_K3_R3_review_v2'
    assert review['reviewer']['sha256']==pin(REVIEWER)['sha256']==REVIEWER_SHA
    assert Path(review['reviewer']['path']).resolve()==REVIEWER.resolve()
    assert review['no_new_fit'] is True and review['no_new_native_run'] is True and review['no_API'] is True
    assert review['accepted'] is False and review['final_identity_locked'] is False
    assert review['actual_repeats_per_image']==3 and review['R0_replay_not_fourth_observation'] is True
    assert review['human_target']['rows']==10785 and review['human_target']['people']==20 and review['human_target']['images']==540
    assert review['DT_slope']==1. and review['DT_offset_s']==OFFSET
    assert review['both_references_stream_and_source_authenticated'] is True
    assert review['all_inventory_files_rehashed'] is True and review['native_proof_counts']==dict(DATA=162,control=12)
    checked(review['completion_record']);checked(review['qualification'])
    assert review['plan_provenance']['paired_plan']['sha256']==PLAN_SHA
    plan=checked(review['plan_provenance']['paired_plan'])
    seeds=[r['seed'] for r in plan['repeats'][:3]]
    assert [r['repeat'] for r in plan['repeats'][:3]]==[0,1,2]
    assert len(set(seeds))==3 and seeds[0]==2026110201 and all(type(x) is int and 0<x<2**32 for x in seeds)
    assert review['registered_master_seeds']==seeds
    return review


def collect(review_path,include_neutral=False):
    review=gate(review_path)
    if review is None:return None
    assert pin(CORE)['sha256']==CORE_SHA
    bank=checked(review['verified_bank']);target=checked(bank['target']);qual=checked(review['qualification'])
    assert bank['schema']=='shared_K3_connector_verified_native_R3_bank_v1' and bank['status']=='independently_verified_native_bank'
    assert bank['accepted'] is False and bank['task']=='3class' and target['images']==540 and target['observations']==10785
    assert qual['verified_native_bank']==review['verified_bank']
    sys.path.insert(0,str(REPO));spec=importlib.util.spec_from_file_location('_fixed_half_R3_plot_core',CORE)
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    sources={};human,maximum=core.human_cells(target,sources)
    records={r['role']:r for r in bank['records']};assert set(records)=={'reference','candidate'}
    audited={r['role']:r for r in review['records']};assert set(audited)==set(records)
    plan=checked(review['plan_provenance']['paired_plan']);seeds=[r['seed'] for r in plan['repeats'][:3]]
    expected={(rep,item['index']):(plan['repeats'][rep]['seed'],slot) for rep in (0,1,2)
        for batch in plan['repeats'][rep]['batches']
        for slot,item in enumerate(batch['items'] if isinstance(batch,dict) else batch) if item is not None}
    assert len(expected)==1620
    clock=dict(DT_slope=1.,DT_offset_s=OFFSET);arms=[];streams=[]
    for role in ('reference','candidate'):
        r=records[role];assert r['repeat_ids']==[0,1,2]
        checked(r['native_validation']);rows=checked(r['endpoints']);score=checked(r['score'])
        assert len(rows)==1620 and {x['native_seed'] for x in rows}==set(seeds)
        stream={(x['repeat'],x['index']):(x['native_seed'],x['slot']) for x in rows}
        assert len(stream)==1620 and stream==expected;streams.append(stream)
        close(score['objective']['J'],audited[role]['J'])
        for name,value in audited[role]['metrics'].items():close(value,score['metrics'][name])
        cells,delta=core.native_cells(target,clock,rows,score);maximum=max(maximum,delta)
        arms.append(dict(role=role,cells=cells,J=score['objective']['J'],metrics=score['metrics'],parameters=r['intrinsic_parameters']))
    assert streams[0]==streams[1] and arms[0]['parameters']==arms[1]['parameters']
    if include_neutral:
        provenance=bank['archived_reference_provenance']['original_neutral'];rows=checked(provenance['endpoints'])
        assert {(x['repeat'],x['index']):(x['native_seed'],x['slot']) for x in rows}==streams[0]
        score=checked(bank['archived_original_neutral_R3_score'])
        reference=review['dual_reference']['original_neutral_reference']['aggregate_reference']
        close(score['objective']['J'],reference['J'])
        for name,value in reference['metrics'].items():close(value,score['metrics'][name])
        cells,delta=core.native_cells(target,clock,rows,score);maximum=max(maximum,delta)
        arms.append(dict(role='neutral',cells=cells,J=score['objective']['J'],metrics=score['metrics'],parameters=arms[0]['parameters']))
    manifest=checked(bank['input_manifest']);identity=manifest['identity']
    assert identity['geometry']['total_neurons']==3000 and identity['native_protocol']['stimulus_duration_ms']==500.
    assert identity['native_protocol']['threshold_hz']==25. and identity['DT_offset_s']==OFFSET and identity['DT_slope']==1.
    working=review['dual_reference']['paired_working_reference'];neutral=review['dual_reference']['original_neutral_reference']
    tie=neutral['paired_guards']['tie_fraction']
    guard_note=('Working-reference gain stable; original-neutral tie uncertainty unresolved.'
        if working['bridge_stage_qualified'] and not neutral['bridge_stage_qualified'] and tie['mean']+tie['SEM']>1e-12
        else 'Full dual-reference qualification: '+str(review['bridge_dual_reference_qualified'])+'. Final R10 remains required.')
    return dict(task='3class',images=540,observations=10785,classes=target['classes'],noise_levels=target['noise_levels'],
        human=human,native=arms,DT_offset_s=OFFSET,DT_slope=1.,total_neurons=3000,stimulus_ms=500.,threshold_hz=25.,
        maximum_score_absolute_difference=maximum,independent_review=pin(review_path),bank=review['verified_bank'],
        qualification=review['qualification'],target=bank['target'],human_dataset=target['input_pins']['dataset'],
        accuracy_margin=target['margins']['accuracy'],DT_margin_s=target['margins']['DT'],
        bridge_dual_reference_qualified=review['bridge_dual_reference_qualified'],
        working_reference_qualified=working['bridge_stage_qualified'],original_neutral_reference_qualified=neutral['bridge_stage_qualified'],
        original_neutral_tie_mean=tie['mean'],original_neutral_tie_SEM=tie['SEM'],guard_annotation=guard_note,
        registered_master_seeds=seeds,plan_provenance=review['plan_provenance'],
        both_HH_components_within_bounds=review['both_HH_components_within_bounds'],
        no_fit=True,no_native_run=True,no_API=True,confidence_evaluated=False,accepted=False,final_identity_locked=False)


def aligned_summary(cells,endpoint,noise,label,*,human):
    part=[c[endpoint] for c in cells if c['noise_level']==noise and (label is None or c['label']==label)]
    assert len(part)==(3 if label is None else 1)
    field='person_means' if human else 'repeat_means'
    draws=[statistics.fmean(values) for values in zip(*(c[field] for c in part),strict=True)]
    assert len(draws)==(20 if human else 3)
    return dict(mean=statistics.fmean(c['mean'] for c in part),SEM=sem(draws),draws=draws,n=len(draws),
        mean_of_draw_means=statistics.fmean(draws))


def summaries(data):
    points,paired=[],[]
    arms=[dict(role='human',cells=data['human']),*data['native']]
    for pooled in (False,True):
        for label in ([None] if pooled else range(3)):
            for noise in data['noise_levels']:
                for endpoint,factor,unit in (('accuracy',100.,'percentage_points'),('DT',1000.,'milliseconds')):
                    by_arm={}
                    for arm in arms:
                        role=arm['role'];value=aligned_summary(arm['cells'],endpoint,noise,label,human=role=='human');by_arm[role]=value
                        points.append(dict(level='pooled_equal_class' if pooled else 'class',true_class='pooled' if pooled else data['classes'][label],
                            noise_level=noise,endpoint=endpoint,arm=role,mean=factor*value['mean'],SEM=factor*value['SEM'],unit=unit,
                            n=value['n'],uncertainty_unit='participant' if role=='human' else 'masterseed',mean_of_draw_means=factor*value['mean_of_draw_means'],
                            draw_means=json.dumps([factor*x for x in value['draws']])))
                    ref,half=by_arm['reference'],by_arm['candidate']
                    differences=[b-a for a,b in zip(ref['draws'],half['draws'],strict=True)]
                    paired.append(dict(level='pooled_equal_class' if pooled else 'class',true_class='pooled' if pooled else data['classes'][label],
                        noise_level=noise,endpoint=endpoint,unit=unit,aggregate_half_minus_working=factor*(half['mean']-ref['mean']),
                        mean_paired_repeat_difference=factor*statistics.fmean(differences),paired_repeat_SEM=factor*sem(differences),
                        repeat_ids='[0,1,2]',paired_differences=json.dumps([factor*x for x in differences])))
    return points,paired


def render(data,output):
    os.environ['MPLCONFIGDIR']=str(output/'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    arms=[dict(role='human',cells=data['human']),*data['native']]
    for pooled in (True,False):
        fig,axes=plt.subplots(1 if pooled else 3,2,figsize=(13,7.5) if pooled else (13,11.2),squeeze=False,sharex=True,sharey='col')
        fig.subplots_adjust(left=.09,right=.98,top=.77 if pooled else .82,bottom=.27 if pooled else .17,hspace=.38,wspace=.24)
        title='3-choice task | fixed shared half-head, full native Wang R3'
        if data.get('synthetic_layout_test'):title='SYNTHETIC LAYOUT TEST | no research results'
        fig.suptitle(title,fontsize=17,fontweight='bold',y=.985)
        fig.text(.53,.941 if pooled else .949,'540 images per arm Ã— 3 master seeds Â· 20 people Â· selected DT3+C1 data',ha='center')
        ref,half=data['native'][:2]
        fig.text(.53,.899 if pooled else .918,
            f"Accuracy MAE: {100*ref['metrics']['accuracy_mae']:.2f} â†’ {100*half['metrics']['accuracy_mae']:.2f} pp | HH limit {100*data['accuracy_margin']:.2f} pp",ha='center')
        fig.text(.53,.878 if pooled else .899,data.get('guard_annotation',''),ha='center',fontsize=8.8,color='#96421f')
        handles=[]
        for row,label in enumerate([None] if pooled else range(3)):
            for col,endpoint in enumerate(('accuracy','DT')):
                ax=axes[row,col]
                for arm in arms:
                    role=arm['role'];title,color,marker,line=STYLES[role]
                    values=[aligned_summary(arm['cells'],endpoint,n,label,human=role=='human') for n in data['noise_levels']]
                    factor=100. if endpoint=='accuracy' else 1.
                    artist=ax.errorbar([100*n for n in data['noise_levels']],[factor*v['mean'] for v in values],
                        yerr=[factor*v['SEM'] for v in values],color=color,marker=marker,linestyle=line,lw=1.9,ms=5,capsize=3,elinewidth=1.05,label=title)
                    if row==0 and col==0:handles.append(artist)
                ax.set_title(('Pooled (equal class weights)' if pooled else data['classes'][label].capitalize())+' Â· '+('choice accuracy' if endpoint=='accuracy' else 'mean DT'))
                ax.set_ylabel('Correct responses (%)' if endpoint=='accuracy' else 'Reported DT (s)')
                ax.set_xticks([100*n for n in data['noise_levels']]);ax.grid(alpha=.24)
                if endpoint=='accuracy':ax.set_ylim(0,100);ax.axhline(100/3,color='#aab0b8',ls=':',lw=1)
                if pooled or row==2:ax.set_xlabel('Gray-pixel noise (%)')
        top=max(1.,math.ceil(10*max(c['DT']['mean']+c['DT']['SEM'] for a in arms for c in a['cells']))/10)
        for row in axes:row[1].set_ylim(0,top)
        fig.legend(handles,[STYLES[a['role']][0] for a in arms],loc='upper center',bbox_to_anchor=(.53,.86 if pooled else .89),ncol=2,frameon=False,fontsize=9)
        bottom=.185 if pooled else .112
        lines=[
            'Bars: human between-person SEM (20 people); native descriptive SEM across 3 registered master seeds, shown separately.',
            '3000 total neurons Â· sensory input 500 ms Â· strict first >25 Hz Â· fixed DT = neural latency + 598.14 ms, slope 1.',
            'Ties/timeouts remain accuracy errors. DT uses unique decisions; centers pool those decisions within each condition.',
            'Same-cohort adaptive descriptive reconstruction; not an accepted final R10 model. No new fit, selection or confidence estimate.'
        ]
        for i,line in enumerate(lines):fig.text(.09,bottom-i*(.033 if pooled else .025),line,fontsize=8.5,color='#4b5868' if i<3 else '#96421f')
        name='K3_half_R3_'+('pooled' if pooled else 'by_class')
        for ext in ('png','svg'):fig.savefig(output/(name+'.'+ext),dpi=170,facecolor='white')
        plt.close(fig)


def write_csv(path,values):
    with path.open('x',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--review',type=Path,default=REVIEW)
    p.add_argument('--output',type=Path,default=OUT/'K3_half_R3_figures_02');p.add_argument('--include-neutral',action='store_true')
    p.add_argument('--validate-only',action='store_true');args=p.parse_args()
    review=gate(args.review)
    if review is None:
        print(json.dumps(dict(status='await_independent_R3_PASS',native_bank_read=False,outputs_created=False,fit=False,accepted=False)));return
    if args.validate_only:
        checked(review['verified_bank'])
        print(json.dumps(dict(status='independent_review_ready_no_render',review=pin(args.review),native_bank=review['verified_bank'],accepted=False)));return
    assert not args.output.exists(),'Use a fresh immutable output directory'
    sys.path.insert(0,str(REPO))
    from tools.monitor_intrinsic_filtered_wang import numerical_slot
    from tools.kaggle_parallel_vision import state_lock
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):
        data=collect(args.review,args.include_neutral);points,paired=summaries(data)
        args.output.mkdir(parents=True,exist_ok=False)
        (args.output/'plot_data_private.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
        write_csv(args.output/'condition_and_pooled_points_private.csv',points);write_csv(args.output/'paired_native_changes.csv',paired)
        render(data,args.output)
        caption='\n\n'.join([
            'Same frozen circuit theta0 for both arms. The intervention is the fixed shared half-amplitude connector W0 + 0.5 a bT before ReLU, with existing contrast and exactly one class-scaling application.',
            f"Independent dual-reference guard qualification: {data['bridge_dual_reference_qualified']}. Both HH components within bounds: {data['both_HH_components_within_bounds']}. Neither label means final R10 acceptance.",
            data['guard_annotation']+f" Neutral tie delta mean={data['original_neutral_tie_mean']:.12g}, SEM={data['original_neutral_tie_SEM']:.12g}; a positive mean+SEM remains unresolved and blocks dual-reference qualification.",
            'Human pooled SEM averages classes within each aligned participant before SD/sqrt(20). Native pooled SEM averages aligned class means within each of the three master seeds before SD/sqrt(3). Paired change SEM uses matched candidate-reference differences.',
            'Native DT condition centers reproduce the scorer by pooling unique decisions; the center can differ from the arithmetic mean of repeat means when omissions differ. SEM remains the descriptive variability across the three repeat means.',
            'The independent review is a technical/scientific reconstruction check, not a positive fit result. Same-cohort adaptive reconstruction; no independent population test. Three distinct master seeds do not empirically establish IID. Actual final R10, zero-DATA controls and postlock C1 confidence remain separate requirements.',
            'Private plot data and human per-participant summaries stay local; figures and aggregate method/provenance may be versioned.'])+'\n'
        (args.output/'caption_and_scope.txt').write_text(caption,encoding='utf8')
        manifest=dict(schema='independently_reviewed_fixed_half_K3_R3_figures_v1',created_at=datetime.now(timezone.utc).isoformat(),source=pin(__file__),
            numeric_plot_core=pin(CORE),independent_review=pin(args.review),bank=data['bank'],qualification=data['qualification'],
            all540images_three_actual_masterseeds=True,separate_human_and_native_SEM=True,pooled_SEM_preserves_class_covariance=True,
            paired_difference_SEM=True,optional_neutral_included=args.include_neutral,maximum_score_absolute_difference=data['maximum_score_absolute_difference'],
            files=[pin(x) for x in args.output.iterdir() if x.is_file()],no_fit=True,no_native_run=True,no_API=True,confidence_evaluated=False,accepted=False)
        with (args.output/'manifest.json').open('x',encoding='utf8') as stream:json.dump(manifest,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(output=str(args.output),figures=4,manifest=pin(args.output/'manifest.json'),accepted=False)))


if __name__=='__main__':main()
