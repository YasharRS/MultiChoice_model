"""Combine verified conditional human comparisons and create a portable report."""
from pathlib import Path
import argparse,csv,hashlib,html,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,NOISES


def combine(reports):
    if {r.get('task') for r in reports}!={'3class','4class'} or len(reports)!=2:raise ValueError('Both distinct tasks required')
    tasks={}
    for r in reports:
        if (r['schema']!='verified_nested_coupling_human_review_v1' or r['status']!='verified'
                or r['coverage']['subjects']!=20 or r['coverage']['native_repeats_per_image']!=1
                or r['proof']['outer_scores_reconstructed']!=20 or r['proof']['outer_selections_checked']!=10
                or r['full_human_fit_acceptance_met'] or r['goal_complete']):
            raise ValueError('Independent complete conditional R1 review required')
        a=r['aggregate'];delta=a['selected']['total']/a['reference']['total']-1
        tasks[r['task']]=dict(status='verified',aggregate=a,noise_only_null=r['noise_only_null'],
            relative_total_error_increase=delta,within_human_bounds=r['within_human_bounds'],
            registered_human_bounds=r['registered_human_bounds'],heldout_patterns=r['heldout_patterns'],
            coverage=r['coverage'],selections=r['selections'],promoted=False,review_proof=r['proof'])
    return dict(schema='complete_matched_coupling_human_comparison_v1',status='complete_verified',tasks=tasks,
        goal_complete=False,neural_repetitions_per_image=1,independent_final_test=False,snn_training=False,
        original_recurrent_parameters_fixed=True,decision='Conditional R1 results require review. Do not promote without full-stimulus repeated confirmation and all human-fit requirements.',
        caveats=['Matched30/40-source subset, not the full108/144-source benchmark.',
            'Model and human response denominators include ties/timeouts; behavioral times/confidence exist only for unique model responses.',
            'Nested selected models can differ between folds. No full-data deployment model has been selected from outer-held-out outcomes.',
            'The same20 subjects and previously used stimuli are internally revalidated; this is not an independent final population test.',
            'Three-class robust and four-class historical SNN checkpoints have different training histories.',
            'The registered full-study human bounds are unchanged. R1 sampling is insufficient for final acceptance or precise image probabilities.'])


def error_figures(report,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    colors=dict(human='#1976a3',reference='#c35735',selected='#329071');x=np.array(NOISES)*100
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),layout='constrained')
    for row,correct in enumerate((True,False)):
        for col,key in enumerate(('DT','RT','C')):
            ax=axes[row,col]
            for name in ('human','reference','selected'):
                source=report['curves']['selected' if name=='human' else name]
                values=[next(r for r in source if r['noise_level']==noise and r['correct']==correct)['human' if name=='human' else 'model'][key] for noise in NOISES]
                ax.plot(x,values,'o-' if name=='human' else 's--',color=colors[name],lw=2,label=name)
            ax.set(xticks=x,xlabel='Gray-pixel noise (%)',ylabel='Confidence (0-100)' if key=='C' else key+' (s)',title=('Correct' if correct else 'Error')+' / '+key)
            ax.set_ylim(0,100 if key=='C' else None);ax.grid(alpha=.18)
    axes[0,0].legend();fig.suptitle(report['task']+' | correct and error responses | nested source-held-out R1',fontsize=15)
    fig.supxlabel('20 people; matched10 sources/class; unique model responses only. Missing response groups are gaps, not fabricated times.\nOne native path/image; curves have no neural uncertainty interval and do not establish final acceptance.',fontsize=9)
    for suffix in ('png','svg'):fig.savefig(output/(report['task']+'_correct_error.'+suffix),dpi=175)
    plt.close(fig)


def summarize(study,output):
    study,output=map(Path,(study,output))
    if output.exists():raise FileExistsError('Preserve report versions')
    reports=[read(study/f'review_{task}/comparison.json') for task in ('3class','4class')]
    for r in reports:
        task=r['task'];proof=r['proof']
        if proof['fit_result_sha256']!=sha(study/f'fit_{task}/result.json') or proof['code_sha256']!=sha(ROOT/'tools/review_coupling_humans.py'):
            raise ValueError('Reviewed fit or reconstruction code changed')
        for name,info in r['figures'].items():
            if sha(study/f'review_{task}'/name)!=info['sha256']:raise ValueError('Reviewed figure changed')
    combined=combine(reports);output.mkdir(parents=True)
    combined['sources']={r['task']:dict(path=str((study/f"review_{r['task']}/comparison.json").resolve()),sha256=sha(study/f"review_{r['task']}/comparison.json")) for r in reports}
    combined['code_sha256']=sha(__file__);write(output/'comparison.json',combined)
    with (output/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        fields=('task','model','total','choice_jsd','DT_quantile','RT_quantile','time_quantile','confidence_quantile')
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for task,r in combined['tasks'].items():
            for name,a in r['aggregate'].items():writer.writerow(dict(task=task,model=name,**a))
            writer.writerow(dict(task=task,model='noise_only_null',**r['noise_only_null']))
    for r in reports:error_figures(r,output)
    rows=[]
    for task,r in combined['tasks'].items():
        a=r['aggregate'];rows.append('<tr>'+''.join('<td>'+html.escape(s)+'</td>' for s in [task,
            f"{a['reference']['total']:.4f} → {a['selected']['total']:.4f}",f"{100*r['relative_total_error_increase']:+.2f}%",
            *[f"{a['reference'][key]:.4f} → {a['selected'][key]:.4f}" for key in ('choice_jsd','time_quantile','confidence_quantile')], 'Not promoted'])+'</tr>')
    def svg(path):
        text=Path(path).read_text(encoding='utf-8');return text[text.index('<svg'):]
    blocks=[]
    for r in reports:
        task=r['task'];blocks.append('<section><h2>'+task+'</h2>'+svg(study/f'review_{task}/human_comparison.svg')+svg(study/f'review_{task}/confusion.svg')+svg(output/(task+'_correct_error.svg'))+'</section>')
    three=combined['tasks']['3class']['heldout_patterns'];four=combined['tasks']['4class']
    narrative=(f"For three choices, source-held-out accuracy was {100*three['reference']['accuracy']:.2f}% → {100*three['selected']['accuracy']:.2f}%; "
        f"horse responses {100*three['reference']['response_frequencies'][2]:.2f}% → {100*three['selected']['response_frequencies'][2]:.2f}%; "
        f"cow recall {100*three['reference']['recall'][0]:.1f}% → {100*three['selected']['recall'][0]:.1f}%. ")
    retained=sum(s['id']=='coupling-0__legacy-gate075::parametric' for s in four['selections'] if s['grouping']=='source')
    narrative+=f"Four choices retained the exact original physical/readout/confidence model in {retained}/5 source-held-out folds."
    coverage='; '.join(task+': '+str(r['coverage']['physical_candidates'])+' physical candidates / '+
        str(r['coverage']['readout_views'])+' readout views' for task,r in combined['tasks'].items())
    document='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Matched Vision–Wang human comparison</title>
<style>body{font:16px/1.55 system-ui,sans-serif;background:#f4f6f8;color:#173249;max-width:1200px;margin:auto;padding:30px}h1{line-height:1.2}section,header{background:white;padding:24px;border-radius:12px;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}.warning{background:#fff0d6;padding:16px;border-left:5px solid #c67912}svg{width:100%;height:auto;margin:15px 0}.table{overflow:auto}li{margin:7px 0}</style>
<header><h1>Frozen Vision → full Wang → human behavior</h1><p>Matched connector/input comparison | 2026-10-31 | 20 subjects/problem</p>
<p class="warning"><strong>Human-fit criteria remain unmet.</strong> This is a conditional R1 pilot on 10 sources/class. The complete original R10 reference has a different sampling scope; its headline accuracy is not compared directly here.</p>
<p>The SNN and original recurrent circuit remained fixed (2,000 neurons, 20 independent replicas/batch, 0.1 ms Euler, float64). '''+html.escape(coverage)+'''. Views and 64 observation-integration points are not new neural repetitions.</p>
<p>Five source-grouped and five subject-grouped outer folds; inner threefold TRAIN-only screening and converged confirmation. Baseline observation parameters were refitted on exactly the same subset. Lower errors are better.</p></header>
<section><h2>Validated comparison</h2><div class="table"><table><tr><th>Problem</th><th>Total ref → selected</th><th>Relative Δ</th><th>Choice error</th><th>Time error</th><th>Confidence error</th><th>Decision</th></tr>'''+''.join(rows)+'''</table></div>
<p>'''+html.escape(narrative)+'''</p>
<p>Assess image-specific confidence and chronometric relations in the held-out figures. Histogram matching does not by itself demonstrate human confidence prediction. Neural latency is not the experiment's DT/RT, and RT−DT is not interpreted as physiological nondecision time.</p></section>'''+''.join(blocks)+'<section><h2>Scope and limitations</h2><ul>'+''.join('<li>'+html.escape(s)+'</li>' for s in combined['caveats'])+'</ul></section></html>'
    (output/'report.html').write_text(document,encoding='utf-8');return combined


def archive(study):
    study=Path(study).resolve();path=study/'coupling_human_comparison_20261031.zip'
    if path.exists():raise FileExistsError('Keep delivery archives immutable')
    files=sorted(p for p in study.rglob('*') if p.is_file() and p.suffix not in ('.zip',) and p.name not in ('delivery_manifest.json','delivery_receipt.json'))
    manifest={p.relative_to(study).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
    write(study/'delivery_manifest.json',dict(schema='coupling_human_delivery_v1',files=manifest,goal_complete=False))
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(study).as_posix())
        z.write(study/'delivery_manifest.json','delivery_manifest.json')
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('Delivery CRC failed')
        if any(hashlib.sha256(z.read(name)).hexdigest()!=info['sha256'] for name,info in manifest.items()):
            raise ValueError('Delivery payload SHA256 differs')
    raw=[]
    for task in ('3class','4class'):
        protocol=read(study/f'fit_{task}/protocol.json');bank=read(protocol['bank'])
        raw.append(str(Path(bank['source_inventory']).parent.parent/'artifact_backups'))
    receipt=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),payload_files=len(files),crc_verified=True,
        payload_sha256_verified=True,includes_raw_human_trials=False,raw_gpu_artifacts=sorted(set(raw)),goal_complete=False)
    write(study/'delivery_receipt.json',receipt);return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--archive',action='store_true');a=parser.parse_args()
    r=summarize(a.study,a.output);print(json.dumps(dict(status=r['status'],goal_complete=False)))
    if a.archive:print(json.dumps(archive(a.study)))
