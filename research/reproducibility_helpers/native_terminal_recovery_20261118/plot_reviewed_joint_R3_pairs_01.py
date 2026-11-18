"""Reusable post-PASS R3 plots; no fitting, confidence evaluation or model selection.

Pooled human SEM averages classes within each participant before SD/sqrt(20).
Native SEM uses aligned repeat summaries; paired changes retain covariance.
Scorer-matching native DT centers remain pooled over unique decisions per cell.
"""
import argparse,csv,hashlib,importlib.util,inspect,json,math,statistics,sys
from pathlib import Path
sys.dont_write_bytecode=True
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
CORE=REPO/'tools/plot_filtered_intrinsic_r3.py'
CORE_SHA='08ea65d339cbc4561e73719012fb2a76b56fa462dac476865b56b243b985e1ce'

def pin(path):
    path=Path(path).resolve();b=path.read_bytes();return dict(path=str(path),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
def read(path):return json.loads(Path(path).read_bytes())
def checked(receipt):
    assert pin(receipt['path'])['sha256']==receipt['sha256'],receipt['path'];return read(receipt['path'])
def same(a,b):return a['sha256']==b['sha256'] and Path(a['path']).resolve()==Path(b['path']).resolve()
def close(a,b):assert math.isclose(a,b,rel_tol=0,abs_tol=1e-12),(a,b)
def sem(draws):return statistics.stdev(draws)/math.sqrt(len(draws))

def collect(args):
    independent=read(args.independent_review)
    assert independent['status']=='passed' and independent['no_new_fit'] is True and independent['no_new_native_run'] is True
    assert independent['verified_bank']['sha256']==pin(args.bank)['sha256']
    assert pin(independent['reviewer']['path'])['sha256']==independent['reviewer']['sha256']
    records=independent['scientific']['records'];assert len(records)==2 and all(r['repeat_ids']==[0,1,2] for r in records),'Only matching actual R3; no R1/R3 ranking'
    qualification_pin=independent['scientific']['stored_R3_review'];qualification=checked(qualification_pin)
    if args.qualification is not None:assert same(qualification_pin,pin(args.qualification))
    assert pin(CORE)['sha256']==CORE_SHA
    sys.path.insert(0,str(REPO));spec=importlib.util.spec_from_file_location('_reviewed_R3_plot_core',CORE);core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    data=core.collect(args.prepared,args.bank,qualification_pin['path'])
    assert data['task'] in ('3class','4class') and data['images']==(540 if data['task']=='3class' else 720)
    for native,record in zip(data['native'],records,strict=True):
        assert native['id']==record['id'] and native['parameters']==record['parameters'];close(native['J'],record['J'])
        for key,value in native['metrics'].items():close(value,record['metrics'][key])
    bank=read(args.bank);rows=[checked(r['endpoints']) for r in bank['records']]
    streams=[{(r['repeat'],r['index']):(r['native_seed'],r['slot']) for r in part} for part in rows]
    assert streams[0]==streams[1] and len(streams[0])==3*data['images']
    data.update(independent_review=pin(args.independent_review),qualification=qualification_pin,actual_repeat_ids=[0,1,2],human_people=20,confidence_evaluated=False,confidence_used_for_selection=False,R1_R3_ranking_performed=False,guard_reference_note=('Curves show working-head theta0 versus the joint candidate. Original neutral theta0 remains a separate mandatory guard reference, checked by the independent dual-reference review.' if data['task']=='3class' else 'Curves show the retained neutral reference versus the joint candidate. The independent review checks all five guards against that same paired R3 reference.'),uncertainty_note='Human between-person SEM and native descriptive repeat SEM are separate. Paired differences use candidate-reference within each matched repeat. Three K3 master seeds do not establish IID; W0 uses one masterseed and three slot rotations.',DT_center_note='Native condition centers reproduce the saved scorer by pooling all unique decisions within class x noise. These centers can differ from the average of three repeat means if valid-decision counts differ. Pooled centers use equal class weights. SEM uses aligned person/repeat summaries.')
    return core,data

def summaries(data):
    points=[];paired=[];k=len(data['classes'])
    for pooled in (False,True):
        for label in ([None] if pooled else range(k)):
            for noise in data['noise_levels']:
                parts=[]
                for arm,cells in [('human',data['human']),('reference',data['native'][0]['cells']),('candidate',data['native'][1]['cells'])]:
                    selected=[c for c in cells if c['noise_level']==noise and (pooled or c['label']==label)];assert len(selected)==(k if pooled else 1)
                    armvalues={}
                    for endpoint,factor,unit in [('accuracy',100.,'percentage_points'),('DT',1000.,'milliseconds')]:
                        field='person_means' if arm=='human' else 'repeat_means'
                        draws=[statistics.fmean(v) for v in zip(*(c[endpoint][field] for c in selected),strict=True)]
                        assert len(draws)==(20 if arm=='human' else 3)
                        center=statistics.fmean(c[endpoint]['mean'] for c in selected)
                        armvalues[endpoint]=(center,draws)
                        points.append(dict(task=data['task'],level='pooled_equal_class' if pooled else 'class',noise_level=noise,true_label='' if pooled else label,true_class='pooled' if pooled else data['classes'][label],arm=arm,endpoint=endpoint,unit=unit,mean=factor*center,SEM=factor*sem(draws),uncertainty_unit='participant' if arm=='human' else 'observed_repeat',n=len(draws),mean_of_draw_means=factor*statistics.fmean(draws),draw_means=json.dumps([factor*x for x in draws])))
                    parts.append(armvalues)
                for endpoint,factor,unit in [('accuracy',100.,'percentage_points'),('DT',1000.,'milliseconds')]:
                    left,ldraws=parts[1][endpoint];right,rdraws=parts[2][endpoint];differences=[r-l for l,r in zip(ldraws,rdraws,strict=True)]
                    paired.append(dict(task=data['task'],level='pooled_equal_class' if pooled else 'class',noise_level=noise,true_label='' if pooled else label,true_class='pooled' if pooled else data['classes'][label],endpoint=endpoint,unit=unit,aggregate_candidate_minus_reference=factor*(right-left),mean_paired_repeat_difference=factor*statistics.fmean(differences),paired_repeat_SEM=factor*sem(differences),repeat_ids='[0,1,2]',paired_repeat_differences=json.dumps([factor*x for x in differences]),native_uncertainty='descriptive, conditional on the recorded sampling design'))
    return points,paired

def write_csv(path,rows):
    with path.open('x',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def render(core,data,output):
    source=inspect.getsource(core.render)
    reference='Working head theta0 (R3)' if data['task']=='3class' else 'Retained reference (R3)'
    changes={'Fixed input + reference circuit':reference,'Same input + tested circuit':'Joint candidate (R3)'}
    for before,after in changes.items():assert source.count(before)==1;source=source.replace(before,after)
    namespace=dict(vars(core));exec(compile(source,str(__file__)+':R3_label_adapter','exec'),namespace);namespace['render'](data,output)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','bank','independent-review','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--qualification',type=Path);args=parser.parse_args();assert not args.output.exists(),'Use a fresh figure directory'
    core,data=collect(args);points,paired=summaries(data)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'plot_data.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
    write_csv(args.output/'R3_condition_and_pooled_points.csv',points);write_csv(args.output/'R3_paired_changes.csv',paired)
    caption='\n\n'.join([data['guard_reference_note'],data['uncertainty_note'],data['DT_center_note'],'Choice accuracy retains ties/timeouts in its denominator; DT uses unique decisions only. All selected images and all three repeats are included. The independent R3 audit is passed; this does not mean the candidate passes promotion guards, HH bounds or final R10 acceptance. Confidence is outside this display and selection. No fitting or R1-versus-R3 rank claim.'])+'\n'
    (args.output/'caption_and_review_gates.txt').write_text(caption,encoding='utf8')
    render(core,data,args.output)
    manifest=dict(schema='independently_reviewed_joint_R3_figures_v1',adapter=pin(__file__),renderer=pin(CORE),independent_review=data['independent_review'],qualification=data['qualification'],bank=pin(args.bank),prepared=pin(args.prepared),files=[pin(p) for p in args.output.iterdir()],maximum_score_absolute_difference=data['maximum_score_absolute_difference'],full_R3_only=True,separate_human_and_native_SEM=True,paired_change_SEM_preserves_covariance=True,no_fit=True,no_native_run=True,confidence_used_for_selection=False,accepted=False)
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n',encoding='utf8');print(json.dumps(dict(output=str(args.output),files=len(manifest['files'])),allow_nan=False))
if __name__=='__main__':main()
