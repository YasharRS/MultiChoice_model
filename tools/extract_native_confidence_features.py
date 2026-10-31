"""Measure three confidence signals on an unchanged complete R10 reference.

No model or feature is selected by this diagnostic; all three are retained.
There is no new neural simulation or human calibration. Saved unanswered
trials remain unanswered and do not acquire a synthetic confidence signal.
"""
from pathlib import Path
from collections import defaultdict
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import load_rows
from behavioral.pilot.fitting import read_endpoints
from behavioral.research.confidence_features import at_choice
from tools.collect_kaggle_wang_results import Inventory
from tools.audit_input_human_relationships import correlation


def run(bank_path,human_root,output):
    bank_path,human_root,output=map(Path,(bank_path,human_root,output))
    if output.exists():raise FileExistsError('Keep each measurement bank immutable')
    bank=read(bank_path)
    if (bank.get('schema')!='robust_wang_full_repeated_bank_v1' or bank.get('status')!='verified'
            or bank['cohort_sha256']!=sha(human_root/'cohort.json') or len(bank['jobs'])!=1):
        raise ValueError('Verified complete native reference and unchanged cohort required')
    entry=bank['jobs'][0];task=entry['task']
    if sha(entry['endpoint_path'])!=entry['endpoint_sha256']:raise ValueError('Saved native outcomes changed')
    rows=[r for r in read_endpoints(entry['endpoint_path']) if r['noise_level']>0];inventories={}
    for source in bank['inputs']:
        if sha(source['proof'])!=source['sha256']:raise ValueError('An independent native shard proof changed')
        proof=read(source['proof']);original=next(e for e in proof['jobs'] if e['ref']==source['ref'])
        manifest_path=ROOT/'dist/kaggle_parallel_vision'/proof['run_id']/'jobs_manifest.json'
        if proof['status']!='verified' or proof['jobs_manifest_sha256']!=sha(manifest_path):raise ValueError('Source native manifest differs')
        job=next(j for j in read(manifest_path)['jobs'] if j['kernel_slug']==source['ref'])
        state_path=ROOT.parent/'work/kaggle_parallel_vision'/proof['run_id']/'deployment.json'
        path=state_path.parent/'artifact_inventory'/(job['job']+'.json')
        if sha(path)!=original['inventory_sha256']:raise ValueError('Source artifact inventory changed')
        inventories[source['ref']]=Inventory(path,job,read(state_path)['jobs'][job['job']],state_path.parent)
    groups=defaultdict(list)
    for row in rows:groups[row['physical_native_path']['ref'],row['batch']].append(row)
    output.mkdir(parents=True);destination=output/'measurements.jsonl';records=[]
    with destination.open('x') as stream:
        for (ref,batch),group in sorted(groups.items()):
            inv=inventories[ref];prefix=f'human_outputs/batches/batch_{batch:04d}/';meta=inv.json(prefix+'batch.json')
            inv.bound(prefix+'activity.npz',meta['artifacts']['activity.npz'])
            with np.load(inv.get(prefix+'activity.npz'),allow_pickle=False) as a:
                counts,clock=a['pool_counts'],a['time_ms']
            if counts.shape!=(20,int(task[0]),30000) or not np.allclose(clock,np.arange(30000)*.1,atol=1e-8,rtol=0):raise ValueError('Native count geometry/clock differs')
            for row in group:
                item=meta['items'][row['slot']]
                if any(item[key]!=row[key] for key in ('source_id','noise_level','repeat')):raise ValueError('Actual image/native slot differs')
                features=at_choice(counts[row['slot']],clock,row)
                record=dict(source_id=row['source_id'],noise_level=row['noise_level'],label=row['label'],choice=row['choice'],
                    physical_native_path=row['physical_native_path'],features=features)
                stream.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n');records.append(record)
    human=defaultdict(list);by_image=defaultdict(list)
    for row in load_rows(human_root,task):human[row['source_id'],float(row['noise_level'])].append(row)
    for row in records:by_image[row['source_id'],float(row['noise_level'])].append(row)
    images=[]
    for (source,noise),group in sorted(by_image.items()):
        h=human[source,noise]
        if len(group)!=10 or len(h)!=20:raise ValueError('Complete R10/all20 image alignment required')
        valid=[r['features'] for r in group if r['choice']>=0]
        images.append(dict(source_id=source,noise_level=noise,label=group[0]['label'],unique_paths=len(valid),
            human_C=float(np.mean([r['confidence_0_100'] for r in h])),
            **{name:float(np.mean([r[name] for r in valid])) if valid else None for name in ('gap_hz','relative_gap','rate_concentration')}))
    result=dict(schema='native_multichoice_confidence_measurements_v1',status='complete',task=task,
        bank_sha256=sha(bank_path),endpoint_sha256=entry['endpoint_sha256'],cohort_sha256=sha(human_root/'cohort.json'),trials_sha256=sha(human_root/'trials.csv'),
        code_sha256=sha(__file__),measurement_code_sha256=sha(ROOT/'behavioral/research/confidence_features.py'),
        measurements_path=str(destination.resolve()),measurements_sha256=sha(destination),native_paths=len(records),
        units=dict(gap_hz='Hz',relative_gap='dimensionless',rate_concentration='dimensionless'),
        correlations={name:correlation(images,name,'human_C') for name in ('gap_hz','relative_gap','rate_concentration')},images=images,
        new_neural_simulations=0,new_human_fits=0,feature_selected=False,choices_and_latencies_unchanged=True,
        all_features_causal_at_saved_choice=True,goal_achieved=False,
        scope='Exploratory descriptive full-reference measurements on already-used stimuli. These are rate features, not posterior probabilities. All three features are reported; any future calibration/selection requires training-fold human data only.')
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank-path','human-root','output'):p.add_argument('--'+name,required=True)
    a=p.parse_args();r=run(a.bank_path,a.human_root,a.output)
    print(json.dumps(dict(task=r['task'],native_paths=r['native_paths'],correlations=r['correlations'])))
