"""Bind the preserved full noisy-image reference to the pooled-20 fitting study."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,BASE_RUN
from behavioral.pilot.fitting import read_endpoints
from decision.tunable import CircuitParameters


def prepare(pilot_root,output):
    pilot_root,output=map(Path,(pilot_root,output))
    if output.exists():raise FileExistsError(output)
    old=read(pilot_root/'reference/reference.json');base=ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN/'test/verified_comparison/comparison.json'
    if old['status']!='verified' or old['base_comparison_sha256']!=sha(base):raise ValueError('Original full-native reference proof changed')
    full=read(base)
    if full['status']!='verified':raise ValueError('Original complete noisy-image GPU reference is not verified')
    output.mkdir(parents=True);result=dict(schema='frozen_full_reference_human_bank_v1',status='verified',cohort_sha256=sha(pilot_root/'human/cohort.json'),jobs=[],
        original_full_comparison_sha256=sha(base),original_reference_binding_sha256=sha(pilot_root/'reference/reference.json'),
        no_new_neural_simulation=True,independent_final_test=False)
    for task,expected in [('3class',540),('4class',720)]:
        source=old['tasks'][task];path=Path(source['path'])
        if sha(path)!=source['sha256']:raise ValueError('Preserved native reference endpoint changed')
        job=next(j for j in full['jobs'] if j['task']==task)
        raw={(r['source_id'],r['noise_level']):r for r in job['trials'] if r['stage']=='evaluating' and r['split']=='test_noisy'}
        rows=[r for r in read_endpoints(path) if r['threshold_hz']==25]
        if len(rows)!=expected or len(raw)!=expected:raise ValueError('Require every originally presented noisy TEST image')
        for r in rows:
            previous=raw[r['source_id'],r['noise_level']]
            if r['choice']!=previous['choice'] or r['label']!=previous['label']:raise ValueError('Reference choice/class alignment changed')
            r['candidate']='original-circuit';r['setting']=dict(r['setting'],id='original-circuit',circuit=CircuitParameters().to_dict())
            r['input_mean_hz']=previous['input_mean_hz']
        destination=output/(task+'_endpoints.jsonl')
        with destination.open('x',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        result['jobs'].append(dict(task=task,status='verified',endpoint_path=str(destination.resolve()),endpoint_sha256=sha(destination),native_trials=expected,
            original_source_endpoint_sha256=source['sha256'],threshold_hz_fixed=25,original_gpu_ref=job['ref']))
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pilot-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=prepare(a.pilot_root,a.output);print(json.dumps(dict(status=r['status'],counts={j['task']:j['native_trials'] for j in r['jobs']})))
