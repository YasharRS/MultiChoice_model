"""Independently verify the own-TRAIN proposed full-native R1 wave.

Reuse all physical-device parity, raw-spike anchor, causal schedule, slot and
readout checks of the frozen initial collector. Candidate coverage is checked
against the actual own-fold proposals instead of three fixed pilot inputs.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.research.shared_variability_plan import DATA_PHASE
from tools.build_shared_variability_adaptive import checked_review
from tools.collect_shared_variability import verify,require


def collect(jobs,state,output):
    jobs,state,output=map(lambda p:Path(p).resolve(),(jobs,state,output))
    if output.exists():raise FileExistsError('Preserve every independent adaptive native verification')
    manifest,deployment=read(jobs),read(state)
    require(manifest['run_id']==deployment['run_id'] and len(manifest['jobs'])==5
        and manifest['stage']=='research_shared_variability_adaptive_R1','Exact registered five-job adaptive wave required')
    bound=manifest['own_TRAIN_design'];require(sha(bound['path'])==bound['sha256'],'Registered adaptive design changed')
    design=read(bound['path']);review,plan,initial,proposals=checked_review(design['TRAIN_review'])
    require(sha(design['TRAIN_review'])==design['TRAIN_review_sha256'] and design['own_TRAIN_proposals']==proposals
        and design['initial_bank_sha256']==sha(plan['bank']),'Own-TRAIN proposal/initial proof changed')
    require(all(j['variability_design']==bound for j in manifest['jobs']),'Worker input registration differs')
    cohort={j['cohort_sha256'] for j in manifest['jobs']};require(cohort=={initial['cohort_sha256']},'Original cohort identity changed')
    for task in ('3class','4class'):
        actual=[c for j in manifest['jobs'] if j['tasks']==[task] for c in j['native_plan']['candidates']]
        expected=proposals[task]['settings']
        require(len(actual)==len(expected) and sorted(actual,key=lambda c:c['id'])==sorted(expected,key=lambda c:c['id']),
            'Missing, duplicate or foreign native proposal')
    output.mkdir(parents=True)
    entries=[verify(j,deployment['jobs'][j['job']],state.parent,output) for j in manifest['jobs']]
    result=dict(schema='shared_variability_adaptive_noisy_R1_bank_v1',run_id=manifest['run_id'],jobs_manifest=str(jobs),
        jobs_manifest_sha256=sha(jobs),deployment_sha256=sha(state),collector_sha256=sha(__file__),
        initial_collector_sha256=sha(ROOT/'tools/collect_shared_variability.py'),
        parallel_verifier_sha256=sha(ROOT/'behavioral/research/shared_variability_validation.py'),
        cohort_sha256=next(iter(cohort)),initial_bank=plan['bank'],initial_bank_sha256=sha(plan['bank']),
        TRAIN_review=design['TRAIN_review'],TRAIN_review_sha256=sha(design['TRAIN_review']),
        own_TRAIN_proposals=proposals,jobs=entries,candidates=[],status='incomplete_or_invalid',
        held_outcomes_evaluated=False,goal_complete=False,independent_final_test=False)
    if not all(e['status']=='verified' for e in entries):write(output/'comparison.json',result);return result
    for task in ('3class','4class'):
        jlist=[j for j in manifest['jobs'] if j['tasks']==[task]]
        actual=[next(e for e in entries if e['ref']==j['kernel_slug']) for j in jlist]
        require(len({json.dumps(e['control_stream_signatures'],sort_keys=True) for e in actual})==1,
            'Identical direct-control random streams changed across accounts')
        for job,entry in zip(jlist,actual):
            with Path(entry['endpoint_path']).open() as stream:rows=[json.loads(line) for line in stream if line.strip()]
            baseline=job['native_plan']['batches'][0]['setting']['id'];h=str(job['decision_readout']['threshold_hz'])
            bg=entry['background_crossings'][baseline][h];pref=entry['preferred_controls'][baseline][h]
            for candidate in job['native_plan']['candidates']:
                selected=[r for r in rows if r['phase']==DATA_PHASE and r['candidate']==candidate['id']]
                require(len(selected)==180*int(task[0]) and {r['index'] for r in selected}==set(range(180*int(task[0]))),
                    'Full presented noisy stimulus coverage required for every proposed setting')
                path=output/(task+'_'+candidate['id']+'_endpoints.jsonl')
                with path.open('x',encoding='utf-8') as stream:
                    for r in sorted(selected,key=lambda r:r['index']):stream.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
                result['candidates'].append(dict(task=task,candidate=candidate,endpoint_path=str(path),endpoint_sha256=sha(path),
                    readout_eligible=bg<=1 and pref['eligible'],background_crossings=bg,preferred_controls=pref,
                    decision_readout=job['decision_readout'],ref=job['kernel_slug'],version=1,native_repeats_per_image=1,
                    native_paths=len(selected),scope='Full presented noisy images; own-TRAIN-proposed R1 setting',goal_complete=False))
    result.update(status='verified',all_background_and_preferred_controls_pass=all(e['readout_eligible'] for e in result['candidates']))
    write(output/'comparison.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('jobs','state','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=collect(a.jobs,a.state,a.output)
    print(json.dumps(dict(status=r['status'],jobs=[dict(ref=e['ref'],status=e['status'],errors=e['errors']) for e in r['jobs']])))
    raise SystemExit(0 if r['status']=='verified' else 2)
