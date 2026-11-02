"""Separate old-checkpoint circuit searches from current-identity coverage.

This audits declared points in exact-v1 terminal notebooks. It is not a new
simulation or proof that every declared point ran; verified native banks remain
the evidence for actual execution. An absent declaration cannot be credited as
a completed current-model experiment merely because an old model used it.
"""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.record_input_reliability_review import BASE,binding,read,save_new

IDENTITIES={
    '3class':('616ebd934558704b008775f0004190416cc52743733284bab47b030aded5a966',
              '5ffa78db6547a7ff901ca5dfc5dcf4091ecf6da2a2b2f945a61b69ef8ea50d67'),
    '4class':('295e4889600b15f6f86ed8dee88c305fce7e50600f6c3e4242073087acf0d54b',
              '03ab44a8d98c7a2e80d1847a450060a20842b4130fb01264c744c8b1fd7bc14c'),
}
PARAMETERS={'w_plus':1.6,'inhibition_scale':1.,'tau_nmda_ms':100.,
            'background_scale':1.,'selective_recurrence_scale':1.,'excitatory_tau_ms':20.}


def settings(value):
    if isinstance(value,dict):
        if isinstance(value.get('circuit'),dict):yield value
        for child in value.values():yield from settings(child)
    elif isinstance(value,list):
        for child in value:yield from settings(child)


def main():
    output=BASE/'current_intrinsic_coverage_01.json'
    if output.exists():raise FileExistsError(output)
    rows=[];old=[];manifests=0
    for path in sorted((ROOT/'dist/kaggle_parallel_vision').glob('*/jobs_manifest.json')):
        manifests+=1;manifest=read(path)
        state_path=ROOT.parent/'work/kaggle_parallel_vision'/path.parent.name/'deployment.json'
        if not state_path.exists():continue
        state=read(state_path)
        for job in manifest.get('jobs',[]):
            saved=state.get('jobs',{}).get(job['job'],{})
            if saved.get('status')!='COMPLETE' or saved.get('version_number')!=1:continue
            for task,(checkpoint,mapping) in IDENTITIES.items():
                if task not in job.get('tasks',[]):continue
                points={json.dumps(v,sort_keys=True) for v in settings(job.get('native_plan',{}))}
                decoded=[json.loads(v) for v in sorted(points)]
                current=job.get('expected_checkpoint_sha256',{}).get(task)==checkpoint
                exact=[v for v in decoded if v.get('mapping_sha256')==mapping] if current else []
                varied={p:sorted({float(v['circuit'][p]) for v in (exact if current else decoded)
                    if p in v['circuit'] and v['circuit'][p]!=default}) for p,default in PARAMETERS.items()}
                if not current and not any(varied.values()):continue
                record=dict(task=task,ref=saved['ref'],version=1,terminal_status='COMPLETE',
                    manifest=binding(path),state=binding(state_path),
                    current_checkpoint_match=current,current_mapping_points=len(exact),
                    declared_nondefault_values={p:v for p,v in varied.items() if v})
                (rows if current else old).append(record)
    values={t:{p:sorted({v for row in rows if row['task']==t
                       for v in row['declared_nondefault_values'].get(p,[])}) for p in PARAMETERS} for t in IDENTITIES}
    assert all(not values[t]['background_scale'] for t in IDENTITIES)
    report=dict(schema='current_identity_intrinsic_declaration_coverage_v1',recorded_at=datetime.now(timezone.utc).isoformat(),
        status='reviewed_current_background_drive_not_yet_varied',manifests_scanned=manifests,
        identities={t:dict(checkpoint_sha256=c,mapping_sha256=m) for t,(c,m) in IDENTITIES.items()},
        current_declared_nondefault_values=values,current_terminal_jobs=rows,
        historical_other_checkpoint_jobs=old,previously_completed_sampling_forecast=binding(BASE/'native_sampling_forecast_01.json'),
        prior_input_review=binding(ROOT/'research/INPUT_RELIABILITY_REVIEW_20261102.json'),
        interpretation='Older background/selective-recurrence/membrane searches exist, but use different frozen SNN identities. Do not relabel them current-model results. Current background drive is a distinct untested physical factor, not another sensory-noise sigma.',
        proof_limit='Manifest and terminal-status coverage only; successful point execution still requires independent native output verification.',
        proposed_next_scope='One small two-sided background-drive block with unchanged sensory evidence, full2000neurons and nominal/no-input controls; no full six-dimensional restart.',
        original_acceptance_unchanged=True,new_fits=0,new_neural_jobs=0,goal_complete=False)
    save_new(output,report)
    compact={k:v for k,v in report.items() if k not in ('current_terminal_jobs','historical_other_checkpoint_jobs')}
    compact.update(full_audit=binding(output),current_declared_terminal_jobs=len(rows),old_checkpoint_jobs=len(old))
    save_new(ROOT/'research/CURRENT_INTRINSIC_COVERAGE_20261102.json',compact)
    print(json.dumps(dict(status=report['status'],manifests=manifests,current_jobs=len(rows),old_jobs=len(old),values=values)))


if __name__=='__main__':main()
