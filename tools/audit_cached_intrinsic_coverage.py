"""Reuse actual intrinsic controls and check whether fixed CV folds are covered.

Choice diagnostics are descriptive. No report calibration, parameter nomination,
new neuronal path or changed fold assignment is created by this audit.
"""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,gc,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,sha,write
from behavioral.research.pooled_protocol import read_rows
from tools.audit_locked_pooled_choices import key,summarize,compare,require_alignment
from tools.audit_cached_wang_sensitivity import native_curve

POLICY=('rule','threshold_hz','margin_hz','dwell_ms','gate_fraction')
SETTINGS={'3class':('case-gain','ctrlimg-wp1.8-inh1.2-g16','ctrlimg-wp1.5-inh0.9-g16'),
          '4class':('case-baseline','case-recurrence','case-inhibition')}


def fold_coverage(samples,mapping,k):
    counts={f:[0]*k for f in range(5)};sources={}
    for row in samples:
        source,label=row['source_id'],int(row['label'])
        if source in sources and sources[source]!=label:raise ValueError('Source class changed')
        sources[source]=label
    for source,label in sources.items():counts[mapping[source]][label]+=1
    return dict(source_counts=counts,complete_class_coverage=all(min(v)>0 for v in counts.values()),
                sources=len(sources),fold_assignments_changed=False)


def run(protocol_path,human_root,locks,output):
    if Path(output).exists():raise FileExistsError('Preserve all audits')
    protocol=read(protocol_path);trials=read_rows(protocol['dataset']['trials_path']);result={}
    if sha(protocol['dataset']['trials_path'])!=protocol['dataset']['trials_sha256']:raise ValueError('Human rows changed')
    for task,names in SETTINGS.items():
        print('CACHED_INTRINSIC verify '+task,flush=True);tick=time.monotonic()
        lp=Path(locks)/f'modal_baseline_{task}_01.json';lock=read(lp);bank=read(lock['bank'])
        if sha(lock['bank'])!=lock['bank_sha256'] or bank['views'][lock['view']]!=lock['view_spec']:
            raise ValueError('Locked model changed')
        if bank['schema']=='control_qualified_intrinsic_image_human_bank_v1':
            from tools.control_image_human_bank_data import load_bank
        elif bank['schema']=='matched_frozen_SNN_Wang_human_bank_v1':
            from tools.frozen_case_human_bank_data import load_bank
        else:raise ValueError('No unchecked native bank fallback')
        m,_,natives,controls,coverage=load_bank(lock['bank'],human_root);k=int(task[0])
        policy={p:lock['view_spec'][p] for p in POLICY};rows=[];streams={};reference=None
        for name in names:
            found=[(i,v) for i,v in enumerate(m['views']) if v.get('snn_case')=='trained'
                   and v['setting']['id']==name and all(v.get(p)==value for p,value in policy.items())]
            if len(found)!=1:raise ValueError('One exact saved policy per setting required')
            i,view=found[0];native=natives[i];part=m['components'][view['physical_candidate']]
            if part['snn_case_identity']!=lock['snn_case_identity']:raise ValueError('Frozen SNN changed')
            if reference is None:reference=view['setting']
            if any(view['setting'][p]!=reference[p] for p in ('gain','contrast','window_ms','mapping_sha256')):
                raise ValueError('A circuit contrast changed the sensory input')
            expected={key(r) for r in native};human=[r for r in trials if r['task']==task and key(r) in expected and r['valid_choice']]
            require_alignment(human,native,k,1)
            streams[name]={key(r):(r['physical_native_path']['seed'],r['slot']) for r in native}
            control=next(c for c in controls if c['index']==i)
            n=summarize(native,k);h=summarize(human,k,human=True)
            rows.append(dict(id=name,view=i,setting=view['setting'],native=n,human=h,
                choice_diagnostic=compare(h,n,k),native_curve=native_curve(native),
                controls_eligible=control['controls_eligible'],background_crossings=control['background_crossings'],
                preferred_control=control['preferred']))
        result[task]=dict(lock_path=str(lp),lock_sha256=sha(lp),bank_path=lock['bank'],bank_sha256=lock['bank_sha256'],
            policy=policy,contrasts=rows,native_R=1,observations=20*len(native),
            fixed_source_fold_support=fold_coverage(native,protocol['tasks'][task]['fold_maps']['source'],k),
            shared_seed_slot_metadata=all(s==streams[names[0]] for s in streams.values()),
            native_coverage=coverage,elapsed_seconds=time.monotonic()-tick)
        del natives;gc.collect()
    record=dict(schema='cached_intrinsic_fixed_policy_coverage_audit_v1',tasks=result,
        protocol_path=str(Path(protocol_path).resolve()),protocol_sha256=sha(protocol_path),code_sha256=sha(__file__),
        new_fits=0,new_native_paths=0,candidate_selected=False,goal_complete=False,
        scope='Descriptive paired native-circuit contrasts on previously usedR1subsets. Missing source-fold classes cannot be reported as complete grouped validation.')
    write(output,record);return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('protocol','human-root','locks','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();r=run(a.protocol,a.human_root,a.locks,a.output)
    print(json.dumps({t:{'source_folds_complete':x['fixed_source_fold_support']['complete_class_coverage'],
        'contrasts':[{k:c[k] for k in ('id','controls_eligible','choice_diagnostic')} for c in x['contrasts']]} for t,x in r['tasks'].items()}))
