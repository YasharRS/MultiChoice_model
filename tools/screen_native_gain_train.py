"""Screen the registered quarter-gain K4 bank on each original own TRAIN.

The full-gain head and cached visual reference are separate required controls.
No observer fitting, held scoring, new simulation or gain search occurs here.
"""
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_n]='1'
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from behavioral.research.human_native_comparison import training_rows,native_rows
from tools.fit_native_link_observers import check_native,binding
from tools.fit_pooled_observation import checked_protocol,read_native
from tools.screen_native_link_late_gate import eligibility
from tools.kaggle_parallel_vision import write_json

CONTEXTS={f'{g}_{i}' for g in ('source','subject') for i in range(5)}
PAIR_FIELDS=('index','slot','source_id','label','noise_level','native_seed','repeat',
    'threshold_hz','readout_rule','readout_gate_fraction','readout_dwell_ms','readout_margin_hz')


def require_paired_gain(rows,old_rows):
    if len(rows)!=720 or {r['index'] for r in rows}!=set(range(720)):
        raise ValueError('Every720registeredimage required exactly once')
    original={r['index']:r for r in old_rows}
    for row in rows:
        old=original[row['index']]
        if any(row[k]!=old[k] for k in PAIR_FIELDS):
            raise ValueError('Head/fullgain physical stream, image or readout changed')
        a,b=row['setting'],old['setting']
        if any(a[k]!=b[k] for k in ('gain','contrast','window_ms','circuit','mapping_sha256')):
            raise ValueError('Quartergain changed frozen head or native dynamics')
        if a['input_compression']!={'gain_fraction':.25,'contrast_fraction':1.}:
            raise ValueError('Exactly the registered quartergain is required')
        if row['native_seed']!=2026110201 or row['repeat']!=0 or row['split']!='test_noisy':
            raise ValueError('Wrong data or repetition scope')
        np.testing.assert_allclose(row['input_mean_hz'],.25*np.asarray(old['input_mean_hz']),rtol=0,atol=1e-10)


def inputs(reg):
    for key in ('native_bank','fullgain_native_bank','observer_registration','protocol','scientific_registration','prior_ledger'):
        if binding(reg[key]['path'])!=reg[key]:raise ValueError('Bound quartergain input changed: '+key)
    oldreg=read(reg['observer_registration']['path'])
    reference,heads=check_native(reg['fullgain_native_bank']['path'],oldreg)
    bank=read(reg['native_bank']['path'])
    if (bank['schema']!='native_gain_K4_full_Wang_R1_bank_v1' or bank['status']!='verified'
            or bank['native_data_paths']!=7200 or bank['collector_sha256']!=sha(ROOT/'tools/collect_native_gain.py')):
        raise ValueError('Complete independently verified quartergain bank required')
    if len(bank['jobs'])!=2 or any(j['status']!='verified' or j['errors'] or not j['readout_eligible']
            or j['native_gain_coverage']['native_data_paths']!=3600 or j['native_seed']!=2026110201
            or j['decision_readout']!=read(reg['scientific_registration']['path'])['old_policy'] for j in bank['jobs']):
        raise ValueError('Both exact native shards and control proofs required')
    quarter={}
    for item in bank['candidates']:
        name=item['context']
        if name in quarter or name not in CONTEXTS or not item['readout_eligible'] or item['native_paths']!=720 or item['native_repeats_per_image']!=1:
            raise ValueError('Invalid/duplicate context')
        if sha(item['endpoint_path'])!=item['endpoint_sha256']:raise ValueError('Quartergain endpoints changed')
        quarter[name]=read_native(item['endpoint_path']);require_paired_gain(quarter[name],heads[name])
    if set(quarter)!=CONTEXTS:raise ValueError('All10registeredheads required')
    return reference,heads,quarter,bank


def run(registration,output):
    registration,output=Path(registration).resolve(),Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every scientific TRAIN screen')
    tick=time.monotonic();cpu=time.process_time();reg=read(registration)
    for name,digest in reg['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered TRAIN interpretation changed')
    scientific=read(reg['scientific_registration']['path'])
    if scientific['intervention']['gain_fraction']!=.25 or scientific['old_policy']['gate_fraction']!=0.:
        raise ValueError('Scientific registration differs')
    reference,heads,quarter,bank=inputs(reg);protocol=checked_protocol(reg['protocol']['path'])
    human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']=='4class']
    if len(human)!=14400 or len({r['subject_id'] for r in human})!=20:
        raise ValueError('Original14400observations and20subjects required')
    results=[]
    for group in ('source','subject'):
        for fold in protocol['tasks']['4class']['folds'][group]:
            if time.monotonic()-tick>reg['operational_watchdog_seconds']:raise TimeoutError('TRAIN screen watchdog')
            name=f"{group}_{fold['fold']}";train=training_rows(human,fold,group)
            nf=lambda rows:native_rows(rows,fold,group)
            controls={key:eligibility(train,nf(rows),nf(quarter[name]),fold,True)
                for key,rows in [('matched_reference',reference),('same_head_fullgain',heads[name])]}
            passed=all(v['eligible'] for v in controls.values())
            results.append(dict(context=name,TRAIN_signature=fold['train_signature'],against=controls,
                eligible=passed,selected='quartergain' if passed else 'cached_reference_or_fullgain_policy_unchanged',
                quartergain_endpoint=binding(next(e['endpoint_path'] for e in bank['candidates'] if e['context']==name)),
                held_human_outcomes_used=False))
            print(json.dumps(dict(context=name,eligible=passed,complete=len(results),total=10)),flush=True)
    allowed=[r['context'] for r in results if r['eligible']]
    result=dict(schema='K4_native_quartergain_ownTRAIN_guard_v1',status='eligible_pending_independent_TRAIN_review' if allowed else 'closed_no_ownTRAIN_improvement',
        registration=binding(registration),contexts=results,eligible_contexts=allowed,
        source_qualified=sum(n.startswith('source_') for n in allowed),subject_qualified=sum(n.startswith('subject_') for n in allowed),
        original_observations=14400,subjects=20,new_process_seconds={'3class':0.,'4class':time.process_time()-cpu},
        wall_seconds=time.monotonic()-tick,prior_ledger=reg['prior_ledger'],all_prior_costs_retained=True,
        new_observer_fits=0,new_native_paths=0,held_evaluation_performed=False,human_fit_accepted=False,goal_complete=False)
    write_json(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.registration,a.output);print(json.dumps({k:r[k] for k in ('status','eligible_contexts','source_qualified','subject_qualified')}))
