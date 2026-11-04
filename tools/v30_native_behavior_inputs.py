"""Exact, task-separated ownTRAIN support for the six native image pilots."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.nmda_charge_image_api import read,bind,sha
from tools.screen_nmda_charge_choices import own_rows,GUARDS
from behavioral.research.pooled_protocol import training_signature
from behavioral.research.case_locked_readout import require_row_policy


def bound(spec):
    if bind(spec['path'])!=spec:raise ValueError('Registered input changed')
    return read(spec['path'])


def load_paths(spec,ids,task,policy,expected_setting=None):
    if bind(spec['path'])!=spec:raise ValueError('Verified native endpoint bytes changed')
    result=[];streams={};physical=set()
    with Path(spec['path']).open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line);logical=row['index'],row['repeat'];p=row['physical_native_path']
            if (row['task']!=task or row['split']!='test_noisy' or row['index'] not in ids
                    or row['repeat'] not in (0,1,2) or logical in streams or p['version']!=1
                    or p['seed']!=2026110201 or row['native_seed']!=p['seed'] or row['slot']!=p['slot']):
                raise ValueError('Foreign, duplicate, incomplete, or unpaired native image path')
            actual=tuple(p[n] for n in ('ref','version','batch','slot','seed'))
            if actual in physical:raise ValueError('One physical trajectory was counted twice')
            physical.add(actual);require_row_policy(row,policy)
            if expected_setting is not None and row['setting']!=expected_setting:
                raise ValueError('Native data is another frozen input or physical parameter point')
            if row['choice']>=0:
                if row['choice']>=int(task[0]) or row['tie'] or row['timeout'] or row['L_s'] is None or row['gap_hz'] is None:
                    raise ValueError('Invalid actual unique decision')
            elif row['choice']!=-1 or bool(row['tie'])==bool(row['timeout']):
                raise ValueError('Tie/timeout must remain disjoint actual outcomes')
            streams[logical]=tuple(row[n] for n in ('slot','source_id','label','noise_level','native_seed'))
            result.append(row)
    if set(streams)!={(i,r) for i in ids for r in range(3)} or any(len({streams[i,r][0] for r in range(3)})!=3 for i in ids):
        raise ValueError('Every selected image needs three actual distinct-slot repetitions')
    return result,streams


def comparisons():
    result=[]
    for task in ('3class','4class'):
        prefix='K'+task[0]
        for amplitude in ('1p5','2p5'):
            result.append(dict(cell=prefix+'_a'+amplitude,reference_cell=prefix+'_ON20',kind='precision_candidate'))
        result.extend([dict(cell=prefix+'_OFF35',reference_cell=prefix+'_ON_label_free',kind='label_free_recurrence_ablation'),
                       dict(cell=prefix+'_OFF35',reference_cell=prefix+'_ON20',kind='protected_readout_recurrence_ablation')])
    return result


def inputs(registration,bank_root):
    reg=read(registration)
    if reg['choice_guards']!=list(GUARDS) or reg['nonworse_tolerance']!=1e-12:
        raise ValueError('Original separate choice safeguards changed')
    for n,digest in reg['source_sha256'].items():
        if sha(ROOT/n)!=digest:raise ValueError('Registered behavioral source changed: '+n)
    design=bound(reg['design']);manifest=bound(reg['jobs_manifest']);protocol=bound(reg['protocol'])
    cache=bound(reg['cached_ON_preparation']);cache_proof=bound(reg['cached_ON_review'])
    if cache_proof['status']!='verified' or cache_proof['preparation']!=reg['cached_ON_preparation']:
        raise ValueError('Independent original cached ON replay required')
    ds=protocol['dataset']
    if sha(ds['trials_path'])!=ds['trials_sha256']:raise ValueError('Original25200 human observations changed')
    banks={};new=[];bank_root=Path(bank_root).resolve()
    for family,schema,paths,count in [('precision','verified_sensory_precision_initial_image_R3_v30',2100,4),
                                     ('recurrence','verified_same_input_true_recurrence_OFF_image_R3_v30',1050,2)]:
        p=bank_root/('verified_'+family+'_01')/'comparison.json';bank=read(p)
        if (bank['status']!='verified' or bank['schema']!=schema or bank['design']!=reg['design']
                or bank['jobs_manifest']!=reg['subset_manifests'][family] or bank['native_data_paths']!=paths
                or len(bank['candidates'])!=count or len(bank['jobs'])!=count
                or any(j['status']!='verified' for j in bank['jobs'])):
            raise ValueError('Complete independent native physics/coverage must precede behavioral scoring')
        banks[family]=bind(p);new.extend(bank['candidates'])
    rows={};cells={};contexts={}
    for task in ('3class','4class'):
        prefix='K'+task[0];spec=next(v for v in design['jobs'].values() if v['task']==task)
        fold=next(f for f in protocol['tasks'][task]['folds']['source'] if f['fold']==0)
        if fold['train_signature']!=spec['owner']['original_ownTRAIN_signature']:
            raise ValueError('This pilot is owned by another original source context')
        ids=spec['image_indices'];paired=None
        for variant,name in [('protected20',prefix+'_ON20'),('label_free',prefix+'_ON_label_free')]:
            arm=next(a for a in cache['arms'] if a['task']==task and a['arm']==variant)
            checked=next(a for a in cache_proof['arms'] if a['task']==task and a['arm']==variant)
            if arm['endpoint']!=checked['endpoint'] or arm['image_indices']!=ids or checked['status']!='verified':
                raise ValueError('Cached protected/readout control support differs')
            rr,stream=load_paths(arm['endpoint'],ids,task,arm['policy'])
            if paired is not None and stream!=paired:raise ValueError('ON readouts refer to different physical input streams')
            paired=stream;rows[name]=rr
            cells[name]=dict(task=task,endpoint=arm['endpoint'],native_controls_eligible=True,policy=arm['policy'],role='cached_matched_ON_control')
        expected_jobs=[j for j in manifest['jobs'] if j['tasks']==[task]]
        for job in expected_jobs:
            entry=next(c for c in new if c['job']==job['job'])
            if (entry['image_indices']!=ids or entry['native_paths']!=3*len(ids)
                    or entry['context']!='source_0' or entry['native_repeats_per_image']!=3
                    or entry['candidate']!=job['native_plan']['candidates'][0]):
                raise ValueError('Wrong actual native candidate or ownTRAIN scope')
            name=prefix+('_OFF35' if entry.get('recurrence_off') else '_a'+str(entry['sensory_event_scale']).replace('.','p'))
            if name in rows:raise ValueError('Duplicate registered scientific model')
            endpoint=dict(path=entry['endpoint_path'],sha256=entry['endpoint_sha256'])
            rr,stream=load_paths(endpoint,ids,task,job['decision_readout'],entry['candidate'])
            if stream!=paired:raise ValueError('Actual seed/slot/image/noise streams must be paired across every model')
            rows[name]=rr;cells[name]=dict(task=task,endpoint=endpoint,native_controls_eligible=entry['readout_eligible'],
                                         policy=job['decision_readout'],role='recurrence_ablation' if entry.get('recurrence_off') else 'precision_candidate',candidate=entry['candidate'])
        sources={r['source_id'] for r in rows[prefix+'_ON20']}
        if len(sources)!=10*int(task[0]) or not sources.issubset(set(fold['train_ids'])):
            raise ValueError('Class-balanced source0 ownTRAIN sources required; held outcomes are excluded')
        full=own_rows(ds['trials_path'],task,fold);train=[r for r in full if r['source_id'] in sources]
        if len(train)!=20*len(ids) or len({r['subject_id'] for r in train})!=20:
            raise ValueError('All20 people and every presented noise version on the pilot support are required')
        for r in train:
            matched=[v for v in rows[prefix+'_ON20'] if v['source_id']==r['source_id'] and v['noise_level']==r['noise_level']]
            if len(matched)!=3 or any(v['label']!=r['true_label_vision'] for v in matched):
                raise ValueError('Human stimulus/category/noise identity differs from the native model')
        contexts[task]=dict(fold=fold,train=train,ids=ids,source_ids=sorted(sources),pilot_TRAIN_signature=training_signature(train))
    if len(cells)!=10:raise ValueError('Every prespecified candidate and matched control must remain')
    return reg,banks,cells,rows,contexts


def fit_cells(cases,cells):
    """Candidates require original guards; fair ablation reports are descriptive."""
    needed=set();qualified=[]
    for case in cases:
        if case['kind']=='precision_candidate':
            if case['eligible_precision_candidate']:
                qualified.append(case['cell']);needed.update((case['cell'],case['reference_cell']))
        elif case['native_controls_eligible']:
            # Equal observation freedom in the actual ablation, even if its
            # choices are inferior. A report cannot convert it to a promoted fit.
            needed.update((case['cell'],case['reference_cell']))
    return sorted(qualified),sorted(needed)
