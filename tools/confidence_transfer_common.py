"""Bound current native identities and original TRAIN partitions for confidence."""
from pathlib import Path
import hashlib,json
from collections import defaultdict
import numpy as np
from behavioral.pilot.common import read,sha
from behavioral.research.pooled_protocol import read_rows
from tools.fit_human_bridge_native import binding,check_native as check3
from tools.fit_native_link_observers import check_native as check4
from tools.fit_human_contrast_cases import inputs as contrast_inputs
from tools.fit_pooled_observation import checked_protocol,read_native


def require(spec):
    if binding(spec['path'])!=spec:raise ValueError('Frozen confidence input changed: '+spec['path'])


def load_task(reg,task):
    require(reg['protocol']);protocol=checked_protocol(reg['protocol']['path']);spec=reg['tasks'][task]
    for key in ('plan','observer_ledger','TRAIN_review'):require(spec[key])
    plan=read(spec['plan']['path']);review=read(spec['TRAIN_review']['path'])
    if review['status']!='verified' or review['invalid'] or review['held_evaluation_performed']:
        raise ValueError('Use only independently valid old TRAIN observers')
    if review['plan']!=spec['plan'] or review['observer_ledger']!=spec['observer_ledger']:
        raise ValueError('Baseline observer review belongs to another plan')
    require(plan['registration']);require(plan['native_bank'])
    base_reg=read(plan['registration']['path'])
    reference,heads=(check3 if task=='3class' else check4)(plan['native_bank']['path'],base_reg)
    selection={};cases={}
    if task=='3class':
        require(spec['contrast_plan']);require(spec['contrast_TRAIN_review'])
        cp=read(spec['contrast_plan']['path']);cr=read(spec['contrast_TRAIN_review']['path']);require(cp['registration'])
        if cr['status']!='verified' or cr['invalid'] or cr['held_evaluation_performed']:
            raise ValueError('Frozen contrast TRAIN selection required')
        if cr['plan']!=spec['contrast_plan']:raise ValueError('Contrast selection plan changed')
        _,_,cases=contrast_inputs(read(cp['registration']['path']));selection={c['context']:c for c in cr['selection']}
    views={}
    for group in ('source','subject'):
        entries=read(Path(spec['plan']['path']).parent/group/'TRAIN_task.json')['contexts']
        for fold in protocol['tasks'][task]['folds'][group]:
            name=f"{group}_{fold['fold']}";old=next(c for c in entries if c['name']==name)
            for arm in ('reference','pipeline'):
                native=reference if arm=='reference' else heads.get(name,reference)
                observer=old['models'][arm]['TRAIN_result'];selected=selection.get(name)
                if arm=='pipeline' and selected is not None and selected['contrast_fraction']!=1.:
                    case=next(c for c in cases.values() if c['context']==name and c['contrast_fraction']==selected['contrast_fraction'])
                    native=read_native(case['endpoint']['path']);observer=selected['TRAIN_result']
                require(observer);fitted=read(observer['path'])
                primary=next(c for c in fitted['calibrations'] if c['kind']=='parametric')
                if primary['status']!='converged' or fitted['training_signature']!=fold['train_signature']:
                    raise ValueError('Old confidence/time observer is invalid or cross-context')
                views[name,arm]=dict(native=native,old_TRAIN_result=observer,old_calibration=primary['calibration'],
                    reference_fallback=arm=='pipeline' and name not in heads)
    human=[r for r in read_rows(protocol['dataset']['trials_path']) if r['task']==task]
    if len(human)!=spec['human_rows'] or len({r['subject_id'] for r in human})!=20:
        raise ValueError('All original observations/subjects must be preserved')
    return protocol,human,views


def inner_partitions(train,grouping,k):
    """Three conditional observer folds; the frozen choice head is not refit."""
    field='source_id' if grouping=='source' else 'subject_id';blocks=[set() for _ in range(3)]
    rank=lambda s:hashlib.sha256(('confidence-inner-seed0|'+s).encode()).hexdigest()
    if grouping=='source':
        labels=defaultdict(set)
        for r in train:labels[r[field]].add(int(r['true_label_vision']))
        if any(len(v)!=1 for v in labels.values()):raise ValueError('A source changes category')
        for label in range(k):
            ids=sorted((s for s,v in labels.items() if v=={label}),key=rank)
            if len(ids)<3:raise ValueError('Three balanced inner source folds required')
            for i,s in enumerate(ids):blocks[i%3].add(s)
    else:
        for i,s in enumerate(sorted({r[field] for r in train},key=rank)):blocks[i%3].add(s)
    all_ids={r[field] for r in train}
    if not all(blocks) or set.union(*blocks)!=all_ids or sum(map(len,blocks))!=len(all_ids):raise ValueError('Inner scope/coverage differs')
    return [dict(fold=i,grouping=grouping,train_ids=sorted(all_ids-b),validation_ids=sorted(b)) for i,b in enumerate(blocks)]


def signature(rows):
    keys=('index','source_id','label','noise_level','native_seed','repeat','slot','choice','L_s','gap_hz','setting')
    return hashlib.sha256(json.dumps([{k:r[k] for k in keys} for r in rows],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def score_C(target,native,model):
    from behavioral.research.mean_confidence_transfer import means
    if target.groups!=native.groups:raise ValueError('C prediction condition alignment changed')
    prediction=means(native,model);observed=np.isfinite(target.means['C']);missing=observed&~np.isfinite(prediction)
    errors=np.abs(target.means['C'][observed&~missing]-prediction[observed&~missing])
    return dict(mean_absolute_error_points=float(errors.mean()) if len(errors) else None,
        selection_error_fraction=float((errors.sum()/100+missing.sum())/observed.sum()),missing_groups=int(missing.sum()),
        curves=[dict(noise_level=g[0],label=g[1],human_C=float(h),model_C=float(p) if np.isfinite(p) else None)
            for g,h,p in zip(target.groups,target.means['C'],prediction)])
