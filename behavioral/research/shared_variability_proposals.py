"""Replay own-TRAIN GP proposals before assembling another native experiment.

Only numerical TRAIN summaries enter this replay. It rejects foreign-fold
settings even when those settings are already present in a shared native bank.
"""
from __future__ import annotations
from copy import deepcopy
import math
from behavioral.research.shared_variability_fit import select_train,propose,REFERENCE
from behavioral.research.shared_variability_plan import input_setting,SENSORY_SEED


def _same_proposal(actual,expected):
    if actual['status']!=expected['status'] or actual.get('held_outcomes_used')!=expected.get('held_outcomes_used'):
        raise ValueError('GP replay status or TRAIN-only scope differs')
    a,b=actual['proposal'],expected['proposal']
    if a is None or b is None:
        if a!=b:raise ValueError('Unregistered native proposal')
        return
    if (a['condition']!=b['condition'] or a['relative_sigma']!=b['relative_sigma']
            or not math.isclose(a['expected_improvement'],b['expected_improvement'],rel_tol=1e-9,abs_tol=1e-12)
            or actual['paired_control']!=expected['paired_control']):
        raise ValueError('Own-TRAIN GP amplitude/control differs')


def context_settings(cases,context,base_candidate):
    expected={('unchanged',0.,SENSORY_SEED),('mean_matched',1.,SENSORY_SEED),
              ('bounded_normal_per_bin',1.,SENSORY_SEED),('bounded_normal_per_trial',1.,SENSORY_SEED)}
    actual={(c['specification']['condition'],c['specification']['relative_sigma'],c['specification']['seed']) for c in cases.values()}
    if len(cases)!=4 or actual!=expected:raise ValueError('Only the four preregistered initial points can propose this wave')
    allowed=context['initial_selection'].get('allowed_candidates',list(cases))
    if set(allowed)!=set(cases) or REFERENCE not in allowed:raise ValueError('The four original input candidates must be replayed separately')
    signatures={c['train_signature'] for c in cases.values()}
    if signatures!={context['train_signature']}:raise ValueError('A candidate observer came from another TRAIN fold')
    if context.get('held_outcomes_used') is not False:raise ValueError('Held outcomes cannot enter a proposal')
    selection=select_train(cases,allowed)
    if selection!=context['initial_selection']:raise ValueError('Initial own-TRAIN selection differs')
    replay=propose(cases,allowed);_same_proposal(replay,context['GP_proposal'])
    settings=[]
    if replay['proposal'] is not None:
        for spec in (replay['proposal'],replay['paired_control']):
            settings.append(input_setting(base_candidate,dict(condition=spec['condition'],relative_sigma=spec['relative_sigma'],seed=SENSORY_SEED)))
    if settings!=context['own_adaptive_candidates'] or sorted(allowed+[s['id'] for s in settings])!=sorted(context['own_allowed_candidates']):
        raise ValueError('A foreign proposal or unpaired mean control entered the allowlist')
    return settings


def task_settings(result,folds,base_candidate,load_cases):
    if result.get('status')!='initial_TRAIN_screen_complete' or result.get('held_outcomes_evaluated') is not False:
        raise ValueError('An actually completed TRAIN-only pilot fit is required')
    expected={(g,int(f['fold'])):f for g in ('source','subject') for f in folds[g]}
    actual={(c['grouping'],int(c['fold'])):c for c in result['contexts']}
    if len(actual)!=len(result['contexts']) or set(actual)!=set(expected) or len(actual)!=10:
        raise ValueError('All five source and five subject contexts are required')
    unique={};contexts=[]
    for key,fold in expected.items():
        context=actual[key]
        if context['train_signature']!=fold['train_signature']:raise ValueError('Original TRAIN split changed')
        cases=load_cases(context)
        if len(cases)!=4:raise ValueError('Reference and all three input contrasts required')
        settings=context_settings(cases,context,base_candidate)
        for setting in settings:
            if setting['id'] in unique and unique[setting['id']]!=setting:raise ValueError('Ambiguous candidate identity')
            unique[setting['id']]=deepcopy(setting)
        contexts.append(dict(grouping=key[0],fold=key[1],train_signature=fold['train_signature'],
            own_allowed_candidates=list(context['own_allowed_candidates']),
            own_proposed_candidates=[s['id'] for s in settings],held_outcomes_used=False))
    if len(unique)>20:raise ValueError('At most one proposal/control pair per outer context')
    return dict(status='verified_own_TRAIN_proposals',settings=list(unique.values()),contexts=contexts,
        maximum_total_settings_including_four_initial=len(unique)+4,
        new_native_forward_passes_required=True,held_outcomes_used=False,goal_complete=False)
