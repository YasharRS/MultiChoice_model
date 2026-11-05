"""Retain the established observer fitter; use a separate new native parser."""
import ast
from pathlib import Path
from tools.class_shared_coupling_source import replace_once
from tools.joint_intrinsic_source import _function


def replace_function(text,name,code):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return replace_once(text,ast.get_source_segment(text,node),code)


def derive(root):
    s=(Path(root)/'tools/score_goal33_native_point.py').read_text(encoding='utf-8')
    s=replace_once(s,'from behavioral.research.goal32_native_objective import (',
        'from behavioral.research.class_shared_coupling_objective import (')
    s=s.replace("SCHEMA = 'goal33_ax_native_objective_registration_v1'", "SCHEMA = 'goal33_class_shared_native_objective_registration_v33'")
    s=replace_function(s,'prepare',"""def prepare(registration,bank,reference_bank,task,parameter_key):
    from behavioral.research.class_shared_coupling_objective import prepare as new_family
    return new_family(registration,bank,reference_bank,task,parameter_key)""")
    s=replace_function(s,'reference_identity',"""def reference_identity(data,task,registration):
    identity=data['reference_cache_identity']
    if (identity['task']!=task or identity['registration']!=data['reg']['prior_Ax_objective']
            or read(registration)['schema']!=SCHEMA):
        raise ValueError('Original exact matched ownTRAIN reference cache identity required')
    return identity""")
    s=replace_once(s,"schema='goal33_actual_native_ownTRAIN_point_objective_v1'",
        "schema='goal33_class_shared_actual_native_ownTRAIN_objective_v33'")
    s=replace_once(s,"record.update(unit_point=data['entry']['kinetic_point']['unit_point'],",
        "record.update(parameters=data['entry']['coupling_point']['parameters'],")
    s=replace_once(s,"human_supervised_connector=task=='3class'",'human_supervised_connector=True')
    return s.encode('utf-8')


def verify(root):
    root=Path(root);actual=(root/'tools/score_class_shared_coupling.py').read_bytes()
    if actual!=derive(root):raise ValueError('Undeclared new-family observer fitter change')
    old=(root/'tools/score_goal33_native_point.py').read_text(encoding='utf-8')
    for name in ('choice_constraint_deltas','fingerprint','reuse_reference'):
        if _function(old,name)!=_function(actual.decode(),name):
            raise ValueError('Original separate guards/cache acceptance changed')
    return dict(status='verified_new_native_parser_and_metadata_only',
        observer_producer_and_independent_reviewer='unchanged_original_calls',
        constraints='unchanged_five_separate_nonworse_guards',
        reference_cache='exact_original_ownTRAIN_identity_reused_not_refit')
