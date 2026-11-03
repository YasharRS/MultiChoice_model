"""Retain qualified time/M1 fitting; admit only independently qualified points."""
import ast
from pathlib import Path

PREPARED='''def prepared(policy_path,choices_path,review_path):
    policy=read(policy_path);choices=read(choices_path);proof=read(review_path)
    if (proof['status']!='verified' or proof['producer']!=bind(choices_path)
            or proof['registration']!=policy['choice_policy'] or choices['registration']!=policy['choice_policy']
            or proof['native_bank']!=choices['native_bank']):
        raise ValueError('Independent exact native-step choice review required')
    if (policy['primary_confidence']!='M1' or policy['max_fit_processes']!=2
            or bind(policy['choice_policy']['path'])!=policy['choice_policy']):
        raise ValueError('Original reporting freedom/choice policy changed')
    for name,digest in policy['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered observer source changed: '+name)
    producers={c['id']:c for c in choices['cases']}
    reviews={c['id']:c for c in proof['cases']}
    expected={'K4-native-mix-step-p'+str(i) for i in range(3)}
    if (set(producers)!=expected or set(reviews)!=expected or len(choices['cases'])!=3
            or len(proof['cases'])!=3 or choices['scope']!=proof['scope']):
        raise ValueError('Every registered native point must be preserved and reviewed')
    qualified=[]
    for name in sorted(producers):
        p,r=producers[name],reviews[name]
        guards=p.get('choice_guards',{})
        if (set(guards)!=set(('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction'))
                or any(type(v) is not bool for v in guards.values()) or guards!=r['choice_guards']):
            raise ValueError('Original five independently reviewed choice guards required')
        if (type(p['native_controls_eligible']) is not bool
                or p['native_controls_eligible'] is not choices['scope']['native_controls_eligible'][name]):
            raise ValueError('Native control eligibility differs from verified scope')
        eligible=p['native_controls_eligible'] is True and all(guards.values())
        if (p['eligible_for_matched_TRAIN_observer_calibration'] is not eligible
                or r['eligible_for_matched_TRAIN_observer_calibration'] is not eligible):
            raise ValueError('Native choice feasibility changed after review')
        if eligible:qualified.append(name)
    if not qualified:
        raise ValueError('No choice-qualified point: no observer rescue or human target reconstruction')
    reg,bank,fold,train,native,entries,scope=inputs(policy['choice_policy']['path'],choices['native_bank']['path'])
    if scope!=choices['scope']:
        raise ValueError('Exact source0 TRAIN support, streams or scope changed')
    wrapped=dict(choices,cases=[])
    cells={'K4_W100':dict(task='4class')};rows={'K4_W100':native['reference']};eligible=[]
    for name in sorted(producers):
        cell='K4_STEP'+name.rsplit('p',1)[1]
        cells[cell]=dict(task='4class');rows[cell]=native[name]
        accepted=name in qualified
        if accepted:eligible.append(cell)
        wrapped['cases'].append(dict(cell=cell,reference_cell='K4_W100',
            eligible_for_matched_TRAIN_observer_calibration=accepted,
            native_controls_eligible=producers[name]['native_controls_eligible'],
            choice_guards=producers[name]['choice_guards']))
    needed=['K4_W100',*eligible]
    contexts={'4class':dict(fold=fold,train=train,pilot_TRAIN_signature=scope['pilot_TRAIN_signature'])}
    return policy,wrapped,proof,cells,rows,contexts,eligible,needed
'''


def driver(root):
    raw=(Path(root)/'tools/fit_class_mix_observers.py').read_text(encoding='utf-8-sig')
    node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='prepared')
    original=ast.get_source_segment(raw,node)
    result=raw.replace(original,PREPARED.rstrip())
    edits=(
        ('tools.screen_class_mix_native','tools.screen_class_mix_step_native'),
        ('tools/fit_class_mix_observers.py','tools/fit_class_mix_step_observers.py'),
        ('tools/review_class_mix_observers.py','tools/review_class_mix_step_observers.py'),
        ('tools/screen_class_mix_native.py','tools/screen_class_mix_step_native.py'),
        ('tools/review_class_mix_native_choices.py','tools/review_class_mix_step_native.py'),
        ('CLASS_MIX_OBSERVER','CLASS_MIX_STEP_OBSERVER'),
        ('matched_class_mix_R3_TRAIN_reporter_attempts_v29','matched_native_mix_step_R3_TRAIN_reporter_attempts_v29'),
        ('matched_class_mix_TRAIN_reporting_ledger_v29','matched_native_mix_step_TRAIN_reporting_ledger_v29'),
    )
    for old,new in edits:
        if old not in result:raise ValueError('Preserved reporter source changed')
        result=result.replace(old,new)
    back=result
    for old,new in reversed(edits):back=back.replace(new,old)
    back=back.replace(PREPARED.rstrip(),original)
    def functions(s):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
    if functions(back)!=functions(raw):raise ValueError('Undeclared numeric fitting/watchdog/start/score change')
    return result.encode('utf-8')


def reviewer(root):
    raw=(Path(root)/'tools/review_class_mix_observers.py').read_text(encoding='utf-8-sig')
    return raw.replace('tools.fit_class_mix_observers','tools.fit_class_mix_step_observers').replace(
        'independent_class_mix_ownTRAIN_reporter_comparison_v29',
        'independent_native_mix_step_ownTRAIN_reporter_comparison_v29').encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    for fn,name in ((driver,'tools/fit_class_mix_step_observers.py'),(reviewer,'tools/review_class_mix_step_observers.py')):
        with (root/name).open('xb') as stream:stream.write(fn(root))
