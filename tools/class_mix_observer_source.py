"""Keep the qualified reporter/search logic; replace only the guarded data adapter."""
import ast
from pathlib import Path


PREPARED = '''def prepared(policy_path,choices_path,review_path):
    policy=read(policy_path);choices=read(choices_path);proof=read(review_path)
    if (proof['status']!='verified' or proof['producer']!=bind(choices_path)
            or proof['registration']!=policy['choice_policy']
            or choices['registration']!=policy['choice_policy']):
        raise ValueError('Independent registered class-mix choice review required')
    if (choices.get('eligible_for_matched_TRAIN_observer_calibration') is not True
            or proof.get('eligible_for_matched_TRAIN_observer_calibration') is not True
            or choices.get('native_controls_eligible') is not True
            or proof.get('scope',{}).get('native_controls_eligible') is not True
            or set(choices.get('choice_guards',{}))!=set(('choice_jsd','accuracy_mae','max_response_bias','tie_fraction','timeout_fraction'))
            or proof['choice_guards']!=choices['choice_guards']
            or not all(v is True for v in choices['choice_guards'].values())):
        raise ValueError('Failed native choice/control guard: no observer rescue or human-data parsing')
    if bind(policy['choice_policy']['path'])!=policy['choice_policy']:
        raise ValueError('Registered choice policy changed')
    if policy['primary_confidence']!='M1' or policy['max_fit_processes']!=2:
        raise ValueError('Equal reporting freedom changed')
    for name,digest in policy['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Registered observer source changed: '+name)
    reg,bank,fold,train,native,scope=inputs(policy['choice_policy']['path'],choices['native_bank']['path'])
    if (scope['pilot_TRAIN_signature']!=choices['pilot_TRAIN_signature']
            or proof['native_bank']!=choices['native_bank']
            or scope['candidate']!=choices['candidate']):
        raise ValueError('Exact ownTRAIN/native identity changed')
    wrapped=dict(choices,cases=[dict(cell='K4_MIX',reference_cell='K4_W100',
        eligible_for_matched_TRAIN_observer_calibration=True,native_controls_eligible=True,
        choice_guards=choices['choice_guards'])])
    cells={name:dict(task='4class') for name in ('K4_MIX','K4_W100')}
    rows={'K4_MIX':native['candidate'],'K4_W100':native['reference']}
    contexts={'4class':dict(fold=fold,train=train,pilot_TRAIN_signature=scope['pilot_TRAIN_signature'])}
    return policy,wrapped,proof,cells,rows,contexts,['K4_MIX'],['K4_MIX','K4_W100']
'''


def driver(root):
    raw = (Path(root)/'tools/fit_nmda_charge_observers.py').read_text(encoding='utf-8-sig')
    parsed = ast.parse(raw)
    old = next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='prepared')
    original = ast.get_source_segment(raw,old)
    result = raw.replace(original,PREPARED.rstrip())
    edits = (
        ('tools.screen_nmda_charge_choices', 'tools.screen_class_mix_native'),
        ('tools/fit_nmda_charge_observers.py', 'tools/fit_class_mix_observers.py'),
        ('tools/review_nmda_charge_observers.py', 'tools/review_class_mix_observers.py'),
        ('tools/screen_nmda_charge_choices.py', 'tools/screen_class_mix_native.py'),
        ('tools/review_nmda_charge_choices.py', 'tools/review_class_mix_native_choices.py'),
        ('NMDA_OBSERVER', 'CLASS_MIX_OBSERVER'),
        ('matched_NMDA_R3_TRAIN_reporter_attempts_v29', 'matched_class_mix_R3_TRAIN_reporter_attempts_v29'),
        ('matched_NMDA_TRAIN_reporting_ledger_v29', 'matched_class_mix_TRAIN_reporting_ledger_v29'),
    )
    for before,after in edits:
        if before not in result:raise ValueError('Retained reporter source changed: '+before)
        result=result.replace(before,after)
    back=result
    for before,after in reversed(edits):back=back.replace(after,before)
    back=back.replace(PREPARED.rstrip(),original)
    def functions(s):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
    if functions(back)!=functions(raw):raise ValueError('Undeclared fitter/watchdog/search change')
    return result.encode('utf-8')


def reviewer(root):
    raw=(Path(root)/'tools/review_nmda_charge_observers.py').read_text(encoding='utf-8-sig')
    return raw.replace('tools.fit_nmda_charge_observers','tools.fit_class_mix_observers').replace(
        'independent_NMDA_ownTRAIN_reporter_comparison_v29',
        'independent_class_mix_ownTRAIN_reporter_comparison_v29').encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    for fn,path in ((driver,'tools/fit_class_mix_observers.py'),(reviewer,'tools/review_class_mix_observers.py')):
        with (root/path).open('xb') as f:f.write(fn(root))
