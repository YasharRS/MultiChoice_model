"""Guarded source derivations; preserve all closed population-gain producers."""
from pathlib import Path
from tools.recurrence_image_sources import edited


def plan(root):
    raw=(root/'behavioral/research/population_gain_plan.py').read_text(encoding='utf-8')
    start=raw.index('def population_weights(');stop=raw.index('def candidate(',start)
    raw=raw[:start]+raw[stop:]
    return edited(raw,[
        ('persistent_population_common_gain_source0_TRAIN_R3_v30','locked_log_gain_source0_confirmation_R3_v30',1),
        ('population_common_gain_source0_TRAIN_R3_images','locked_log_gain_source0_confirmation_R3_images',1),
        ('two_gpu_population_common_gain_frozen_input_v30','two_gpu_locked_log_gain_confirmation_v30',1),
        ('FRACTIONS = (.25, .5, 2.)','FRACTIONS = (.5, 1.25, 2.)',1),
        ('gain_fraction not in FRACTIONS or task not in HEADS',"gain_fraction not in FRACTIONS or task != '3class'",1),
        ('persistent_population_common_gain_native_component','locked_log_gain_or_constant_mean_confirmation',1),
        ("'One virtual person keeps one class-common gain across all images/noises. Task-specific distribution; no individual fitting.'",
         "'Locked K3 log-symmetric law versus constant arithmetic mean; pooled law does not identify person/trial persistence. No distribution parameter fitting in this stage.'",1),
        ("'Population mixture E[gain_fraction]=1; individual components intentionally have different mean drive.'",
         "'Locked alpha1: equal .5/2 masses,mean1.25;separateconstant1.25 control. Each actual trajectory has one common class gain; no image normalization.'",1),
        ("'Source0 ownTRAIN pilot/R3 components, not an original outer-fold test, selected identity or R10.'",
         "'Only complementary source0 TRAIN components plus fullTRAIN meancontrol; R3 not finalR10. No outer-held outcomes.'",1),
        ('source0_persistent_common_gain_components_R3','source0_locked_log_gain_confirmation_R3',1),
        ('current_population_gain_v30','current_log_gain_confirmation_v30',1),
        ("job['population_gain_design']","job['log_gain_design']",1),
    ])


def worker(root):
    raw=(root/'behavioral/research/population_gain_gpu.py').read_text(encoding='utf-8')
    return edited(raw,[('behavioral.research.population_gain_plan','behavioral.research.log_gain_confirmation_plan',2),
        ('two_gpu_population_common_gain_frozen_input_v30','two_gpu_locked_log_gain_confirmation_v30',1),
        ('population_gain_default_circuit_v30','log_gain_confirmation_default_circuit_v30',2)])


def validation(root):
    raw=(root/'behavioral/research/population_gain_validation.py').read_text(encoding='utf-8')
    return edited(raw,[('behavioral.research.population_gain_gpu','behavioral.research.log_gain_confirmation_gpu',1),
        ('behavioral.research.population_gain_plan','behavioral.research.log_gain_confirmation_plan',1)])


def collector(root):
    raw=(root/'tools/collect_population_gain.py').read_text(encoding='utf-8')
    return edited(raw,[('behavioral.research.population_gain_plan','behavioral.research.log_gain_confirmation_plan',1),
        ('behavioral.research.population_gain_validation','behavioral.research.log_gain_confirmation_validation',1),
        ('tools.population_gain_api','tools.log_gain_native_api',1),
        ("len(manifest['jobs'])==6,'All six registered persistent-gain components required'",
         "len(manifest['jobs'])==3,'All three locked K3 log-gain/mean-control components required'",1),
        ("job['population_gain_design']","job['log_gain_design']",1),
        ('verified_persistent_population_gain_component_R3_v30','verified_locked_log_gain_confirmation_components_R3_v30',1)])


def preflight(root):
    raw=(root/'tools/preflight_population_gain.py').read_text(encoding='utf-8')
    start=raw.index("    for family in ('moderate','wide'):")
    stop=raw.index('    result=dict(',start)
    raw=raw[:start]+raw[stop:]
    return edited(raw,[('tools.population_gain_api','tools.log_gain_native_api',1),
        ('behavioral.research.population_gain_plan','behavioral.research.log_gain_confirmation_plan',2),
        ('DATA_PHASE,population_weights','DATA_PHASE',1),
        ("len(manifest['jobs'])!=6 or len({j['account'] for j in manifest['jobs']})!=6",
         "len(manifest['jobs'])!=3 or len({j['account'] for j in manifest['jobs']})!=3",1),
        ("job['population_gain_design']","job['log_gain_design']",1),
        ("job['current_population_gain_v30']","job['current_log_gain_confirmation_v30']",1),
        ('behavioral.research.population_gain_gpu','behavioral.research.log_gain_confirmation_gpu',1),
        ('behavioral.research.population_gain_validation','behavioral.research.log_gain_confirmation_validation',1),
        ("len(sources)!=10*job['n_choices'] or len(ids)!=50*job['n_choices']",
         "len(sources)!=(54 if spec['gain_fraction']!=1.25 else 84) or len(ids)!=(270 if spec['gain_fraction']!=1.25 else 420)",1),
        ('independent_six_account_persistent_gain_input_preflight_v30','independent_locked_log_gain_confirmation_input_preflight_v30',1)])


def controller(root):
    raw=(root/'tools/monitor_population_gain.py').read_text(encoding='utf-8')
    return edited(raw,[('population_gain_controller','log_gain_confirmation_controller',2),
        ("len(manifest['jobs'])!=6","len(manifest['jobs'])!=3",1),
        ('tools/collect_population_gain.py','tools/collect_log_gain_confirmation.py',1),
        ('population_gain_native_bank_verified','log_gain_confirmation_native_bank_verified',1),
        ('awaiting_registered_innerTRAIN_population_weights_and_choice_guards','awaiting_locked_weight_fullTRAIN_and_equal_path_confirmation',1)])


def materialize(root):
    root=Path(root)
    names={'behavioral/research/log_gain_confirmation_plan.py':plan,
        'behavioral/research/log_gain_confirmation_gpu.py':worker,
        'behavioral/research/log_gain_confirmation_validation.py':validation,
        'tools/collect_log_gain_confirmation.py':collector,
        'tools/preflight_log_gain_confirmation.py':preflight,
        'tools/monitor_log_gain_confirmation.py':controller}
    for name,function in names.items():
        value=function(root);path=root/name
        if path.exists() and path.read_bytes()!=value:raise ValueError('Preserve immutable source '+name)
        if not path.exists():path.write_bytes(value)


if __name__=='__main__':materialize(Path(__file__).resolve().parents[1])
