"""Prepare explicit K4 adapters of the independently reviewed K3 observers.

Never edits the sealed K3 producer, reviewer or results. The observation model,
TRAIN/held separation, convergence and arithmetic verification stay intact.
"""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]


def required(text,old,new):
    if old not in text:raise ValueError('Expected reviewed adapter marker: '+old[:80])
    return text.replace(old,new)


def derive(text,kind):
    text=text.replace('behavioral.research.human_native_comparison','behavioral.research.native_link_human_comparison')
    text=text.replace('tools.fit_human_bridge_native','tools.fit_native_link_observers')
    text=text.replace('tools/fit_human_bridge_native.py','tools/fit_native_link_observers.py')
    text=text.replace('behavioral/research/human_native_comparison.py','behavioral/research/native_link_human_comparison.py')
    text=text.replace('tools.review_human_bridge_observers','tools.review_native_link_observers')
    text=text.replace('tools/compare_human_bridge_native.py','tools/compare_native_link_humans.py')
    text=text.replace('human_TRAIN_bridge_native_R1_bank_v1','native_link_K4_full_Wang_R1_bank_v1')
    text=text.replace('tools/collect_human_bridge_native.py','tools/collect_native_link.py')
    text=text.replace('3class','4class').replace('10800','14400').replace('540','720')
    text=text.replace('Three-class','Four-class').replace('threeclass','fourclass')
    text=text.replace('human_bridge_native_ownTRAIN_observers_v1','native_link_K4_ownTRAIN_observers_v1')
    text=text.replace('human_bridge_native_observer_TRAIN_verification_v1','native_link_K4_observer_TRAIN_verification_v1')
    text=text.replace('human_TRAIN_head_native_R1_human_comparison_v1','native_link_K4_native_R1_human_comparison_v1')
    text=text.replace('qualified_ownTRAIN_head_else_matched_reference_R1','qualified_ownTRAIN_native_link_head_else_matched_reference_R1')
    if kind=='fit':
        text=required(text,'Only the four preregistered contexts required','All ten preregistered K4 contexts required')
        text=required(text,"calibrate_train(train,nf,3,fold","calibrate_train(train,nf,4,fold")
        text=required(text,"new_process_seconds={'4class':sum(a['process_seconds'] for a in attempts),'4class':0.}","new_process_seconds={'3class':0.,'4class':sum(a['process_seconds'] for a in attempts)}")
        text=required(text,"worker_watchdog_seconds=1200,held_evaluation_performed=False","worker_watchdog_seconds=reg['worker_watchdog_seconds'],held_evaluation_performed=False")
        text=required(text,"stdout=f,stderr=subprocess.STDOUT,timeout=1200)","stdout=f,stderr=subprocess.STDOUT,timeout=reg['worker_watchdog_seconds'])")
        # Bind the unchanged implementation behind the K4 policy wrapper too.
        text=required(text,"'behavioral/research/pooled_observation.py','behavioral/research/pooled_confidence_support.py',","'behavioral/research/human_native_comparison.py','behavioral/research/pooled_observation.py','behavioral/research/pooled_confidence_support.py',")
    elif kind=='review':
        text=required(text,'make_target(train,3,','make_target(train,4,')
        text=required(text,'make_native(native,3)','make_native(native,4)')
        text=required(text,'if len(reuses)!=6 or len(checked)+len(invalid)!=28:','if len(reuses)!=0 or len(checked)+len(invalid)!=40:')
    elif kind=='compare':
        for old,new in [('make_target(held,3,','make_target(held,4,'),('choice_record(held,nv,3,','choice_record(held,nv,4,'),
            ('make_native(nv,3)','make_native(nv,4)'),("validation=value),3)","validation=value),4)"),
            ('summarize_records(values,3)','summarize_records(values,4)'),('summarize_records(controls,3)','summarize_records(controls,4)'),
            ('reshape(5,3,5)','reshape(5,4,6)'),('xticks=range(5)','xticks=range(6)'),('yticks=range(3)','yticks=range(4)'),
            ('for i in range(3):','for i in range(4):'),('for j in range(5):','for j in range(6):')]:text=required(text,old,new)
    else:raise ValueError('Unknown adapter')
    return text


def prepare():
    pairs=(('fit','tools/fit_human_bridge_native.py','tools/fit_native_link_observers.py'),
        ('review','tools/review_human_bridge_observers.py','tools/review_native_link_observers.py'),
        ('compare','tools/compare_human_bridge_native.py','tools/compare_native_link_humans.py'))
    proofs=[]
    for kind,parent,target in pairs:
        p=ROOT/parent;t=ROOT/target
        if t.exists():raise FileExistsError('Never overwrite a prepared observation adapter')
        raw=derive(p.read_text(encoding='utf-8'),kind);compile(raw,str(t),'exec');t.write_text(raw,encoding='utf-8')
        proofs.append(dict(kind=kind,parent=parent,parent_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),target=target,target_sha256=hashlib.sha256(t.read_bytes()).hexdigest()))
    return proofs


if __name__=='__main__':print(json.dumps(prepare()))
