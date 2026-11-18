"""Audit the same frozen half-head at three actual paired seeds, without refits.

Reuses the original full raw-activity, controls, source, and CPU/CUDA auditors.
Only repeat-dependent counts/iteration and the strict R3 input contract change.
"""
from __future__ import annotations
import argparse,hashlib,inspect,json,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import collect_shared_rank_one_wang as original
from tools import review_shared_rank_one_wang_native as raw_core
from tools import shared_rank_one_wang_R3_native as native
from tools.prepare_shared_K3_half_R3 import support,replace,pin,read


def verify_R3_streams(rows,plan,repeats):
    native.require(repeats==[0,1,2],"Exactly the three registered repetitions required")
    expected={(rep,item['index']):(plan['repeats'][rep]['seed'],slot)
        for rep in repeats for batch in plan['repeats'][rep]['batches']
        for slot,item in enumerate(batch['items'] if isinstance(batch,dict) else batch) if item is not None}
    native.require(len(rows)==len(expected)==1620 and len({(r['repeat'],r['index']) for r in rows})==1620
        and {(r['repeat'],r['index']) for r in rows}=={(rep,i) for rep in repeats for i in range(540)}
        and len({plan['repeats'][rep]['seed'] for rep in repeats})==3
        and all((r['native_seed'],r['slot'])==expected[r['repeat'],r['index']] for r in rows),
        "Full540 x three actual independent master-seed/slot streams required")


def repeated_raw_core():
    source=inspect.getsource(raw_core.raw_trial_core)
    changes=[('request["repeat_ids"]==[0]','request["repeat_ids"]==[0,1,2]'),
        ('required_seeds={plan["repeats"][0]["seed"]}','required_seeds={r["seed"] for r in plan["repeats"] if r["repeat"] in (0,1,2)}'),
        ('parameters,(0,),"all"','parameters,(0,1,2),"all"'),
        ('len(arm["controls"])==1','len(arm["controls"])==3'),
        ('job["geometry"],(0,))','job["geometry"],(0,1,2))'),
        ('verify_streams(rows,plan,[0])','verify_streams(rows,plan,[0,1,2])')]
    for a,b in changes:source=replace(source,a,b)
    old='''        prefix=f"wang_fit/native/trials/{physical}/repeat-00/"
        names={name for name in archive.verified if name.startswith(prefix)}
        required={prefix+f"batch-{i:04d}/verified.json" for i in range(27)}
        required.update(prefix+f"control-{i}/verified.json" for i in range(2))
'''
    new='''        prefixes=[f"wang_fit/native/trials/{physical}/repeat-{rep:02d}/" for rep in (0,1,2)]
        names={name for name in archive.verified if any(name.startswith(prefix) for prefix in prefixes)}
        required={prefix+f"batch-{i:04d}/verified.json" for prefix in prefixes for i in range(27)}
        required.update(prefix+f"control-{i}/verified.json" for prefix in prefixes for i in range(2))
'''
    source=replace(source,old,new)
    ns=dict(raw_core.__dict__,verify_streams=verify_R3_streams);exec(compile(source,__file__+':R3_raw_core','exec'),ns)
    return ns['raw_trial_core'],source


def collector(half):
    assert pin(original.__file__)['sha256']=='e8344fe63b55cea55d8ccfba938aa08f18299260a4c95b5fc530b5589fc12404'
    assert pin(raw_core.__file__)['sha256']=='f21ba5d6b83267a5eb654d93a7b2d58a410bbf7d2a041a4a75b457cbbe24504c'
    raw,raw_source=repeated_raw_core()
    core=SimpleNamespace(**dict(raw_core.__dict__,load_export=half.load_half_export,raw_trial_core=raw,verify_streams=verify_R3_streams))
    ns=dict(original.__dict__,__file__=__file__,native=native,core=core,BANK_SCHEMA='shared_K3_connector_verified_native_R3_bank_v1')
    sources={}
    for name,value in original.__dict__.items():
        if not inspect.isfunction(value) or value.__module__!=original.__name__:continue
        src=inspect.getsource(value)
        if name=='expected_overlay':
            src=replace(src,'    return result\n','    result["tools/shared_rank_one_wang_native.py"]=(ROOT/"tools/shared_rank_one_wang_R3_native.py").read_bytes()\n'
                '    result["tools/shared_rank_one_wang_hosted_entry.py"]=(ROOT/"tools/shared_rank_one_wang_R3_hosted_entry.py").read_bytes()\n'
                '    return result\n')
            src=replace(src,'total_data_batches=54','total_data_batches=162')
        if name=='references':
            src=replace(src,'rows=[x for x in found[0]["rebuilt"]["rows"] if x["repeat"]==0]',
                'rows=[x for x in found[0]["rebuilt"]["rows"] if x["repeat"] in (0,1,2)]')
            src=replace(src,'core.verify_streams(rows,ctx["inputs"]["plan"],[0])','core.verify_streams(rows,ctx["inputs"]["plan"],[0,1,2])')
        if name=='collect':
            for a,b in [('len(result["proof_names"])==29 and len(result["rows"])==540','len(result["proof_names"])==87 and len(result["rows"])==1620'),
                ('result["protocol"],(0,),"all"','result["protocol"],(0,1,2),"all"'),
                ('repeat_ids=[0],task="3class"','repeat_ids=[0,1,2],task="3class"'),
                ('actual_R1_only_no_paired_uncertainty=True','actual_R1_only_no_paired_uncertainty=False'),
                ('R3_R10_and_final_controls_still_required=True','R10_and_final_controls_still_required=True'),
                ('complete_27_DATA_plus_two_nominal_controls=True','complete_81_DATA_plus_six_nominal_controls=True'),
                ('fresh_working_R0_replay_verified=True','fresh_working_R3_replay_verified=True')]:src=replace(src,a,b)
            src=src.replace('archived_original_neutral_R0','archived_original_neutral_R3')
            src=replace(src,'Only registered repeat0 is measured. Reused seed/slot streams across image schedules do not make540independent neural circuits.',
                'Three registered master seeds are measured; repeated seed/slot streams across images do not make540independent neural circuits. Repeat0replay is not a fourth observation.')
        if name=='compare':src=src.replace('actual_R1_J_improved','actual_R3_J_improved')
        sources[name]=src;exec(compile(src,__file__+':'+name,'exec'),ns)
    ns['verify_bootstrap']=half.verify_half_bootstrap
    return ns,sources,raw_source


def collect(base_repo,deployment,inventory,output,half_support):
    half=support(half_support);namespace,sources,raw_source=collector(half)
    base_receipt=namespace['collect'](Path(base_repo),Path(deployment),Path(inventory),Path(output))
    bank=read(base_receipt['path']);target=read(bank['target']['path']);offset=.59814051609296
    from tools.advance_intrinsic_filtered_wang import paired_review
    candidate=read(bank['records'][1]['endpoints']['path']);working=read(bank['records'][0]['endpoints']['path'])
    neutral=read(bank['archived_reference_provenance']['original_neutral']['endpoints']['path'])
    assert {r['repeat'] for r in neutral}=={0,1,2} and len(neutral)==1620
    review={name:paired_review(target,candidate,reference,offset) for name,reference in [('paired_working_reference',working),('original_neutral_reference',neutral)]}
    qualified=all(r['bridge_stage_qualified'] for r in review.values())
    qualification=dict(schema='fixed_half_K3_paired_R3_dual_reference_review_v1',verified_native_bank=base_receipt,
        reference_and_candidate_input_manifest=bank['input_manifest'],amplitude=.5,repeat_ids=[0,1,2],
        reviews=review,eligible_for_independent_promotion_review=qualified,independent_review_still_required=True,
        final_R10_still_required=True,final_identity_locked=False,accepted=False,source=pin(__file__),
        generated_raw_core_sha256=hashlib.sha256(raw_source.encode()).hexdigest(),
        generated_collector_functions_sha256={name:hashlib.sha256(src.encode()).hexdigest() for name,src in sources.items()})
    q=Path(output)/'paired_R3_qualification.json'
    with q.open('x',encoding='utf8') as f:json.dump(qualification,f,indent=2);f.write('\n')
    return dict(verified_bank=base_receipt,paired_R3_qualification=pin(q),eligible_for_independent_promotion_review=qualified)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base-repo','deployment','inventory','output','half-support'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(collect(a.base_repo,a.deployment,a.inventory,a.output,a.half_support)))
if __name__=='__main__':main()
