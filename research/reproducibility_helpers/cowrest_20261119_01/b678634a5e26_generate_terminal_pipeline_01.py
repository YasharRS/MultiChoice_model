"""Prepare unique backup, terminal collection and independent review interfaces."""
from pathlib import Path
import ast,hashlib,json
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
P=Path(__file__).resolve().parent;K=B/'work/K3_CowHorse_feature_01'
def pin(p):
    raw=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
def one(s,a,b):assert s.count(a)==1,(a[:90],s.count(a));return s.replace(a,b)
def save(p,s):
    ast.parse(s)
    with p.open('x',encoding='utf8',newline='\n') as f:f.write(s)
    return pin(p)
def main():
    sources=[]
    old=R/'tools/watch_shared_K3_cowhorse_pair.py';s=old.read_text(encoding='utf8').replace('shared_K3_cowhorse_pair_native_request_v1','shared_W0_CowRest_connector_native_request_v1').replace('CowHorse_pair_backup_observer_v1','W0_CowRest_backup_observer_v1')
    sources.append(save(R/'tools/watch_shared_W0_CowRest_wang.py',s))
    old=R/'tools/finalize_shared_K3_cowhorse_pair.py';s=old.read_text(encoding='utf8').replace('shared_K3_cowhorse_pair','shared_W0_CowRest_wang').replace('shared_CowHorse_pair','shared_W0_CowRest')
    collect_line=next(line for line in s.splitlines() if line.strip().startswith('collect=['))
    s=one(s,collect_line,"        collect=[reg['numerical_python'],'-B',str(Path(reg['repo'])/'tools/collect_shared_W0_CowRest_wang.py'),'--base-repo',reg['approved_repo'],'--deployment',reg['deployment']['path'],'--inventory',str(frozen),'--output',str(bank.parent)]")
    s=one(s,"            scope_review=bank.with_name('globalgain_collector_scope.json');assert scope_review.is_file()",
        "            scope_review=output/'collection_scope.json'\n"
        "            scores={r['role']:read(r['score']['path']) for r in result['records']}\n"
        "            save(scope_review,dict(schema='W0_CowRest_native_collection_scope_v1',status='full_native_bank_scored_pending_independent_review',\n"
        "                native_bank=pin(bank),J_reference=scores['reference']['objective']['J'],J_candidate=scores['candidate']['objective']['J'],\n"
        "                five_guard_deltas=result['five_guard_deltas'],all_five_point_guards_nonworse=result['all_five_point_guards_nonworse'],\n"
        "                full_images_per_role=720,repeats=[0],input_head_only_change=True,accepted=False))")
    sources.append(save(R/'tools/finalize_shared_W0_CowRest_wang.py',s))
    old=K/'finish_independent_actual_CowHorse_review_01.py';s=old.read_text(encoding='utf8').replace('K3_CowHorse_feature','W0_CowRest')
    sources.append(save(P/'finish_independent_actual_W0_CowRest_review_01.py',s))
    old=K/'freeze_terminal_CowHorse_review_01.py';s=old.read_text(encoding='utf8').replace('K3_CowHorse_feature','W0_CowRest').replace('shared_K3_cowhorse_pair_verified_native_bank_v1','shared_W0_CowRest_verified_native_bank_v1')
    s=one(s,"[plan['source'],plan['collector'],plan['registered_gain_registry'],*plan['pins']]","[plan['source'],plan['collector'],*plan['pins']]")
    sources.append(save(P/'freeze_terminal_W0_CowRest_review_01.py',s))
    with (P/'terminal_pipeline_sources_01.json').open('x',encoding='utf8',newline='\n') as f:json.dump(dict(sources=sources,submissions=0,accepted=False),f,indent=2);f.write('\n')
    print(json.dumps(dict(sources=sources,source_syntax_valid=True)))
if __name__=='__main__':main()
