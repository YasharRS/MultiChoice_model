"""Keep every packet test and additionally prove owner-only transport changes."""
import hashlib,json
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    old=I/'review_W0_feedback_packet_01.py';source=old.read_text()
    assert source.count("=='aahm18766'")==1
    source=source.replace("=='aahm18766'","=='mehrdaddolatabadi'")
    marker='        request=json.loads(overlay[\'accuracy_dt_native_request.json\'])\n'
    assert source.count(marker)==1
    extra="""        previous_doc=checked(reg['old_unsubmitted_deployment'])
        previous_overlay=audit.verified_uploaded_overlay(previous_doc)
        assert set(previous_overlay)==set(overlay)
        for name in overlay:
            if name!='adaptive_execution_binding.json':assert overlay[name]==previous_overlay[name],name
        old_binding=json.loads(previous_overlay['adaptive_execution_binding.json'])
        new_binding=json.loads(overlay['adaptive_execution_binding.json'])
        assert {k:v for k,v in old_binding.items() if k!='ref'}=={k:v for k,v in new_binding.items() if k!='ref'}
"""
    source=source.replace(marker,extra+marker)
    path=I/'review_W0_feedback_new_owner_packet_02.py';compile(source,str(path),'exec')
    with path.open('x',encoding='utf8',newline='\n') as f:f.write(source)
    before=read(P/'packet_review_registration_01.json')
    new=read(P/'native_preparation_receipt_03.json')['result']
    olddep=before['deployment'];newdep=pin(new['deployment']['path']);study=pin(P/'native_study_registration_03.json')
    reg=dict(before,source=pin(path),deployment=newdep,study=study,old_unsubmitted_deployment=olddep,
        pins=[newdep,study,olddep,before['prior_actual_preparation'],pin(P/'native_preparation_receipt_03.json')],
        output=str(O/'W0_native_feedback_new_owner_packet_review_02'),unchanged_physics_packet_review_source=pin(old))
    regpath=P/'new_owner_packet_review_registration_02.json'
    with regpath.open('x',encoding='utf8',newline='\n') as f:json.dump(reg,f,indent=2);f.write('\n')
    print(json.dumps(pin(regpath)))
if __name__=='__main__':main()
