"""Keep all packet checks and the exact owner-only overlay comparison."""
import hashlib,json
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    previous=I/'review_W0_feedback_new_owner_packet_02.py';source=previous.read_text()
    assert source.count("=='mehrdaddolatabadi'")==1
    source=source.replace("=='mehrdaddolatabadi'","=='yasharkhiabanian'")
    path=I/'review_W0_feedback_YPK_packet_03.py';compile(source,str(path),'exec')
    with path.open('x',encoding='utf8',newline='\n') as f:f.write(source)
    before=read(P/'new_owner_packet_review_registration_02.json')
    new=read(P/'native_preparation_receipt_04.json')['result']
    reg=dict(before,source=pin(path),deployment=pin(new['deployment']['path']),study=pin(P/'native_study_registration_04.json'),
        pins=[pin(new['deployment']['path']),pin(P/'native_study_registration_04.json'),before['old_unsubmitted_deployment'],before['prior_actual_preparation'],pin(P/'native_preparation_receipt_04.json')],
        output=str(O/'W0_native_feedback_YPK_packet_review_03'),unchanged_numeric_review_source=pin(previous))
    regpath=P/'YPK_packet_review_registration_03.json'
    with regpath.open('x',encoding='utf8',newline='\n') as f:json.dump(reg,f,indent=2);f.write('\n')
    print(json.dumps(pin(regpath)))
if __name__=='__main__':main()
