"""Localize the completed negative intervention without selecting another weight."""
import hashlib,json
from pathlib import Path
B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O=B/'output/filtered_wang_fit_20261118_01';I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def pin(p):
    p=Path(p).resolve();d=p.read_bytes();return dict(path=str(p),sha256=hashlib.sha256(d).hexdigest(),bytes=len(d))
def main():
    old=I/'localize_actual_K3_tau24_R1_01.py';source=old.read_text()
    source=source.replace('actual_K3_tau24_R1_change_localization_v1','actual_K3_gain24_R1_change_localization_v1')
    source=source.replace('shared_log_gain_descent_direction_only=direction','centered_negative_marginal_bias_not_a_cost_descent_direction=direction')
    before='The tau change is a paired native intervention. No claim that latency alone mediates its effects; changing tau changes the recurrent trajectory.'
    after='This shared class-strength vector is a paired native intervention at identical tau24. Marginal-bias sign feedback worsened actual accuracy; that sign is not a circuit gradient. Do not infer that all shared-weight models fail or automatically apply the newly printed bias sign.'
    assert source.count(before)==1;source=source.replace(before,after)
    path=I/'localize_actual_K3_gain24_R1_01.py';compile(source,str(path),'exec')
    with path.open('x',encoding='utf8',newline='\n') as f:f.write(source)
    reg=read(I/'K3_half_tau24_change_localization_registration_01.json')
    review=pin(O/'K3_gain24_independent_review_01/report.json');bank=read(read(review['path'])['verified_bank']['path'])
    reg.update(source=pin(path),native_review=review,
        pins=[review,read(review['path'])['verified_bank'],bank['target']],
        output=str(O/'K3_gain24_change_localization_01'),no_new_parameter_or_mapping_selection=True)
    regpath=P/'change_localization_registration_01.json'
    with regpath.open('x',encoding='utf8',newline='\n') as f:json.dump(reg,f,indent=2);f.write('\n')
    print(json.dumps(pin(regpath)))
if __name__=='__main__':main()
