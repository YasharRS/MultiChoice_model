"""Audit the new namespace and certify exact old physical coefficients."""
import hashlib,json
from pathlib import Path

B=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
I=B/'output/filtered_wang_fit_20261118_01_independent'
P=Path(__file__).resolve().parent

def main():
    old=json.loads((P/'preparation_receipt_01.json').read_bytes())['result']['deployment']['path']
    new=json.loads((P/'preparation_receipt_02.json').read_bytes())['result']['deployment']['path']
    old_doc=json.loads(Path(old).read_bytes());new_doc=json.loads(Path(new).read_bytes())
    source=(I/'review_K3_cowdog24_packet_01.py').read_text(encoding='utf8')
    before=Path(old).relative_to(B).as_posix();after=Path(new).relative_to(B).as_posix()
    assert source.count(before)==1
    source=source.replace(before,after)
    assert source.count(old_doc['job']['kernel_slug'])==1
    source=source.replace(old_doc['job']['kernel_slug'],new_doc['job']['kernel_slug'])
    source=source.replace('cowdog24','cowdog24p')
    marker='        native.validate_request(request)\n'
    assert source.count(marker)==1
    addition='''        failed=read(B/'work/K3_cowdog24_R1_01/yasharkhiabanian/t11-cowdog24-b0e8e6d99ed2/deployment.json')['request']
        assert json.dumps(request['class_gain_spec_by_role'],sort_keys=True)==json.dumps(failed['class_gain_spec_by_role'],sort_keys=True)
        assert request['parameters_by_role']==failed['parameters_by_role'] and request['input_identity']==failed['input_identity']
        for role in ('reference','candidate'):
            assert np.asarray(request['class_gain_spec_by_role'][role]['multipliers'],dtype=np.float64).tobytes()==np.asarray(failed['class_gain_spec_by_role'][role]['multipliers'],dtype=np.float64).tobytes()
        assert request['registered_gain_registry_sha256']==native.REGISTRY_SHA256
'''
    source=source.replace(marker,marker+addition)
    marker='        all_uploaded_overlays_exact=True,'
    assert source.count(marker)==1
    source=source.replace(marker,'        exact_failed_attempt_input_physics_and_multiplier_bytes_preserved=True,strict_registered_gain_contract=True,\n'+marker)
    path=I/'review_K3_cowdog24p_packet_01.py'
    compile(source,str(path),'exec')
    with path.open('x',encoding='utf8',newline='\n') as stream:stream.write(source)
    print(json.dumps(dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())))

if __name__=='__main__':main()
