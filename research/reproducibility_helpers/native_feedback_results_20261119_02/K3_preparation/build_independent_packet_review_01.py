"""Retain the concrete packet audit and check the full bootstrap before upload."""
import hashlib
import json
from pathlib import Path

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
I = B/'output/filtered_wang_fit_20261118_01_independent'
P = Path(__file__).resolve().parent

def main():
    prepared = json.loads((P/'preparation_receipt_01.json').read_bytes())
    path = Path(prepared['result']['deployment']['path'])
    doc = json.loads(path.read_bytes())
    source = (I/'review_K3_gain24_packet_01.py').read_text(encoding='utf8')
    old_path = 'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'
    assert source.count(old_path) == 1
    source = source.replace(old_path, path.relative_to(B).as_posix())
    old_ref = 'yasharkhiabanian/t11-gain24-7f6d2b8da15b'
    assert source.count(old_ref) == 1
    source = source.replace(old_ref, doc['job']['kernel_slug']).replace('gain24','cowdog24')
    marker = '        half.verify_half_bootstrap(deploy,doc,uploaded,inputs)\n'
    assert source.count(marker) == 1
    source = source.replace(marker, marker+'''        namespace['verify_bootstrap'](deploy,doc,uploaded,inputs)
        assert request['class_gain_spec_by_role']['reference']['multipliers'][2]==request['class_gain_spec_by_role']['candidate']['multipliers'][2]
        # Prevent accidentally sending a point already present under any true
        # measured3class bank. A hit requires identity reconciliation first.
        examined=[]
        for bank_path in (B/'output/filtered_wang_fit_20261118_01').rglob('verified_bank.json'):
            if any('test' in part.lower() for part in bank_path.parts):continue
            previous=read(bank_path)
            if 'records' not in previous:continue
            examined.append(str(bank_path))
            for row in previous['records']:
                assert not(row.get('intrinsic_parameters')==request['parameters_by_role']['candidate'] and row.get('class_gain_spec')==request['class_gain_spec_by_role']['candidate']), 'Prior matching physical gain point needs identity reconciliation'
''')
    marker = '        all_uploaded_overlays_exact=True,'
    assert source.count(marker) == 1
    source = source.replace(marker, '''        complete_bootstrap_and_embedded_package_match=True,Horse_physical_multiplier_bit_unchanged=True,
        prior_bank_metadata_files_examined=len(examined),prior_duplicate_point_found=False,
'''+marker)
    destination = I/'review_K3_cowdog24_packet_01.py'
    compile(source, str(destination), 'exec')
    with destination.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(source)
    print(json.dumps(dict(source=str(destination),sha256=hashlib.sha256(destination.read_bytes()).hexdigest())))

if __name__ == '__main__':
    main()
