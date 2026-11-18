"""Correct terminal display from independently verified coverage, without API calls."""
import hashlib
import json
from pathlib import Path

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
O = B / 'output/filtered_wang_fit_20261118_01'
I = B / 'output/filtered_wang_fit_20261118_01_independent'

def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

def main():
    old = I / 'serve_reviewed_native_portal_04.py'
    new = I / 'serve_reviewed_native_portal_05.py'
    source = old.read_text(encoding='utf8')
    anchor = '    return state\ndef main():'
    assert source.count(anchor) == 1
    addition = '''    for spec in configuration.get('independently_reviewed_gain24_R1_jobs', []):
        report=checked(spec['review']);bank=checked(report['verified_bank'])
        inventory=checked(bank['inventory']);deployment=checked(bank['deployment'])
        assert report['status']=='passed' and report['files_rehashed']==370
        assert report['images_per_arm']==540 and report['DATA_paths']==1080 and report['repeats']==[0]
        assert report['full_raw_auditor_replayed_per_role'] and report['independent_reference_array_comparison']['array_comparisons']==351
        assert inventory['session_status']=='COMPLETE' and inventory['backup_complete']
        assert inventory['ref']==spec['ref']==deployment['job']['kernel_slug'] and inventory['version_number']==1
        for account in state['accounts']:
            for row in account.get('jobs', []):
                if row['ref']==spec['ref']:
                    assert row['status']=='COMPLETE'
                    row['batches']=dict(done=54,total=54,percent=100.,source='independent_full_native_R1_coverage_review')
                    row['stage']='کامل و بررسی‌شده؛ هزینه۱۲٫۸٪ بدتر؛ ارتقا نیافت.'
                    row['scientific_review']=dict(review=spec['review'],accepted=False,
                        J_reduction_percent=report['reduction_J_percent'],
                        all_five_choice_guards_passed=False,actual_R1_only=True)
    return state

def main():'''
    source = source.replace(anchor, addition)
    compile(source, str(new), 'exec')
    with new.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(source)
    config_path = O / 'local_observer_portal_configuration_07.json'
    config = json.loads(config_path.read_bytes())
    assert 'independently_reviewed_gain24_R1_jobs' not in config
    config['independently_reviewed_gain24_R1_jobs'] = [dict(
        ref='yasharkhiabanian/t11-gain24-7f6d2b8da15b',
        review=pin(O / 'K3_gain24_independent_review_01/report.json'))]
    temp = config_path.with_suffix('.display-pending.json')
    temp.write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    temp.replace(config_path)
    print(json.dumps(dict(source=pin(new), source_predecessor=pin(old), API_calls=0,
        full_coverage_comes_from_independent_raw_review=True)))

if __name__ == '__main__':
    main()
