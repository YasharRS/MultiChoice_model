"""Preserve the first failed owner and bind the runtime-verified corrective owner."""
from pathlib import Path

P = Path(__file__).resolve().parent

def main():
    source = (P / 'prepare_post_submission_01.py').read_text()
    changes = {
        'work/W0_native_feedback_R1_owner03/mehrdaddolatabadi/w0-feedback-29c00ce7f5d8/deployment.json':
            'work/W0_native_feedback_R1_owner04/yasharkhiabanian/w0-feedback-49a5b95f7961/deployment.json',
        'job["account"] != "mehrdaddolatabadi"': 'job["account"] != "yasharkhiabanian"',
        'watch_w0_native_feedback_free_owner03.py': 'watch_w0_native_feedback_free_owner04.py',
        'native_study_registration_03.json': 'native_study_registration_04.json',
        'W0_native_feedback_new_owner_packet_review_02/report.json':
            'W0_native_feedback_YPK_packet_review_03/report.json',
        'W0_native_feedback_observer_01/controller.json': 'W0_native_feedback_observer_02/controller.json',
        'W0_native_feedback_finalizer_01': 'W0_native_feedback_finalizer_02',
        'W0_native_feedback_finalization_plan_01.json': 'W0_native_feedback_finalization_plan_02.json',
    }
    for old, new in changes.items():
        assert source.count(old) == 1, (old, source.count(old))
        source = source.replace(old, new)
    scope = dict(__name__='_corrective_post_submission_owner04', __file__=__file__)
    exec(compile(source, str(P / 'prepare_post_submission_01.py') + ':owner04', 'exec'), scope)
    scope['main']()

if __name__ == '__main__':
    main()
