"""Add the audited W0 feedback result to the existing exact-observer portal."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from http.server import ThreadingHTTPServer

PREVIOUS = Path(__file__).with_name('serve_reviewed_native_portal_05.py')
assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest() == '17854780221f6aea86a76a681bc6034577fb4def00233bcede58640f4fc819ba'
spec = importlib.util.spec_from_file_location('_retained_portal05', PREVIOUS)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)


def refresh(baseline, configuration, gate):
    state = previous.refresh(baseline, configuration, gate)
    for item in configuration.get('independently_reviewed_feedback_R1_jobs', []):
        report = previous.checked(item['review'])
        assert report['schema'] == 'independent_actual_W0_NMDA_shared_gain_feedback_R1_review_v1'
        assert report['status'] == 'passed' and report['files_rehashed'] == 402
        assert report['images_per_arm'] == 720 and report['DATA_paths'] == 1440
        assert report['actual_repeats'] == [0] and report['proof_counts'] == dict(DATA=72, control=4)
        assert report['full_raw_auditor_replayed_in_RAM'] and report['reference_array_replay']['all_raw_reference_arrays_exact']
        bank = previous.checked(report['verified_bank'])
        inventory = previous.checked(bank['inventory'])
        deployment = previous.checked(bank['deployment'])
        assert inventory['session_status'] == 'COMPLETE' and inventory['backup_complete']
        assert inventory['ref'] == item['ref'] == deployment['job']['kernel_slug']
        assert inventory['version_number'] == deployment['submission']['version_number'] == 1
        for account in state['accounts']:
            for row in account.get('jobs', []):
                if row['ref'] != item['ref']:
                    continue
                assert row['status'] == 'COMPLETE'
                row['batches'] = dict(done=72, total=72, percent=100., source='independent_terminal_raw_R1_review')
                row['stage'] = 'کامل و بررسی‌شده؛ هزینه نسبت به مرجع۴٫۸٪ کمتر؛ بایاس بدتر؛ تأیید نشد.'
                row['scientific_review'] = dict(review=item['review'], accepted=False,
                    J_reduction_percent=report['J_reduction_percent'],
                    failed_guards=[k for k, valid in report['five_guards'].items() if not valid],
                    actual_R1_only=True,
                    novel_input_weight_benefit_not_established=True)
    return state


def main():
    parser = argparse.ArgumentParser()
    for name in ('directory', 'baseline', 'cache', 'configuration', 'API-gate'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    refresh(previous.read(args.baseline), previous.read(args.configuration), args.API_gate)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    state = previous.PortalState(lambda: refresh(previous.read(args.baseline), previous.read(args.configuration), args.API_gate), 20, args.cache)
    with ThreadingHTTPServer(('127.0.0.1', args.port), previous.PortalHandler) as server:
        server.static_root = args.directory.resolve()
        server.portal_state = state
        print(f'Local reviewed native portal http://127.0.0.1:{args.port}/?view=live', flush=True)
        state.start()
        try:
            server.serve_forever()
        finally:
            state.close()


if __name__ == '__main__':
    main()
