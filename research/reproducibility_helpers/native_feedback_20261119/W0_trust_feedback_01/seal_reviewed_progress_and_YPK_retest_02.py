"""Resume byte-identical partial metadata preservation after a file-size guard."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

P = Path(__file__).resolve().parent

def main():
    original = P / 'seal_reviewed_progress_and_YPK_retest_01.py'
    failure = P / 'metadata_preservation_failure_01.json'
    if not failure.exists():
        with failure.open('x', encoding='utf8') as stream:
            json.dump(dict(schema='metadata_only_preservation_failure_v1',
                recorded_at=datetime.now(timezone.utc).isoformat(),
                source=dict(path=str(original), sha256=hashlib.sha256(original.read_bytes()).hexdigest()),
                cause='Reviewed terminal inventory is316838bytes, above the250000byte metadata-copy guard.',
                completed_partial_copies_retained=True, no_model_or_scientific_acceptance_changed=True,
                new_fits=0, new_API_calls=0, submissions=0), stream, indent=2)
            stream.write('\n')
    source = original.read_text()
    changes = {
        'YPK_W0_actual_runtime_retest_01.json': 'YPK_W0_actual_runtime_retest_02.json',
        'review_dir.mkdir(exist_ok=False)': 'review_dir.mkdir(exist_ok=True)',
        'helper_dir.mkdir(exist_ok=False)': 'helper_dir.mkdir(exist_ok=True)',
        'assert len(raw) < 250000, source':
            "assert len(raw) < (1000000 if source.name == 'terminal_inventory.json' else 250000), source",
        "with target.open('xb') as stream:\n            stream.write(raw)":
            "if target.exists():\n            assert target.read_bytes() == raw, 'Existing archive differs; preserve both attempts'\n        else:\n            with target.open('xb') as stream:\n                stream.write(raw)",
    }
    for old, new in changes.items():
        assert source.count(old) == 1, (old, source.count(old))
        source = source.replace(old, new)
    scope = dict(__name__='_metadata_copy_resume_only', __file__=__file__)
    exec(compile(source, str(original) + ':metadata_copy_resume_only', 'exec'), scope)
    scope['main']()

if __name__ == '__main__':
    main()
