"""Index saved research records without fitting or reinterpreting their results.

One scientific experiment can have several registrations, executions and reviews.
This catalogue counts documents, not experiments or valid model fits. Payload
verification remains in the original artifact inventories and independent reviews.
No human trial rows, model arrays or authentication files are read here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'EXPERIMENT_RECORDS_INDEX'
RELOCATIONS = {
    r'C:\Users\YRS\Desktop\1-s2.0-S0893608024002429-main.pdf':
        Path(r'C:\Users\YRS\Desktop\06_Literature\Papers\1-s2.0-S0893608024002429-main.pdf'),
}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def references(value, pointer=''):
    if isinstance(value, dict):
        if isinstance(value.get('path'), str) and isinstance(value.get('sha256'), str):
            yield pointer, value['path'], value['sha256']
        for key, child in value.items():
            yield from references(child, pointer + '/' + str(key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from references(child, pointer + '/' + str(index))


def summary_text(value, key):
    item = value.get(key)
    return item if isinstance(item, (str, int, float, bool)) else None


def build(research, goal_status='unknown'):
    research = Path(research).resolve()
    records, errors = [], []
    for path in sorted(research.glob('*.json')):
        if path.name.startswith(PREFIX):
            continue
        try:
            value = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(value, dict):
                value = {'document_root_type': type(value).__name__}
            links = []
            for pointer, target, expected in references(value):
                candidate = Path(target)
                if not candidate.is_absolute():
                    continue
                # Authentication material is outside a scientific catalogue.
                if any(s in target.lower() for s in ('credential', 'kaggle.json', 'secret', 'api_key')):
                    continue
                link = dict(pointer=pointer, path=target, expected_sha256=expected,
                            file_exists=candidate.is_file(), payload_rehashed_here=False)
                if not link['file_exists'] and target in RELOCATIONS:
                    moved = RELOCATIONS[target]
                    if moved.is_file() and digest(moved) == expected:
                        link.update(resolved_path=str(moved), relocated_exact_sha256_verified=True)
                link['reference_resolved'] = link['file_exists'] or link.get('relocated_exact_sha256_verified', False)
                links.append(link)
            records.append(dict(name=path.name, path=str(path), sha256=digest(path),
                bytes=path.stat().st_size, schema=summary_text(value, 'schema'),
                recorded_at=next((value[k] for k in ('recorded_at', 'created_at', 'registered_at', 'updated_at')
                                  if isinstance(value.get(k), str)), None),
                declared_status=summary_text(value, 'status'), task=summary_text(value, 'task'),
                stage=summary_text(value, 'stage'), method=summary_text(value, 'method'),
                human_fit_accepted=summary_text(value, 'human_fit_accepted'),
                bound_references=links))
        except (OSError, ValueError) as exc:
            errors.append(dict(path=str(path), error=type(exc).__name__ + ': ' + str(exc)))
    changelog = research / 'CODE_CHANGELOG.txt'
    linked = [dict(record=r['name'], **link) for r in records for link in r['bound_references']]
    missing = [r for r in linked if not r['reference_resolved']]
    relocated = [r for r in linked if r.get('relocated_exact_sha256_verified')]
    return dict(schema='saved_research_record_navigation_index_v1',
        created_at=datetime.now(timezone.utc).isoformat(),
        scope='All top-level research JSON records plus current changelog; linked result files retain their original per-run directories.',
        limitations=[
            'Document count is not experiment count: plans, technical failures and scientific results are distinct records.',
            'This indexes declared status without promoting it to independently verified scientific success.',
            'Linked files are checked for existence only; full raw-payload hashes are verified by the original artifact inventories/reviews.',
            'Historical missing links are reported explicitly and may represent moved files; no absence is silently treated as a saved payload.',
            'Large artifacts/human data are local under work, not copied into Git by this index.',
            'Historical status fields are snapshots; the current goal status is supplied by the caller. Indexing does not change goal status.'
        ],
        goal_status_at_index=goal_status, goal_resumed=False, new_fits=0, new_native_paths=0, new_remote_submissions=0,
        changelog=dict(path=str(changelog), sha256=digest(changelog)),
        record_count=len(records), parse_error_count=len(errors),
        bound_reference_count=len(linked), missing_bound_reference_count=len(missing),
        relocated_bound_reference_count=len(relocated), records=records,
        missing_bound_references=missing, relocated_bound_references=relocated, parse_errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research', type=Path, default=ROOT / 'research')
    parser.add_argument('--goal-status', choices=('active', 'paused_by_user', 'unknown'), default='unknown')
    args = parser.parse_args()
    index = build(args.research, args.goal_status)
    target = args.research / (PREFIX + '.json')
    target.write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    lines = [
        'فهرست واحد سوابق آزمایش‌ها و گزارش‌ها',
        'این فهرست، دادهٔ علمی تازه یا اجرای تازه ایجاد نمی‌کند؛ وضعیت اعلام‌شدهٔ Goal: ' + args.goal_status,
        'تعداد رکوردهای JSON: ' + str(index['record_count']),
        'تعداد خطاهای خواندن: ' + str(index['parse_error_count']),
        'ارجاع‌های دارای مسیر و هش: ' + str(index['bound_reference_count']),
        'ارجاع‌های حل‌نشده: ' + str(index['missing_bound_reference_count']),
        'ارجاع‌های جابه‌جاشده و تطبیق‌داده‌شده با هش کامل: ' + str(index['relocated_bound_reference_count']),
        'شمار رکوردها، شمار آزمایش‌ها نیست؛ هر آزمایش می‌تواند چند طرح، اجرا و بررسی داشته باشد.',
        'وضعیت هر ردیف همان وضعیت اعلام‌شده در فایل اصلی است؛ معیار علمی تازه‌ای اعمال نشده است.',
        'وزن‌ها، کش‌ها، فعالیت‌ها، پیش‌بینی‌ها و لاگ‌های حجیم در work و پوشهٔ مستقل هر اجرا قرار دارند.',
        'هش کل خروجی‌ها در inventory و گزارش بررسی همان اجرا ثبت شده؛ این مرور آن‌ها را دوباره هش نکرده است.',
        'روش‌ها و نتایج به‌ترتیب زمانی: ' + index['changelog']['path'],
        'فهرست ماشینی همراه هش رکوردها و لینک گزارش‌ها: ' + str(target.resolve()),
        '',
    ]
    for record in index['records']:
        lines.extend([record['name'] + ' | ' + str(record['declared_status'] or 'وضعیت در فایل اصلی'),
                      record['path'], 'SHA256: ' + record['sha256'], ''])
    if index['missing_bound_references']:
        lines.append('ارجاع‌هایی که در مسیر ثبت‌شده یافت نشدند؛ جابه‌جایی یا دسترس‌پذیری باید جدا بررسی شود:')
        for link in index['missing_bound_references']:
            lines.append(link['record'] + ' :: ' + link['pointer'] + ' :: ' + link['path'])
    if index['relocated_bound_references']:
        lines.append('جابه‌جایی فایل با حفظ ارجاع اصلی و تطبیق هش:')
        for link in index['relocated_bound_references']:
            lines.append(link['path'] + ' -> ' + link['resolved_path'])
    args.research.joinpath(PREFIX + '_FA.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: index[k] for k in ('record_count', 'parse_error_count', 'bound_reference_count',
                                          'missing_bound_reference_count', 'goal_resumed', 'new_fits')}))


if __name__ == '__main__':
    main()
