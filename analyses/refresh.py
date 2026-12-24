"""Build the English analysis index from reviewed Markdown records."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
GROUPS = {
    '01_behavior': 'Behavior and choice', '02_timing': 'Decision timing',
    '03_confidence': 'Confidence', '04_statistics': 'Statistics',
    '05_neural': 'Vision and circuit', '06_audits': 'Independent audits',
    '07_proposals': 'Research proposals', '08_sources': 'References',
    '09_history': 'Development history',
}
STATES = ['Follow-up', 'In progress', 'Review needed', 'Reported',
          'Proposed', 'Reference', 'History']
LINK = re.compile(r'- \[([^]]+)\]\(<([^>]+)>\)')
NON_ENGLISH = re.compile(r'[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]')


def url(path):
    return quote(Path(os.path.relpath(path, ROOT)).as_posix(), safe='/')


def load_record(path, snapshots, checked):
    raw = path.read_text(encoding='utf-8-sig').strip()
    header, *blocks = re.split(r'^## +(.+?)\s*$', raw, flags=re.M)
    title = header.splitlines()[0]
    fields = dict(re.findall(r'^- (.+?) \| (.+)$', header, re.M))
    ident, state = fields['ID'].strip(), fields['Status'].strip()
    if not title.startswith('# ') or not re.fullmatch('[A-Z][0-9]{2,}', ident):
        raise ValueError('Check title and ID')
    if state not in STATES or not path.parent.name.startswith(ident + '_'):
        raise ValueError('Check status and folder name')
    parts = [(k.strip(), v.strip()) for k, v in zip(blocks[::2], blocks[1::2])]
    if not parts or parts[0][0] != 'Analysis' or parts[-1][0] != 'Evidence' or not parts[0][1]:
        raise ValueError('Expected Analysis and Evidence sections')
    if state == 'Reported' and not any(k == 'Finding' and v for k, v in parts):
        raise ValueError('Reported results need a finding')
    card = dict(id=ident, title=title[2:].strip(), group=GROUPS[path.parent.parent.name],
                state=state, place=fields['Context'].strip(), path=url(path),
                sections=parts[:-1], links=[], warnings=[])
    for line in parts[-1][1].splitlines():
        if not line.strip():
            continue
        m = LINK.fullmatch(line.strip())
        if not m:
            raise ValueError('Bad evidence link ' + line)
        label, rel = m.groups()
        p = (path.parent / rel).resolve()
        if not p.is_relative_to(REPO) or Path(rel).is_absolute() or not p.is_file():
            raise ValueError('Missing or external evidence ' + rel)
        if p.is_relative_to(ROOT) and p.parent.name == 'files':
            key = p.relative_to(ROOT).as_posix()
            if key not in snapshots:
                raise ValueError('Verify and register the public snapshot ' + key)
            checked.add(key)
        card['links'].append([label, url(p), p.suffix.upper().lstrip('.')])
    if state in ('Reported', 'Review needed') and not card['links']:
        raise ValueError('Missing evidence')
    return card


def overview(cards, snapshots):
    count = lambda state: sum(c['state'] == state for c in cards)
    lines = [
        '# Analysis catalog',
        '',
        '[Reading and updating the catalog](GUIDE.md) · [Model replay](../publication/r10/README.md) · [Reproducibility and data access](../research/r10_review/REPRODUCIBILITY.md)',
        '',
        'How well does the model reproduce human choices, departure times and confidence as images degrade? Each record links the question and interpretation to its evidence.',
        '',
        f"**{len(cards)} records** · {count('Reported')} reported · {count('Review needed')} awaiting interpretation · {count('Follow-up') + count('In progress')} active · {count('Proposed')} proposed · {count('Reference') + count('History')} reference or historical",
        '',
        'Open a record below to see its findings, figures, tables and code. For offline search and filtering, open `index.html` in a browser after downloading the repository.',
        '',
    ]
    for state in STATES:
        group = [c for c in cards if c['state'] == state]
        if not group:
            continue
        lines.extend([f'## {state} ({len(group)})', '',
                      '| ID | Record | Topic | Context |','|---|---|---|---|'])
        for c in group:
            label = c['title'].replace('|', ' / ')
            lines.append(f"| {c['id']} | [{label}]({c['path']}) | {c['group']} | {c['place']} |")
        lines.append('')
    lines.extend(['## Evidence coverage', '',
                  f'{len(snapshots)} verified snapshots, including {sum(k.endswith(".pdf") for k in snapshots)} PDFs. The four figures containing stimulus photographs (1, 2, S1 and S12) require separate authorization. The full manuscript is kept separately.',
                  '', 'The records describe fitted-data evidence. Repeated simulations measure stability on the fitted images and cohorts. See [A02](08_sources/A02_manuscript/analysis.md) for limits on interpretation.', ''])
    return '\n'.join(lines)


def main(check):
    snapshots = json.loads((ROOT/'snapshots.json').read_text('utf8'))
    for p in ROOT.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:
            continue
        if p.suffix.lower() in {'.md','.html','.json','.txt','.csv','.py','.cmd'}:
            text = p.read_text('utf-8-sig')
            if NON_ENGLISH.search(text):
                raise SystemExit('Use English text in ' + url(p))
    cards, checked, seen = [], set(), set()
    for path in sorted(ROOT.glob('*/*/analysis.md')):
        try:
            card = load_record(path, snapshots, checked)
            if card['id'] in seen:
                raise ValueError('Duplicate ID ' + card['id'])
        except (ValueError, KeyError, IndexError) as e:
            raise SystemExit(f'{path}: {e}') from e
        seen.add(card['id'])
        cards.append(card)
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.glob('*/*/files/*') if p.is_file()}
    if not cards or actual != checked or checked != set(snapshots):
        raise SystemExit('Unlinked or missing snapshots ' + str((actual ^ checked) | (checked ^ set(snapshots))))
    for key in checked:
        if hashlib.sha256((ROOT/key).read_bytes()).hexdigest() != snapshots[key]:
            raise SystemExit('Changed snapshot ' + key)
    cards.sort(key=lambda c: STATES.index(c['state']))
    payload = json.dumps(cards, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    template = (ROOT/'tools'/'layout.html').read_text(encoding='utf8')
    page = template.replace('/*RECORDS*/', payload)
    for name, body in [('README.md', overview(cards, snapshots)), ('index.html', page)]:
        index = ROOT/name
        if index.is_file() and index.read_text(encoding='utf8') == body:
            continue
        if check:
            raise SystemExit('Outdated ' + name + '. Run refresh.py')
        temp = ROOT/(name+'.tmp')
        temp.write_bytes(body.encode('utf8'))
        temp.replace(index)
    print(f'{len(cards)} records, {len(checked)} verified snapshots')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check without writing files')
    main(parser.parse_args().check)
