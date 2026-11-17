"""Read the frozen archived R3 circuit endpoints without reading human data.

No fitting, simulation, remote access, or writes occur. Native RT is not present.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


WORK = Path('C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/work')
NOISES = (.68, .74, .80, .86, .92)
REPEATS = (0, 1, 2)
FROZEN = {
    '3class': {
        'k': 3, 'images': 540,
        'classes': ['cow', 'dog', 'horse'],
        'identity': 'ac684518e588c8999d6b2007b7f896d85c909e24cdfed549aebdf639578cd262',
        'review_sha256': '3ec8a535372d4b647f701a6e85ee3be6e7b63f8b1ea401e247900f34bc743c91',
        'inventory_sha256': '9f19d8625696567d267a68a1bf74f33ebe6a28c2a09778b53a97299754be66f7',
        'reference': WORK / 'final_wang_full_corpus_20261116/t11_reference_R10_exact_01/t11_endpoints_R10.jsonl',
        'reference_sha256': '47c95e116bc63de576f4dd0862dcdbda7eeee07abbe890cc787b2cb49082e5b5',
        'repeat_sha256': [
            'f0f05aaa44865643d6a728c9eca4d6b80382a775680b655c0ffe7ebd5f39b878',
            '78a012b8bd91da6fbf3029f6e35b4cdc48aa4da07db36274671a84ce593118d9',
            '12c926b1f29c068ccc357e5b04e96ada2d3ab13fdd65ae83d2fcaf22fea88b04',
        ],
    },
    '4class': {
        'k': 4, 'images': 720,
        'classes': ['car', 'cow', 'cup', 'pear'],
        'identity': '99cb87fa546009491aa77fcb67081a4ecf7fa28f3042eee60a5abb2008ea1aa9',
        'review_sha256': 'aef20a6bc0971aa3af5674a3b394a648e5b333ba3c85256f624b562b66fabd02',
        'inventory_sha256': '50054c972e66e32325a0ec39aa9a9d058a48cf23a9ed88cdfdbfb99328909913',
        'reference': WORK / 'kaggle_parallel_vision/20261031t201300z-current-r10-20261101t213001z/verified_01/4class_endpoints.jsonl',
        'reference_sha256': '43478151524cdf44b4913fec496b5bb1a8878fed657c1f96920b8a168e522a7c',
        'repeat_sha256': [
            'adf13b5d36cf3f9e96f2a404385b1f68a1680207870d10d22a4b18d56d6e871a',
            'bc0421c5c283c2ce6cac85f5660789a5cd8437d8ae35d2d149c2e8ce3a0e4574',
            'b7a6c483a13ff35e3a6cc8762fff6dc84554608ebe420f805d72b6cbfbdca279',
        ],
    },
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path, expected, pins, role, *, lines=False):
    path = Path(path)
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    _require(digest == expected, f'Changed {role}: {path}')
    pins.append(dict(path=str(path.resolve()), sha256=digest, bytes=len(payload), role=role))
    content = payload.decode('utf-8-sig')
    return [json.loads(line) for line in content.splitlines() if line.strip()] if lines else json.loads(content)


def _row_check(row, task, settings):
    k = settings['k']
    _require(type(row['index']) is int and row['index'] in range(settings['images'])
             and type(row['repeat']) is int and row['repeat'] in REPEATS,
             'Native image/repeat outside the frozen R3 grid')
    _require(type(row['label']) is int and row['label'] in range(k)
             and row['noise_level'] in NOISES
             and row['source_id'].split('/')[0] == settings['classes'][row['label']]
             and row['split'] == 'test_noisy', 'Native stimulus identity mismatch')
    choice, tie, timeout = row['choice'], row['tie'], row['timeout']
    _require(type(choice) is int and type(tie) is bool and type(timeout) is bool
             and ((choice in range(k) and not (tie or timeout))
                  or (choice == -1 and tie != timeout)), 'Invalid unique choice/tie/timeout state')
    if choice >= 0:
        _require(all(isinstance(row[name], (int, float)) and math.isfinite(row[name])
                     and row[name] >= 0 for name in ('L_s', 'gap_hz')),
                 'Invalid unique-decision latency or winner-runner gap')
    if 'task' in row:
        _require(row['task'] == task, 'Native task mismatch')


def _full_grid(rows, settings):
    expected = {(index, repeat) for index in range(settings['images']) for repeat in REPEATS}
    _require(set(rows) == expected, 'Incomplete R3 endpoint grid')
    by_source = defaultdict(set)
    identities = {}
    for (index, repeat), row in rows.items():
        stimulus = row['source_id'], row['noise_level'], row['label']
        _require((index, repeat) == (row['index'], row['repeat'])
                 and identities.setdefault(index, stimulus) == stimulus,
                 'Image identity changed across repeats')
        if repeat == 0:
            by_source[row['source_id']].add(row['noise_level'])
    _require(len(set(identities.values())) == settings['images']
             and all(noises == set(NOISES) for noises in by_source.values())
             and Counter((v[2], v[1]) for v in identities.values())
             == Counter({(c, n): 36 for c in range(settings['k']) for n in NOISES}),
             'Original class/source/noise corpus is incomplete or duplicated')


def load(task, info):
    """Return ({reference: rows, candidate: rows}, source_pins).

    Both row maps use (vision_sample_index, actual_repeat_id) keys. Confidence
    must be computed with the caller's already locked observation calibration;
    L_s is the raw circuit latency, not the reported additive DT.
    """
    _require(task in FROZEN, 'Unknown task')
    settings, pins = FROZEN[task], []
    identity = settings['identity']
    _require(info['native_model']['identity'] == identity and info['actual_repeat_ids'] == list(REPEATS)
             and info['classes'] == settings['classes'], 'Unexpected frozen candidate or class order')
    parameter_digest = hashlib.sha256(json.dumps(info['native_model']['parameters'], sort_keys=True,
                                               allow_nan=False).encode()).hexdigest()
    _require(parameter_digest == identity, 'Candidate parameters do not hash to frozen identity')
    review_ref = info['native_report']
    _require(review_ref['sha256'] == settings['review_sha256'], 'Unexpected independent review pin')
    reviewed = _read(review_ref['path'], review_ref['sha256'], pins, 'independent_native_review')
    _require(reviewed['task'] == task and reviewed['kaggle_version'] == 3
             and reviewed['whole_version_preserved'] is True, 'Incomplete/non-v3 native review')
    matches = [score for score in reviewed['measured_reports']
               if score.get('parameters') == info['native_model']['parameters']
               and score.get('repeat_ids') == list(REPEATS)]
    _require(len(matches) == 1, 'Expected exactly one frozen R3 measured score')
    score = matches[0]
    _require(score['status'] == 'scored' and all(score[name] is True for name in
             ('actual_native_objective', 'complete_coverage', 'native_controls_eligible')),
             'Frozen native score lacks complete coverage or control eligibility')
    inventory_ref = reviewed['inventory']
    _require(inventory_ref['sha256'] == settings['inventory_sha256'], 'Unexpected v3 inventory pin')
    inventory = _read(inventory_ref['path'], inventory_ref['sha256'], pins, 'exact_v3_inventory')
    _require(inventory['backup_complete'] is True and inventory['listing_stale'] is False,
             'Native snapshot inventory is incomplete or stale')
    files = {item['name']: item for item in inventory['files']}
    _require(len(files) == len(inventory['files']), 'Duplicate artifact inventory names')
    reference = {}
    for row in _read(settings['reference'], settings['reference_sha256'], pins,
                     'frozen_reference_R10_endpoints', lines=True):
        if row['repeat'] not in REPEATS:
            continue
        _row_check(row, task, settings)
        key = row['index'], row['repeat']
        _require(key not in reference, 'Duplicate frozen reference endpoint')
        reference[key] = row
    _full_grid(reference, settings)
    candidate = {}
    for repeat in REPEATS:
        name = f'wang_fit/native/trials/{identity}/repeat-{repeat:02d}/complete.json'
        item = files[name]
        _require(item['sha256'] == settings['repeat_sha256'][repeat], 'Unexpected native repeat pin')
        proof = _read(item['local_path'], item['sha256'], pins, f'candidate_repeat_{repeat}')
        _require(proof['identity'] == identity and proof['repeat'] == repeat
                 and proof['eligible'] is True and len(proof['rows']) == settings['images'],
                 'Incomplete or ineligible native repeat proof')
        controls = proof['controls']
        backgrounds = [c['background_crossings'] for c in controls if 'background_crossings' in c]
        preferred = [c['preferred'] for c in controls if 'preferred' in c]
        _require(backgrounds == [0] and len(preferred) == 1 and preferred[0]['eligible'] is True
                 and len(preferred[0]['recall']) == settings['k'], 'Native control proof failed')
        for row in proof['rows']:
            _row_check(row, task, settings)
            key = row['index'], repeat
            _require(row['repeat'] == repeat and key in reference and key not in candidate,
                     'Unpaired or duplicate native candidate row')
            baseline = reference[key]
            _require(row['expected_slot'] == baseline['slot']
                     and all(row[field] == baseline[field] for field in
                             ('source_id', 'noise_level', 'label', 'native_seed', 'slot', 'split')),
                     'Native candidate/reference schedule or stimulus mismatch')
            candidate[key] = row
    _full_grid(candidate, settings)
    return {'reference': reference, 'candidate': candidate}, pins
