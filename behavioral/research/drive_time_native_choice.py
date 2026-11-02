"""Prospective TRAIN-only checks of actual Wang choices, not a decoder score.

Partial pilot coverage can support one larger TRAIN check. It cannot pass an
original source-block gate by silently dropping the images not simulated.
"""
from __future__ import annotations

import hashlib
import numpy as np


def require(value, message):
    if not value:
        raise ValueError(message)


def train_counts(counts, samples):
    counts = np.asarray(counts, dtype=float)
    require(counts.ndim == 2 and len(counts) == len(samples), 'Aligned TRAIN target rows required')
    require(np.isfinite(counts).all() and (counts >= 0).all() and counts.sum() > 0,
            'Finite nonnegative observed TRAIN mass required')
    k = counts.shape[1]
    require(k in (3, 4) and all(0 <= s['label'] < k for s in samples), 'Original class order required')
    return counts


def subset_counts(counts, indices):
    indices = list(indices)
    require(indices == sorted(set(indices)) and all(type(i) is int and 0 <= i < len(counts) for i in indices),
            'Unique sorted original image indices required')
    require(indices and np.all(counts[indices].sum(axis=1) > 0),
            'A pilot image has no ownTRAIN observations')
    result = np.zeros_like(counts)
    result[indices] = counts[indices]
    return result


def actual_choices(rows, samples, indices, k):
    """Class, tie, timeout are disjoint actual outcomes; missing rows are errors."""
    require(len(rows) == len(indices), 'Missing native trials cannot be imputed')
    seen, physical = set(), set()
    answer = np.zeros((len(samples), k + 2), dtype=float)
    for row in rows:
        i = row['index']
        require(type(i) is int and i in indices and i not in seen, 'Unexpected or duplicate native stimulus')
        seen.add(i)
        sample = samples[i]
        require(all(row[n] == sample[n] for n in ('source_id', 'label', 'noise_level')),
                'Native stimulus, class or noise changed')
        require(row['repeat'] == 0 and row['split'] == 'test_noisy' and row['native_seed'] == 2026110201,
                'Only the registered paired reference repeat0 is permitted')
        native = row['physical_native_path']
        require(native['version'] == 1 and native['seed'] == row['native_seed'] and
                native['slot'] == row['slot'] and native['batch'] == row['batch'],
                'Physical native identity differs')
        path = (native['ref'], native['version'], native['batch'], native['slot'], native['seed'])
        require(path not in physical, 'A physical path cannot supply two trials')
        physical.add(path)
        choice, tie, timeout = row['choice'], row['tie'], row['timeout']
        require(type(choice) is int and type(tie) is bool and type(timeout) is bool and
                -1 <= choice < k and (int(choice >= 0) + int(tie) + int(timeout) == 1),
                'Class, tie and timeout must form one complete disjoint outcome')
        answer[i, choice if choice >= 0 else k if tie else k + 1] = 1.
    require(seen == set(indices), 'All planned native pilot images are required')
    return answer


def paired_choices(candidate, reference, samples, indices, k):
    """Pair actual streams and readout, without averaging older R10 controls."""
    new = actual_choices(candidate, samples, indices, k)
    old = actual_choices(reference, samples, indices, k)
    lookup = {r['index']: r for r in reference}
    keys = ('source_id', 'label', 'noise_level', 'slot', 'native_seed', 'repeat', 'split',
            'threshold_hz', 'readout_gate_fraction', 'readout_rule', 'readout_dwell_ms', 'readout_margin_hz')
    for row in candidate:
        require(all(row[n] == lookup[row['index']][n] for n in keys),
                'Reference/candidate image, physical stream or readout is not paired')
    return new, old


def score(counts, probabilities, samples):
    """Original equally weighted class x noise JSD and accuracy error."""
    counts = train_counts(counts, samples)
    p = np.asarray(probabilities, dtype=float)
    mass = counts.sum(axis=1)
    ids = np.flatnonzero(mass > 0)
    k = counts.shape[1]
    require(p.shape == (len(samples), k + 2) and np.isfinite(p).all() and (p >= 0).all(),
            'Finite native outcome distributions required')
    require(np.allclose(p[ids].sum(axis=1), 1., rtol=0, atol=1e-12),
            'Missing native outcomes cannot become zero or fabricated responses')
    groups = sorted({(float(samples[i]['noise_level']), int(samples[i]['label'])) for i in ids})
    jsd, error, human, model = [], [], [], []
    for noise, label in groups:
        use = [i for i in ids if samples[i]['noise_level'] == noise and samples[i]['label'] == label]
        h = np.pad(counts[use].sum(axis=0) / mass[use].sum(), (0, 2))
        m = np.sum(p[use] * mass[use, None], axis=0) / mass[use].sum()
        midpoint = .5 * (h + m)
        distance = 0.
        for v in (h, m):
            positive = v > 0
            distance += .5 * float(np.sum(v[positive] * np.log2(v[positive] / midpoint[positive])))
        jsd.append(distance)
        error.append(abs(float(h[label] - m[label])))
        human.append(h.tolist())
        model.append(m.tolist())
    winner = np.argmax(p, axis=1)
    recall = []
    for label in range(k):
        use = [i for i in ids if samples[i]['label'] == label]
        recall.append(float(np.average(winner[use] == label, weights=mass[use])) if use else None)
    return dict(choice_jsd=float(np.mean(jsd)), accuracy_mae=float(np.mean(error)),
                balanced_accuracy=float(np.mean(recall)) if all(v is not None for v in recall) else None,
                recall=recall, groups=[list(g) for g in groups], human_matrix=human, model_matrix=model,
                unique_fraction=float(np.average(p[ids, :k].sum(axis=1), weights=mass[ids])),
                tie_fraction=float(np.average(p[ids, k], weights=mass[ids])),
                timeout_fraction=float(np.average(p[ids, k+1], weights=mass[ids])))


def noimage_choices(counts, samples):
    """Same TRAIN-weighted response-frequency control per noise, no image input."""
    counts = train_counts(counts, samples)
    answer = np.zeros((len(counts), counts.shape[1] + 2))
    mass = counts.sum(axis=1)
    for noise in sorted({s['noise_level'] for s in samples}):
        ids = [i for i, s in enumerate(samples) if s['noise_level'] == noise and mass[i] > 0]
        require(ids, 'Missing TRAIN data for a noise-only control')
        values = counts[ids].sum(axis=0) / mass[ids].sum()
        for i, sample in enumerate(samples):
            if sample['noise_level'] == noise:
                answer[i, :counts.shape[1]] = values
    return answer


def original_blocks(counts, samples):
    """Unchanged urgency-inner-seed0 class-balanced five-source assignment."""
    blocks = [set() for _ in range(5)]
    ids = np.flatnonzero(counts.sum(axis=1) > 0)
    for label in range(counts.shape[1]):
        sources = sorted({samples[i]['source_id'] for i in ids if samples[i]['label'] == label},
                         key=lambda s: hashlib.sha256(('urgency-inner-seed0|' + s).encode()).hexdigest())
        for j, source in enumerate(sources):
            blocks[j % 5].add(source)
    return blocks


def coverage(counts, samples, indices):
    selected = set(indices)
    records = []
    for block, sources in enumerate(original_blocks(counts, samples)):
        expected = [i for i, s in enumerate(samples) if s['source_id'] in sources and counts[i].sum() > 0]
        present = [i for i in expected if i in selected]
        records.append(dict(block=block, expected_images=len(expected), present_images=len(present),
                            complete=bool(expected and present == expected),
                            class_source_counts=[len({samples[i]['source_id'] for i in present if samples[i]['label'] == c})
                                                 for c in range(counts.shape[1])]))
    return records


def original_gate(counts, new, reference, samples, indices):
    """A partial block is pending, even if every simulated response is perfect."""
    result = []
    for meta, sources in zip(coverage(counts, samples, indices), original_blocks(counts, samples)):
        entry = dict(meta, improved=None, status='incomplete_original_source_block')
        if meta['complete']:
            cc = counts.copy()
            for i, sample in enumerate(samples):
                if sample['source_id'] not in sources:
                    cc[i] = 0
            a, b = score(cc, new, samples), score(cc, reference, samples)
            entry.update(status='scored_complete_block', candidate=a, reference=b,
                         improved=bool(a['choice_jsd'] <= .95*b['choice_jsd'] and
                                       a['accuracy_mae'] <= b['accuracy_mae'] + 1e-12))
        result.append(entry)
    complete = sum(r['complete'] for r in result)
    wins = sum(r['improved'] is True for r in result)
    return dict(status='fully_evaluated' if complete == 5 else 'pending_original_block_coverage',
                blocks=result, complete_blocks=complete, improved_blocks=wins,
                original_stability_pass=bool(complete == 5 and wins >= 3))


def pilot_gate(candidate, reference, k, readout_eligible):
    recalls = candidate['recall']
    return bool(readout_eligible and candidate['choice_jsd'] <= reference['choice_jsd'] + 1e-12 and
                candidate['accuracy_mae'] <= reference['accuracy_mae'] + 1e-12 and
                candidate['balanced_accuracy'] is not None and candidate['balanced_accuracy'] > 1/k and
                all(v is not None and v > 0 for v in recalls) and candidate['unique_fraction'] >= .8)


def followup_family(records):
    """At most one larger TRAIN probe, never a held-score family winner."""
    families = []
    for family in ('full', 'drive_time'):
        values = [r for r in records if r['family'] == family and r['context'].startswith('source_')]
        require(len({r['context'] for r in values}) == len(values), 'Duplicate source context')
        gains, supporting = [], 0
        for i in range(5):
            entry = next((r for r in values if r['context'] == 'source_' + str(i)), None)
            gain = entry['relative_jsd_gain'] if entry is not None else 0.
            gains.append(gain)
            supporting += bool(entry and entry['pilot_gate_passed'] and gain >= .05)
        families.append(dict(family=family, supporting_source_contexts=supporting,
                             mean_source_relative_jsd_gain=float(np.mean(gains)),
                             eligible_for_larger_TRAIN_check=supporting >= 3))
    eligible = [v for v in families if v['eligible_for_larger_TRAIN_check']]
    chosen = None
    if eligible:
        best = max(v['mean_source_relative_jsd_gain'] for v in eligible)
        chosen = next(v['family'] for v in eligible if v['mean_source_relative_jsd_gain'] >= best - 1e-12)
    return dict(families=families, next_TRAIN_family=chosen,
                held_family_selection_performed=False, final_identity_selected=False,
                original_stability_still_required=True)


def matched_families(records):
    """Keep the new drive/time head's actual full-head control explicit."""
    result = []
    for context in sorted({r['context'] for r in records}):
        full = next((r for r in records if r['context'] == context and r['family'] == 'full'), None)
        drive = next((r for r in records if r['context'] == context and r['family'] == 'drive_time'), None)
        if drive is None:
            result.append(dict(context=context, comparison='drive_time_unqualified_reference_fallback'))
            continue
        control = full['candidate'] if full is not None else drive['reference']
        require(control['groups'] == drive['candidate']['groups'], 'Families do not share the same TRAIN conditions')
        result.append(dict(context=context, comparison='paired_native_TRAIN_only',
                           full_arm='actual_full_head' if full is not None else 'frozen_reference_fallback',
                           drive_minus_full_jsd=float(drive['candidate']['choice_jsd']-control['choice_jsd']),
                           drive_minus_full_accuracy_error=float(drive['candidate']['accuracy_mae']-control['accuracy_mae']),
                           held_evaluation_performed=False))
    return result
