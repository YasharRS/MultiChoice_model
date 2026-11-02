from copy import deepcopy
import pytest
from behavioral.pilot.common import fingerprint
from behavioral.research import native_coverage_plan as p
from tests.test_native_precision_plan import fixture
from behavioral.research import native_precision_plan as old


def setup(monkeypatch):
    cap, _, ref, _ = fixture(monkeypatch)
    monkeypatch.setattr(p, 'reference_plan', old.reference_plan)
    template = next(iter(cap.human_contexts.values()))
    cap.human_contexts = {n: deepcopy(template) for n in p.CONTEXTS}
    cap.cases = {n: dict(mapping_sha256='frozen-'+n) for n in p.CONTEXTS}
    monkeypatch.setattr(p, 'verify_training_gain', lambda *args: None)
    return cap, ref


def test_six_shards_plus_exact_cache_cover_three_distinct_streams_once(monkeypatch):
    cap, ref = setup(monkeypatch); gains = {n: 1.5 for n in p.CONTEXTS}
    plans = [p.make_plan(cap, ref, p.CONTEXTS, gains, shard_index=s) for s in range(6)]
    seen = set()
    for plan in plans:
        assert not plan['coverage']['full_presented_noisy_coverage']
        assert not plan['coverage']['final_R10_confirmation']
        assert plan['human_held_scoring_allowed'] is False
        for b in plan['batches'][3:]:
            for slot, item in enumerate(b['items']):
                if item is None: continue
                name = b['setting']['evidence_case']; key = (name, item['index'], item['repeat'])
                assert key not in seen; seen.add(key)
                assert slot == (item['index']+item['repeat']) % 20
                assert (item['index'], item['repeat']) not in p.cached_keys(cap, name)
    cached = {(n, i, r) for n in p.CONTEXTS for i, r in p.cached_keys(cap, n)}
    assert len(cached) == 855 and not seen & cached
    expected = {(n, i, r) for n in p.CONTEXTS for i in range(60) for r in range(3)}
    assert seen | cached == expected
    assert sum(x['coverage']['native_data_paths'] for x in plans) == len(expected)-855


@pytest.mark.parametrize('field,value', [('repeat', 3), ('expected_slot', 99)])
def test_corrupt_stream_metadata_is_rejected_even_if_manifest_resealed(monkeypatch, field, value):
    cap, ref = setup(monkeypatch)
    plan = p.make_plan(cap, ref, p.CONTEXTS, {n: 1.5 for n in p.CONTEXTS}, shard_index=0)
    item = next(i for b in plan['batches'][3:] for i in b['items'] if i is not None)
    item[field] = value; plan.pop('plan_sha256'); plan['plan_sha256'] = fingerprint(plan)
    with pytest.raises(ValueError, match='physical path'): p.dispatch(plan)


def test_invalid_subject_head_and_fresh_gain_search_are_not_silently_added(monkeypatch):
    cap, ref = setup(monkeypatch)
    names = p.CONTEXTS + ['subject_3__drive_time']
    with pytest.raises(ValueError, match='nine valid'): p.make_plan(cap, ref, names, {n: 1.5 for n in names}, shard_index=0)
    def reject(*args): raise ValueError('GAIN_NOT_FROZEN')
    monkeypatch.setattr(p, 'verify_training_gain', reject)
    with pytest.raises(ValueError, match='GAIN_NOT_FROZEN'):
        p.make_plan(cap, ref, p.CONTEXTS, {n: 99. for n in p.CONTEXTS}, shard_index=0)
