import pytest
from tools.audit_cached_intrinsic_coverage import fold_coverage


def test_repeated_noise_images_do_not_fill_missing_source_fold_classes():
    rows=[{'source_id':f'{c}/{i}','label':c} for c in range(3) for i in range(5)]
    mapping={r['source_id']:int(r['source_id'].split('/')[1]) for r in rows}
    good=fold_coverage(rows*5,mapping,3)
    assert good['sources']==15 and good['complete_class_coverage']
    bad=fold_coverage([r for r in rows*5 if r['source_id']!='2/0'],mapping,3)
    assert not bad['complete_class_coverage'] and bad['source_counts'][0]==[1,1,0]
    assert not bad['fold_assignments_changed']
