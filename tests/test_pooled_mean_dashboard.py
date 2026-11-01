import json
from tools.watch_research import pooled_mean_progress,local_label


def make_ledger(tmp_path):
    folder=tmp_path/'work/pooled_human_fit_20261101/current_full_fit_01'
    folder.mkdir(parents=True)
    path=folder/'outer_ledger.json'
    ledger=dict(schema='locked_full_pooled_fit_outer_ledger_v1',status='running',attempts=[],
        retained_before_run={'3class':267.,'4class':299.},
        total_process_wall_seconds={'3class':0.,'4class':0.})
    return path,ledger,{'current_pooled_fit_ledger':str(path)}


def test_recorded_progress_does_not_claim_liveness_or_human_acceptance(tmp_path):
    path,ledger,section=make_ledger(tmp_path)
    ledger['attempts']=[dict(task='3class',grouping='source',fold=0,
                             confidence='histogram',status='converged')]
    path.write_text(json.dumps(ledger))
    row=pooled_mean_progress(section,tmp_path/'work')[0]
    assert row['calibrations_complete']==1 and row['outer_folds_complete']==0
    assert not row['process_liveness_verified'] and not row['human_fit_accepted']
    assert 'calibrations 1/20' in local_label(row)
    ledger['status']='complete';path.write_text(json.dumps(ledger))
    assert pooled_mean_progress(section,tmp_path/'work')[0]['status']=='failed_or_incomplete'


def test_all_twenty_fits_required_and_other_paths_are_ignored(tmp_path):
    path,ledger,section=make_ledger(tmp_path)
    ledger['status']='complete'
    ledger['attempts']=[dict(task=task,grouping=g,fold=f,confidence=c,status='converged')
        for task in ('3class','4class') for g in ('source','subject')
        for f in range(5) for c in ('histogram','parametric')]
    path.write_text(json.dumps(ledger))
    assert all(p['fit_complete'] and p['outer_folds_complete']==10
               and not p['independent_review_verified'] for p in pooled_mean_progress(section,tmp_path/'work'))
    ledger['attempts'].append(ledger['attempts'][0]);path.write_text(json.dumps(ledger))
    assert not pooled_mean_progress(section,tmp_path/'work')
    assert not pooled_mean_progress({'current_pooled_fit_ledger':str(tmp_path/'outside.json')},tmp_path/'work')


def test_review_label_requires_unchanged_bound_comparison_and_fits(tmp_path):
    import hashlib
    path,ledger,section=make_ledger(tmp_path)
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    checked=[]
    for task in ('3class','4class'):
        for g in ('source','subject'):
            for f in range(5):
                for c in ('histogram','parametric'):
                    p=path.parent/f'{task}_{g}_{f}_{c}.json';p.write_text('{}')
                    ledger['attempts'].append(dict(task=task,grouping=g,fold=f,confidence=c,status='converged',
                        result_path=str(p),result_sha256=digest(p)))
                    checked.append(dict(path=str(p),sha256=digest(p)))
    ledger['status']='complete';path.write_text(json.dumps(ledger))
    comparison=path.parent/'comparison.json';comparison.write_text('{}')
    review=path.parent/'review.json';review.write_text(json.dumps(dict(
        schema='independently_replayed_full_pooled_mean_fit_v1',status='verified',folds_replayed=40,
        checked=checked,binding={'comparison':{'path':str(comparison),'sha256':digest(comparison)}})))
    section['current_pooled_fit_review']={'path':str(review),'sha256':digest(review)}
    assert all(r['independent_review_verified'] and not r['human_fit_accepted']
               for r in pooled_mean_progress(section,tmp_path/'work'))
    comparison.write_text('{"changed":true}')
    assert all(not r['independent_review_verified'] for r in pooled_mean_progress(section,tmp_path/'work'))
