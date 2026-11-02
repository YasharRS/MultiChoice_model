import hashlib
import json

from tools.watch_research import input_reliability_progress


def test_completed_sparse_fits_count_saved_cases_not_search_capacity(tmp_path):
    base=tmp_path/'pooled_human_fit_20261101'
    folder=base/'fit'
    task=folder/'3class'
    task.mkdir(parents=True)
    contexts=[]
    for i in range(10):
        cases={}
        for name in (('unchanged','ramp') if i==3 else ('unchanged',)):
            path=task/f'{i}-{name}.json'
            path.write_text(json.dumps({'calibrations':{
                'parametric':{'status':'converged'},'histogram':{'status':'converged'}}}))
            cases[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        contexts.append({'cases':cases})
    (task/'result.json').write_text(json.dumps({'status':'own_TRAIN_selection_locked','contexts':contexts}))
    rows=input_reliability_progress({'input_reliability':{'fit_folder':str(folder)}},tmp_path)
    assert len(rows)==1
    assert rows[0]['calibrations_complete']==22
    assert rows[0]['calibrations_total']==22
    assert rows[0]['process_liveness_verified'] is False
    assert rows[0]['human_fit_accepted'] is False
