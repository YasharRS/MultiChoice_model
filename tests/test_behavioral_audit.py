"""Explicit experimental semantics, retained bad rows and leakage-safe reserves."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
savemat = pytest.importorskip('scipy.io').savemat

from behavioral import audit
from behavioral.contract import category, parse_stimulus_name


def _xlsx(path, records):
    rows = []
    for r, values in enumerate(records, 1):
        cells=[]
        for c,value in enumerate(values):
            ref=f"{chr(65+c)}{r}"
            if isinstance(value,(int,float)):
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>')
        rows.append(f'<row r="{r}">'+''.join(cells)+'</row>')
    xml='<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'+''.join(rows)+'</sheetData></worksheet>'
    with zipfile.ZipFile(path,'w') as z:z.writestr('xl/worksheets/sheet1.xml',xml)


def test_four_choice_task_order_maps_to_vision_order_explicitly():
    assert category(1,'4class')==(1,'cow',1)
    assert category(2,'4class')==(2,'car',0)
    assert category(4,'4class')==(4,'pear',3)
    assert category(5,'4class')==(None,None,None)


def test_noise_comes_from_explicit_filename_suffix_not_a_range_heuristic():
    value=parse_stimulus_name("'dog7-066-153-0.92.jpg'")
    assert value['source_id']=='dog/dog7-066-153'
    assert value['noise_level']==.92
    assert parse_stimulus_name('dog7-066-153.jpg')['noise_level'] is None


def test_historical_headerless_metadata_quotes_and_row_order_are_retained(tmp_path):
    path=tmp_path/'metadata.xlsx'
    _xlsx(path,[[1,"'cow1-000-000-0.68.jpg'","'1'",1,"'block1_cow1-000-000-0.68.jpg'"],
                [2,"'dog2-000-000-0.92.jpg'","'5'",2,"'block2_dog2-000-000-0.92.jpg'"]])
    rows=audit.read_metadata_xlsx(path)
    assert len(rows)==2 and rows[0]['worksheet_row']==1
    assert rows[0]['image_name']=='cow1-000-000-0.68.jpg'
    assert rows[1]['block']==2 and rows[1]['noise_code']=='5'


def test_group_reservations_are_seeded_order_invariant_and_include_all_noise_variants():
    rows=[dict(task='3class',subject_id=f'3class:subject{s}',source_id=f'cow/image{i}',noise_level=noise)
          for s in range(5) for i in range(10) for noise in (.68,.74,.8,.86,.92)]
    reverse=[dict(row) for row in reversed(rows)]
    first=audit.assign_reservations(rows,seed=0)
    second=audit.assign_reservations(reverse,seed=0)
    assert first==second
    assert len(first['heldout_sources'])==2 and len(first['heldout_subjects']['3class'])==1
    for source in {r['source_id'] for r in rows}:
        assert len({r['source_split'] for r in rows if r['source_id']==source})==1


def test_session_names_take_explicit_precedence_over_conflicting_spreadsheet(tmp_path):
    repo=tmp_path/'repo';folder=repo/'data/3-class/final series 1';folder.mkdir(parents=True)
    _xlsx(folder/'33_metadata_table.xlsx',[[1,"'horse1-000-000-0.68.jpg'","'1'",3,"'mask'"],
                                        [1,"'cow1-000-000-0.68.jpg'","'1'",1,"'mask'"]])
    savemat(folder/'subject33_3-class_session.mat',dict(
        block1_names=np.array(['cow1-000-000-0.68.jpg','dog1-000-000-0.68.jpg'],dtype=object),
        block1_labels=[1,2]))
    rows,provenance,flags=audit._metadata(repo,'3class',33,1,folder,{})
    assert rows[0]['image_name']=='cow1-000-000-0.68.jpg'
    assert [row['label_task'] for row in rows]==[1,2]
    assert provenance['kind']=='session_block_names_and_labels'
    assert provenance['alternative_worksheet']['conflicting_rows']==2
    assert flags==['metadata_sources_disagree_session_selected']


def test_actual_mat_values_are_not_rescaled_and_invalid_rows_are_not_dropped(tmp_path,monkeypatch):
    repo=tmp_path/'repo';folder=repo/'data/3-class/final series 1';folder.mkdir(parents=True)
    relative='data/3-class/final series 1/15_block_1.mat';path=repo/relative
    savemat(path,{'data':dict(subID=15,block=1,block_labels=[1,2,3],responses=[1,2,np.nan],
        confidences=[0,100,150],reactionTimes=[.2,2000,.1],decisionTimes=[.1,1000,.5])})
    raw=path.read_bytes();blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    def git_metadata(repo,commit):
        blobs={relative:blob}
        for metadata in repo.rglob('*.xlsx'):
            payload=metadata.read_bytes()
            blobs[metadata.relative_to(repo).as_posix()]=hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\0'+payload).hexdigest()
        return {'pinned_commit':commit},blobs
    monkeypatch.setattr(audit,'_git_metadata',git_metadata)
    monkeypatch.setattr(audit,'_source_evidence',lambda repo,blobs:{'timing_contract':audit.TIMING_CONTRACT})
    _xlsx(folder/'15_metadata_table.xlsx',[[1,f"'{name}1-000-000-0.68.jpg'","'1'",i+1,"'mask'"]
        for i,name in enumerate(('cow','dog','horse'))])
    index={('3class',f'{name}/{name}1-000-000',.68):[dict(split='test_noisy',sample_index=i,
            relative_path=f'{name}/{name}1-000-000-0.68.png',label=i,class_name=name)]
           for i,name in enumerate(('cow','dog','horse'))}
    monkeypatch.setattr(audit,'vision_index',lambda path:(index,[]))
    out=tmp_path/'audit'
    result=audit.audit_repository(repo,tmp_path/'inventories',out)
    rows=json.loads((out/'trials.json').read_text())
    assert result['rows_total']==len(rows)==3
    assert rows[1]['reaction_time_s']==2000 and rows[1]['decision_time_s']==1000
    assert rows[0]['confidence_0_100']==0 and rows[1]['confidence_0_100']==100
    assert rows[2]['confidence_0_100']==150 and not rows[2]['observation_values_valid']
    assert 'reaction_precedes_cursor_departure' in rows[2]['flags']
    assert rows[2]['choice_task'] is None
    assert all('historical_capture_commit_unknown' in row['flags'] for row in rows)
    assert not any('nondecision' in key for key in rows[0])
