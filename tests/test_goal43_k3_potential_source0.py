import ast
from hashlib import sha256

import numpy as np
import pytest

from tools import build_goal43_k3_potential_source0 as builder
from tools import review_goal43_k3_potential_source0 as reviewer


def test_worker_replays_seven_before_first_other_forward():
    code = builder.worker_source()
    compile(code, "<exact-K3-source0-test>", "exec")
    assert code.count("model.intermediate(spikes)") == 1
    assert code.index('if report["forwards_completed"] >= 7:') < code.index("model.intermediate(spikes)")
    assert 'require(row["exact_cue_replay"]' in code
    assert 'row.get("early_cues") == FIXTURE["expected_early_cues"]' in code


def test_sorted_payload_preserves_the_ID_cue_mapping(tmp_path):
    code = ast.parse(builder.worker_source())
    flush = next(node for node in ast.walk(code) if isinstance(node,ast.FunctionDef) and node.name=="flush_chunk")
    ns = dict(root=tmp_path,np=np,batch_indices=[6,1,3],batch_arrays=[np.full((2,400),i) for i in [6,1,3]],
              report={"chunks":[]},digest_path=lambda path:sha256(path.read_bytes()).hexdigest())
    exec(compile(ast.Module(body=[flush],type_ignores=[]),"<sorted-K3-payload-test>","exec"),ns)
    ns["flush_chunk"]()
    with np.load(tmp_path/"early_cues.npz",allow_pickle=False) as data:
        assert data["ids"].tolist() == [1,3,6] and data["ids"].dtype == np.int32
        assert data["early_cues"][:,0,0].tolist() == [1,3,6]
    assert ns["report"]["chunks"][0]["indices"] == [1,3,6] and ns["batch_arrays"] == []


def test_reviewer_requires_archived_cues_on_all_seven_replays():
    ids = np.arange(builder.N,dtype=np.int32)
    values = np.zeros((builder.N,2,400),dtype=np.float64)
    first = [60,226,367,88,204,64,84]
    order = first + sorted(set(ids.tolist()) - set(first))
    rows = []
    for index in order:
        values[index,0,0] = index / 1000.
        pair = values[index]
        metadata = dict(index=index,noise_level=.68,jpeg_sha256=str(index),expected_conv3={"global_sum":index})
        rows.append(dict(metadata,observed_conv3=metadata["expected_conv3"],archived_conv3=metadata["expected_conv3"],
                         exact_conv3=True,early_cues=reviewer.array_identity(pair),
                         nonzero_channels=np.count_nonzero(pair,axis=1).tolist(),max_cues=pair.max(axis=1).tolist()))
    for row in rows[:builder.GATE]:
        row["exact_cue_replay"] = True
    fixture = dict(rows=rows,expected_early_cues=[row["early_cues"] for row in rows[:builder.GATE]])
    reviewer.review_bank(ids,values,rows,fixture)
    rows[6]["exact_cue_replay"] = False
    with pytest.raises(ValueError,match="first seven archived"):
        reviewer.review_bank(ids,values,rows,fixture)
