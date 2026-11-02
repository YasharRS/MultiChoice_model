"""Synthetic K4 calibration, provenance, stream alignment and leakage checks."""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import pytest
from behavioral.research.native_link_human_comparison import CONTEXTS,context_native,training_rows,native_rows,calibrate_train
from behavioral.research.pooled_protocol import training_signature
from tools.derive_native_link_observers import derive
from tools.fit_native_link_observers import check_native
from tools.review_native_link_observers import check_calibration
from behavioral.pilot.common import sha

ROOT=Path(__file__).resolve().parents[1]


def samples():
    human=[];native=[]
    for label in range(4):
        for noise in (.2,.8):
            for image in range(2):
                source=f'{label}/{image}';latency=.1+.12*label+.03*image+.1*noise;gap=1+2*label+image
                native.append(dict(noise_level=noise,label=label,source_id=source,choice=label,tie=False,timeout=False,L_s=latency,gap_hz=gap))
                for subject in range(2):
                    human.append(dict(trial_id=f'{label}-{noise}-{image}-{subject}',subject_id=f's{subject}',source_id=source,
                        noise_level=noise,true_label_vision=label,choice_vision=label,decision_time_s=2*latency,reaction_time_s=2*latency+.3,
                        confidence_0_100=20+10*gap,valid_choice=True,valid_DT=True,valid_RT=True,valid_C=True,valid_time_pair=True,source_context_valid=True))
    selected=sorted({r['source_id'] for r in human})[::2];train=[r for r in human if r['source_id'] in selected]
    fold=dict(train_ids=selected,validation_ids=sorted({r['source_id'] for r in human}-set(selected)),
        train_signature=training_signature(train),norms=dict(choice_jsd=.1,DT=.2,RT=.2,C=10.))
    return human,native,fold


def test_K4_adapters_are_exact_declared_derivations():
    for kind,parent,target in (('fit','fit_human_bridge_native.py','fit_native_link_observers.py'),
        ('review','review_human_bridge_observers.py','review_native_link_observers.py'),('compare','compare_human_bridge_native.py','compare_native_link_humans.py')):
        assert derive((ROOT/'tools'/parent).read_text(),kind)==(ROOT/'tools'/target).read_text()
    assert len(CONTEXTS)==10


def test_no_held_response_leakage_and_all_ten_own_heads_are_prespecified():
    human,native,fold=samples();old=training_rows(human,fold,'source');changed=deepcopy(human)
    for r in changed:
        if r['source_id'] in fold['validation_ids']:r.update(choice_vision=-1,decision_time_s=99,confidence_0_100=0)
    assert training_rows(changed,fold,'source')==old
    heads={name:[name] for name in CONTEXTS}
    for name in CONTEXTS:assert context_native(['reference'],heads,name) is heads[name]
    with pytest.raises(ValueError):context_native(['reference'],{},'source_0')


def test_K4_common_observer_and_independent_mean_time_proof(tmp_path):
    h,n,f=samples();train=training_rows(h,f,'source');nf=native_rows(n,f,'source');before=deepcopy(nf)
    fitted=calibrate_train(train,nf,4,f,tmp_path/'fit',limits=dict(histogram=10.,parametric=10.))
    assert fitted['status']=='TRAIN_calibrations_locked' and nf==before and not fitted['held_evaluation_performed']
    for c in fitted['calibrations']:
        proof=check_calibration(train,nf,f,c['calibration'])
        assert proof['status']=='verified' and abs(proof['time_optimality']['optimality_gap'])<1e-8
    assert fitted['calibrations'][0]['calibration']['training']['DT_mean_mae_s']<1e-12


def test_K4_timeouts_never_receive_fabricated_reports(tmp_path):
    h,n,f=samples();train=training_rows(h,f,'source');nf=native_rows(n,f,'source')
    for r in nf:r.update(choice=-1,timeout=True,L_s=None,gap_hz=None)
    fitted=calibrate_train(train,nf,4,f,tmp_path/'empty',limits=dict(histogram=1.,parametric=1.))
    assert fitted['status']=='invalid_calibrations_preserved'
    assert not any(c['status']=='converged' for c in fitted['calibrations'])


def test_native_bank_requires_all720_images_and_matching_actual_R1_streams(tmp_path):
    def save(name,value):
        p=tmp_path/name;p.write_text(json.dumps(value));return p
    def endpoints(name,rows):
        p=tmp_path/name;p.write_text(''.join(json.dumps(r)+'\n' for r in rows));return p
    rows=[dict(index=i,slot=i%20,label=i%4,source_id=f'source{i%144}',noise_level=(i//144+1)*.2,
        native_seed=2026110201,repeat=0,split='test_noisy',choice=i%4,tie=False,timeout=False,L_s=.2,gap_hz=2.) for i in range(720)]
    reference=endpoints('reference.jsonl',rows)
    old=save('reference_bank.json',dict(status='verified',jobs=[dict(task='4class',readout_eligible=True,endpoint_path=str(reference),endpoint_sha256=sha(reference))]))
    reg=dict(native_jobs=dict(sha256='manifest-proof'),reference_bank=dict(path=str(old)))
    candidates=[]
    for name in CONTEXTS:
        p=endpoints(name+'.jsonl',rows);candidates.append(dict(context=name,readout_eligible=True,native_paths=720,native_repeats_per_image=1,endpoint_path=str(p),endpoint_sha256=sha(p)))
    bank=dict(schema='native_link_K4_full_Wang_R1_bank_v1',status='verified',collector_sha256=sha(ROOT/'tools/collect_native_link.py'),jobs_manifest_sha256='manifest-proof',candidates=candidates)
    p=save('bank.json',bank);ref,heads=check_native(p,reg)
    assert len(ref)==720 and set(heads)==set(CONTEXTS)
    bad=deepcopy(rows);bad[0]['slot']=19
    head=endpoints('bad.jsonl',bad);bank['candidates'][0].update(endpoint_path=str(head),endpoint_sha256=sha(head));p=save('changed.json',bank)
    with pytest.raises(ValueError,match='pairing'):check_native(p,reg)
