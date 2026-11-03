"""Explicit new coupling controls alongside the unchanged protected H capsule.

The old visual-only and exact-human-head guards remain intact. New heads
have their own schema, payload hashes and declared numeric-search scope.
"""
from copy import deepcopy
import json
import numpy as np
from .incumbent_wang_capsule import EvidenceCapsule as ProtectedCapsule
from .wang_bo_capsule_v2 import MeanPreservingEvidence
from .data import sha256
from behavioral.research.connector_gpu import batch_input as preserved_batch_input

EXTRA_MANIFEST_SHA256='89855bec1234abba35e43886ffd6c0fb30bf238eb157541529ea654e2e810cb0'


class EvidenceCapsule(ProtectedCapsule):
    def __init__(self, root, manifest_sha256, task, checkpoint_sha256):
        super().__init__(root,manifest_sha256,task,checkpoint_sha256)
        extra=self.root.parent/'coupling_evidence';path=extra/'manifest.json'
        if sha256(path)!=EXTRA_MANIFEST_SHA256:raise ValueError('Exact separately registered coupling payload required')
        m=json.loads(path.read_text(encoding='utf-8'))
        if (m['schema']!='explicit_native_aware_coupling_evidence_v1' or m['task']!=task
                or m['identity']!=self.manifest['identity'] or m['classes']!=list(self.classes)
                or m['base_human_manifest_sha256']!=manifest_sha256 or m['base_case']!='source_0'
                or m['base_head_sha256']!=self.cases['source_0']['mapping_sha256']
                or m['raw_human_records_included'] or m['human_response_targets_included'] or m['SNN_training']
                or not m['human_supervision_used']):raise ValueError('Wrong or misleading coupling training scope')
        head=np.load(self.bound(self.human_contexts['source_0']['head_path'],m['base_head_sha256']),allow_pickle=False)
        def payload(relative,digest):
            target=(extra/relative).resolve()
            if not target.is_relative_to(extra.resolve()) or sha256(target)!=digest:raise ValueError('Changed/unsafe new coupling payload')
            return target
        self.coupling_manifest=m
        for name,record in m['cases'].items():
            if (name in self.cases or record['bias'] or record['output']!='relu_causal_linear_head'
                    or record['normalized_probabilities_are_sensory_input']
                    or record['positive_scale95']!=self.cases['source_0']['positive_scale95']):raise ValueError('Frozen scale or new link declaration changed')
            matrix=np.load(payload(record['mixing_path'],record['mixing_sha256']),allow_pickle=False)
            weights=np.load(payload(record['head_path'],record['head_sha256']),allow_pickle=False)
            if (matrix.shape!=(3,3) or weights.shape!=head.shape or matrix.dtype!=np.float64 or weights.dtype!=np.float64
                    or not np.isfinite(matrix).all() or not np.isfinite(weights).all()
                    or not np.array_equal(np.diag(matrix),np.ones(3)) or np.linalg.norm(matrix-np.eye(3))>.05+1e-12):
                raise ValueError('Bounded unbiased head-mixing contract violated')
            np.testing.assert_array_equal(weights,head@matrix)
            with np.load(payload(record['evidence_path'],record['evidence_sha256']),allow_pickle=False) as z:
                if set(z.files)!={'evidence','labels','noise','source_ids'}:raise ValueError('Only model evidence/stimulus metadata may travel')
                e,labels,noise,sources=(z[n].copy() for n in ('evidence','labels','noise','source_ids'))
            rows=self.samples['test_noisy']
            if (e.shape!=(len(rows),30,3) or e.dtype!=np.float64 or not np.isfinite(e).all() or np.any(e<0)
                    or labels.shape!=(len(rows),) or noise.shape!=(len(rows),) or sources.shape!=(len(rows),)):
                raise ValueError('Malformed new raw nonnegative evidence')
            if any(int(labels[i])!=row['label'] or float(noise[i])!=row['noise_level'] or str(sources[i])!=row['source_id'] for i,row in enumerate(rows)):
                raise ValueError('New head stimulus/class/noise order differs')
            e.setflags(write=False)
            self.cases[name]=dict(record);self.arrays[name]={'test_noisy':e}

    def evidence(self,name,item):
        if name not in self.coupling_manifest['cases']:return super().evidence(name,item)
        if item['split']!='test_noisy' or type(item['index']) is not int:raise ValueError('Presented noisy stimulus required')
        i=item['index']
        if not 0<=i<len(self.samples['test_noisy']):raise ValueError('New-head index outside known stimuli')
        row=self.samples['test_noisy'][i]
        if any(item[n]!=row[n] for n in ('source_id','label','noise_level')):raise ValueError('Native stimulus alignment changed')
        return self.arrays[name]['test_noisy'][i].copy()


def batch_input(capsule,batch,cfg):
    name=batch['setting']['evidence_case']
    if (not isinstance(capsule,EvidenceCapsule) or name not in capsule.cases or cfg.n_choices!=3
            or cfg.batch_size!=20 or cfg.dt_ms!=.1 or cfg.duration_ms!=3000.
            or cfg.stim_on_ms!=50. or cfg.stim_off_ms!=1050. or batch['setting']['window_ms']!=1000.):
        raise ValueError('Original full-circuit clock and explicit new coupling scope required')
    view=MeanPreservingEvidence(capsule,batch['setting']['contrast'])
    neutral=deepcopy(batch);neutral['setting']['contrast']=1.
    e,gain,valid,parameters,schedule=preserved_batch_input(view,neutral,cfg)
    if not np.isfinite(e).all() or np.any(e<0) or np.any(schedule<0) or e.max()*gain*.0001>1:
        raise ValueError('Invalid physical Hz/Bernoulli domain; never clip it')
    audit=dict(spec=dict(evidence_case=name,mapping_sha256=capsule.cases[name]['mapping_sha256']),
        human_supervision_used=name!='causal-kernel',visual_TRAIN_only=name=='causal-kernel',
        raw_human_records_included=False,human_response_targets_included=False,
        probabilities_used_as_sensory_input=False,per_image_normalization=False,
        static_clean_visual_TRAIN_q95=capsule.cases[name]['positive_scale95'],
        new_head_control=name in capsule.coupling_manifest['cases'],
        input_program='bounded_preReLU_coupling_rawevidence_to_native_Hz_v29',
        trials=[dict(slot=slot,**batch['items'][slot]) for slot in valid])
    return e,gain,valid,parameters,schedule,audit
