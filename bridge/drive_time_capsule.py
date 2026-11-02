"""Explicit human-TRAIN heads with an immutable ORIGINAL visual-TRAIN scale.

This is a separate schema. The visual-only and prior human-head capsules are
unchanged, and a newly learned head's own quantile is never substituted.
"""
from pathlib import Path
import json,re
import numpy as np
from .data import sha256
from .frozen_case_capsule import FrozenCaseEvidenceCapsule


SCHEMA='human_TRAIN_drive_time_connector_evidence_v1'
ANCHOR='immutable_original_visual_cleanTRAIN_positive_q95'


class DriveTimeEvidenceCapsule:
    def __init__(self,root,manifest_sha256,task,checkpoint_sha256):
        self.root=Path(root).resolve();path=self.root/'manifest.json'
        if self.root.name!='human_evidence' or sha256(path)!=manifest_sha256:raise ValueError('Exact explicit connector manifest required')
        m=json.loads(path.read_text(encoding='utf-8'))
        if (m['schema']!=SCHEMA or m['task']!=task or m['scale_anchor']!=ANCHOR or not m['human_supervision_used']
                or m['raw_human_records_included'] or m['human_response_targets_included'] or m['SNN_training']
                or m['probabilities_are_sensory_input'] or m['reference_directory']!='evidence_inputs'):
            raise ValueError('Wrong human supervision/scale/physical-input scope')
        self.base=FrozenCaseEvidenceCapsule(self.root.parent/'evidence_inputs',m['reference_manifest_sha256'],task,checkpoint_sha256)
        if m['identity']!=self.base.manifest['identity'] or m['classes']!=list(self.base.classes):raise ValueError('SNN identity or class order changed')
        self.task,self.classes,self.samples=task,self.base.classes,self.base.samples;self.manifest=m
        self.cases=dict(self.base.cases);self.arrays=dict(self.base.arrays);self.human_contexts=m['contexts']
        anchor=self.base.cases['causal-kernel']['positive_scale95']
        if m['fixed_visual_positive_scale95']!=anchor or not self.human_contexts:raise ValueError('Original fixed task scale required')
        for name,c in self.human_contexts.items():
            if (not re.fullmatch(r'(source|subject)_[0-4]__(full|drive_time)',name) or name!=c['context']+'__'+c['objective_family']
                    or not c['independently_TRAIN_probe_qualified'] or c['held_responses_used_for_learning']
                    or c['bias'] or c['output']!='relu_causal_linear_head' or c['positive_scale95']!=anchor
                    or c['scale_anchor']!=ANCHOR or c['normalized_probabilities_are_sensory_input']):raise ValueError('Wrong output head qualification/anchor')
            w=np.load(self.bound(c['head_path'],c['mapping_sha256']),allow_pickle=False)
            if w.shape!=(256,len(self.classes)) or w.dtype!=np.float64 or not np.isfinite(w).all():raise ValueError('Exact float64 causal head required')
            with np.load(self.bound(c['evidence_path'],c['evidence_sha256']),allow_pickle=False) as z:
                if set(z.files)!={'evidence','labels','noise','source_ids'}:raise ValueError('Only evidence and stimulus identities may be transported')
                e,labels,noise,sources=(z[n].copy() for n in ('evidence','labels','noise','source_ids'))
            samples=self.samples['test_noisy'];n=len(samples)
            if e.shape!=(n,30,len(self.classes)) or e.dtype!=np.float64 or not np.isfinite(e).all() or np.any(e<0):raise ValueError('Thirty ordered finite raw evidence bins required')
            if labels.shape!=noise.shape or labels.shape!=sources.shape or labels.shape!=(n,):raise ValueError('Stimulus metadata geometry differs')
            if any(int(labels[i])!=r['label'] or float(noise[i])!=r['noise_level'] or str(sources[i])!=r['source_id'] for i,r in enumerate(samples)):raise ValueError('Evidence/image alignment changed')
            available={r['source_id'] for r in samples}
            if not set(c['allowed_TRAIN_source_ids'])<=available:raise ValueError('Unknown TRAIN source')
            if c['context'].startswith('subject_') and set(c['allowed_TRAIN_source_ids'])!=available:raise ValueError('Subject-fold stimuli differ')
            e.setflags(write=False);self.arrays[name]={'test_noisy':e};self.cases[name]=dict(c,family='human_TRAIN_native_drive_time_corrected_head',representation='regional_sum',temporal=True)

    def bound(self,relative,digest):
        path=(self.root/relative).resolve()
        if path==self.root or not path.is_relative_to(self.root) or sha256(path)!=digest:raise ValueError('Unsafe or changed connector payload')
        return path

    def gain_hz(self,name,multiplier):
        if name not in self.cases or not np.isfinite(multiplier) or multiplier<=0:raise ValueError('Positive task-wide native gain required')
        return 40.*multiplier/self.base.cases['causal-kernel']['positive_scale95']

    def evidence(self,name,item):
        if name=='causal-kernel':return self.base.evidence(name,item)
        if name not in self.human_contexts or item['split']!='test_noisy':raise ValueError('Presented stimuli of declared human head required')
        i=item['index']
        if type(i) is not int or not 0<=i<len(self.samples['test_noisy']):raise ValueError('Unknown stimulus index')
        row=self.samples['test_noisy'][i]
        if any(item[k]!=row[k] for k in ('source_id','label','noise_level')):raise ValueError('Stimulus identity changed')
        return self.arrays[name]['test_noisy'][i].copy()


def batch_input(capsule,batch,cfg):
    from behavioral.research.connector_gpu import batch_input as core
    if cfg.batch_size!=20 or cfg.dt_ms!=.1 or cfg.duration_ms!=3000 or cfg.stim_off_ms!=1050:raise ValueError('Fixed full-native clock/replicas required')
    e,g,valid,parameters,schedule=core(capsule,batch,cfg);name=batch['setting']['evidence_case'];maximum=float(e.max()*g)
    if maximum*.0001>=1:raise ValueError('Physical Poisson probability domain exceeded')
    audits=[dict(slot=s,source_id=i['source_id'],index=i.get('index'),control=i.get('control'),mapping_sha256=capsule.cases[name]['mapping_sha256'],human_head_applied=name!='causal-kernel' and 'control' not in i) for s,i in enumerate(batch['items']) if i is not None]
    return e,g,valid,parameters,schedule,dict(spec=dict(evidence_case=name,mapping_sha256=capsule.cases[name]['mapping_sha256']),trials=audits,
        maximum_rate_hz=maximum,human_supervision_used=name!='causal-kernel',raw_human_records_included=False,image_normalization=False,neural_equations_changed=False,
        scale_anchor=ANCHOR,original_visual_scale95=capsule.base.cases['causal-kernel']['positive_scale95'])
