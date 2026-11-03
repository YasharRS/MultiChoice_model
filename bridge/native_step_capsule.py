"""Explicit human-TRAIN rank1 native-residual heads, original fixed q95.

The frozen visual capsule remains visual-only. This separate type makes the
new supervision and limited numerical correction explicit to native workers.
"""
import json,re
from pathlib import Path
import numpy as np
from .data import sha256
from .frozen_case_capsule import FrozenCaseEvidenceCapsule
from .drive_time_capsule import batch_input,ANCHOR

SCHEMA='human_TRAIN_rank1_native_step_evidence_v29'
LEARNING='registered_scalar_step_on_frozen_human_TRAIN_rank1_native_residual_direction'


class NativeStepEvidenceCapsule:
    def __init__(self,root,manifest_sha256,task,checkpoint_sha256):
        self.root=Path(root).resolve();path=self.root/'manifest.json'
        if self.root.name!='human_evidence' or sha256(path)!=manifest_sha256:raise ValueError('Exact explicit residual manifest required')
        m=json.loads(path.read_text(encoding='utf8'))
        if (m['schema']!=SCHEMA or m['task']!=task or m['scale_anchor']!=ANCHOR
                or m.get('head_learning_method')!=LEARNING or not m['human_supervision_used']
                or not m.get('independent_TRAIN_review_sha256') or m['raw_human_records_included']
                or m['human_response_targets_included'] or m['SNN_training']
                or m['probabilities_are_sensory_input'] or m['reference_directory']!='evidence_inputs'):
            raise ValueError('Wrong supervision, scale or physical-input scope')
        self.base=FrozenCaseEvidenceCapsule(self.root.parent/'evidence_inputs',m['reference_manifest_sha256'],task,checkpoint_sha256)
        if m['identity']!=self.base.manifest['identity'] or m['classes']!=list(self.base.classes):raise ValueError('Frozen SNN/class identity changed')
        self.task,self.classes,self.samples=task,self.base.classes,self.base.samples;self.manifest=m
        self.cases=dict(self.base.cases);self.arrays=dict(self.base.arrays);self.human_contexts=m['contexts']
        anchor=self.base.cases['causal-kernel']['positive_scale95']
        if m['fixed_visual_positive_scale95']!=anchor or m.get('registered_gamma_values')!=[.25,.5] or not m.get('step_proposal_sha256') or not self.human_contexts:raise ValueError('Original fixed visual scale required')
        with np.load(self.base.root/'mapping.npz',allow_pickle=False) as original:prior=original['weights'].copy()
        norm=float(np.linalg.norm(prior))
        for name,c in self.human_contexts.items():
            if (not re.fullmatch(r'source_[0-4]__native_step_g(025|050)',name)
                    or name!=c['context']+'__native_step_'+c['gamma_id']
                    or not c['independently_TRAIN_probe_qualified'] or c['held_responses_used_for_learning']
                    or c['head_learning_method']!=LEARNING or c['bias'] or c['output']!='relu_causal_linear_head'
                    or c['positive_scale95']!=anchor or c['scale_anchor']!=ANCHOR
                    or c['normalized_probabilities_are_sensory_input'] or c['gamma'] not in (.25,.5)
                    or c['gamma_id']!={.25:'g025',.5:'g050'}[c['gamma']]
                    or c['qualification_scope']!='existing_direction_only_not_native_choice_improvement'
                    or c['maximum_pre_norm_relative_update']!=.25 or c['pre_norm_rank_limit']!=1
                    or c['source_frozen_RFF_mapping_sha256']!=self.base.cases['causal-kernel']['mapping_sha256']):
                raise ValueError('Wrong rank1 head qualification, clock or scale')
            w=np.load(self.bound(c['head_path'],c['mapping_sha256']),allow_pickle=False)
            d=np.load(self.bound(c['direction_path'],c['direction_sha256']),allow_pickle=False)
            if (w.shape!=(256,len(self.classes)) or d.shape!=w.shape or w.dtype!=np.float64 or d.dtype!=np.float64
                    or not np.isfinite(w).all() or not np.isfinite(d).all()
                    or np.linalg.matrix_rank(d,tol=1e-10)>1 or not np.allclose(d.sum(axis=1),0.,rtol=0,atol=1e-10)):
                raise ValueError('Malformed finite class-relative rank1 correction')
            if c['parent_direction_sha256']!=c['direction_sha256'] or not c['parent_gamma1_head_sha256']:
                raise ValueError('Exact qualified parent direction/head identity required')
            step=float(np.linalg.norm(c['gamma']*anchor*d)/norm);raw=prior+c['gamma']*anchor*d;rawnorm=float(np.linalg.norm(raw))
            if step>.25 or rawnorm<=0 or not np.allclose(w,raw*(norm/rawnorm),rtol=0,atol=1e-12):
                raise ValueError('Rank1 update exceeds its domain or changes norm transport')
            with np.load(self.bound(c['evidence_path'],c['evidence_sha256']),allow_pickle=False) as z:
                if set(z.files)!={'evidence','labels','noise','source_ids'}:raise ValueError('Only evidence and stimulus identity may be uploaded')
                e,labels,noise,sources=(z[n].copy() for n in ('evidence','labels','noise','source_ids'))
            samples=self.samples['test_noisy'];n=len(samples)
            if e.shape!=(n,30,len(self.classes)) or e.dtype!=np.float64 or not np.isfinite(e).all() or np.any(e<0):raise ValueError('Thirty ordered raw nonnegative bins required')
            if labels.shape!=noise.shape or labels.shape!=sources.shape or labels.shape!=(n,):raise ValueError('Stimulus metadata geometry differs')
            if any(int(labels[i])!=r['label'] or float(noise[i])!=r['noise_level'] or str(sources[i])!=r['source_id'] for i,r in enumerate(samples)):raise ValueError('Evidence/image alignment changed')
            available={r['source_id'] for r in samples};allowed=c['allowed_TRAIN_source_ids']
            if not allowed or len(allowed)!=len(set(allowed)) or not set(allowed)<=available:raise ValueError('Unknown or empty ownTRAIN source set')
            e.setflags(write=False);self.arrays[name]={'test_noisy':e}
            self.cases[name]=dict(c,family='human_TRAIN_rank1_native_step_head',representation='regional_sum',temporal=True)

    def bound(self,relative,digest):
        path=(self.root/relative).resolve()
        if path==self.root or not path.is_relative_to(self.root) or sha256(path)!=digest:raise ValueError('Unsafe or changed residual payload')
        return path

    def gain_hz(self,name,multiplier):
        if name not in self.cases or not np.isfinite(multiplier) or multiplier<=0:raise ValueError('Positive fixed task gain required')
        return 40.*multiplier/self.base.cases['causal-kernel']['positive_scale95']

    def evidence(self,name,item):
        if name=='causal-kernel':return self.base.evidence(name,item)
        if name not in self.human_contexts or item['split']!='test_noisy':raise ValueError('Declared presented-stimulus head required')
        i=item['index']
        if type(i) is not int or not 0<=i<len(self.samples['test_noisy']):raise ValueError('Unknown stimulus index')
        row=self.samples['test_noisy'][i]
        if any(item[k]!=row[k] for k in ('source_id','label','noise_level')):raise ValueError('Stimulus identity changed')
        return self.arrays[name]['test_noisy'][i].copy()
