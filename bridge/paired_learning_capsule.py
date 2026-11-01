# Paired-learning adapter; preserved parent bridge/frozen_case_capsule.py SHA256 9b8000522aa6a02ae004032a92ec9074d1eef0c0e87bcad92566ff75096d5ed2.
"""Portable single-SNN-case evidence; checkpoint AND activation stay explicit."""
from pathlib import Path
import json
import numpy as np
from .data import sha256,TASKS


class PairedLearningEvidenceCapsule:
    def __init__(self,root,manifest_sha256,task,checkpoint_sha256):
        self.root=Path(root).resolve();path=self.root/'manifest.json'
        if sha256(path)!=manifest_sha256:raise ValueError('Case evidence manifest changed')
        m=json.loads(path.read_text());self.manifest=m;self.task=task
        if (m['schema']!='prepared_paired_learning_case_evidence_v1' or m['status']!='prepared' or m['task']!=task
                or m['human_data_included'] or m['wang_simulated'] or m['snn_training'] or m['test_training']
                or m['case'] not in ('original','physical_initial','sg','class_stdp')):
            raise ValueError('Wrong per-SNN-case sensory scope')
        identity=m['identity'];self.classes=tuple(m['classes'])
        if task!='3class':raise ValueError('Only independently studied K3 paired learning is portable here')
        arm={'sg':'sg','class_stdp':'stdp'}.get(m['case'])
        if arm is not None and identity.get('learning_arm')!=arm:
            raise ValueError('Distinct SG/class-STDP learning identity was substituted')
        if (self.classes!=TASKS[task][0] or identity['classes']!=list(self.classes)
                or identity['checkpoint_sha256']!=checkpoint_sha256 or identity['task']!=task):
            raise ValueError('Wrong task, class order or checkpoint for this SNN case')
        if (m['case']=='original')!=(identity['channel_threshold_sha256'] is None):
            raise ValueError('Physical activation identity is missing or was silently substituted')
        selected=json.loads(self.bound('visual_train_selection.json',m['selection_sha256']).read_text())
        if (selected['case']!=m['case'] or selected['identity']!=identity or
                selected['test_used_for_selection'] or selected['human_outcomes_used']):
            raise ValueError('Wrong or outcome-contaminated visual TRAIN lock')
        self.cases=m['cases'];self.arrays={};self.samples={}
        if set(self.cases)!={'causal-kernel'}:raise ValueError('One exact frozen case per capsule required')
        case=self.cases['causal-kernel']
        mapping=self.bound(case['mapping_relative_path'],case['mapping_sha256'])
        meta=json.loads(self.bound('mapping.json',case['mapping_metadata_sha256']).read_text())
        review=json.loads(self.bound('training_review.json',case['training_review_sha256']).read_text())
        if (meta['schema']!='causal_cumulative_kernel_mapping_v1' or meta['npz_sha256']!=case['mapping_sha256']
                or meta['classes']!=list(self.classes) or meta['family']!='causal_cumulative_anchored_rff'
                or meta['representation']!=case['representation'] or not meta['temporal'] or meta['bias']
                or meta['positive_scale95']!=case['positive_scale95'] or not np.isfinite(case['positive_scale95'])
                or case['positive_scale95']<=0):
            raise ValueError('Wrong causal kernel mapping or clean TRAIN scale')
        if (review['schema']!='independently_verified_paired_learning_kernel_TRAIN_v1' or review['status']!='verified'
                or review['case']!=m['case'] or review['case_identity']!=identity or review['task']!=task
                or review['model_sha256']!=case['mapping_sha256'] or review['model_metadata_sha256']!=case['mapping_metadata_sha256']
                or review['contexts_replayed']!=41 or review['normal_equation_fits_checked']!=369
                or review['max_relative_residual']>1e-8 or review['test_or_human_labels_used_for_fitting'] or review['wang_simulated']):
            raise ValueError('TRAIN nomination/normal-equation proof does not match this case')
        provenance=meta['fit_manifest']['provenance']
        if provenance['case']!=m['case'] or any(provenance.get(key)!=value for key,value in identity.items()):
            raise ValueError('Learned mapping was trained with different weights or channel thresholds')
        if provenance['proof_sha256']!=m['cache_proof_sha256']:
            raise ValueError('Actual frozen feature source differs')
        self.arrays['causal-kernel']={}
        for split,entry in case['splits'].items():
            if split not in ('test_clean','test_noisy'):raise ValueError('Unknown sensory split')
            with np.load(self.bound(entry['relative_path'],entry['sha256']),allow_pickle=False) as a:
                evidence=a['evidence'].copy();labels=a['labels'].copy();noise=a['noise'].copy();sources=a['source_ids'].copy()
            n=entry['n'];k=len(self.classes)
            if (evidence.shape!=(n,30,k) or labels.shape!=(n,) or noise.shape!=(n,) or sources.shape!=(n,)
                    or labels.dtype.kind not in 'iu' or np.any((labels<0)|(labels>=k))
                    or not np.isfinite(evidence).all() or np.any(evidence<0) or not np.isfinite(noise).all()):
                raise ValueError('Malformed ordered sensory evidence')
            rows=[dict(source_id=str(sources[i]),label=int(labels[i]),noise_level=float(noise[i]),split=split) for i in range(n)]
            if any(r['source_id'].split('/',1)[0]!=self.classes[r['label']] for r in rows):
                raise ValueError('Sensory source/class identity differs')
            if len({(r['source_id'],r['noise_level']) for r in rows})!=n:raise ValueError('Repeated sensory image/noise row')
            evidence.setflags(write=False);self.arrays['causal-kernel'][split]=evidence;self.samples[split]=rows
        if set(self.samples)!={'test_clean','test_noisy'}:raise ValueError('Both full evaluation splits required')
        k=len(self.classes);clean=self.samples['test_clean'];noisy=self.samples['test_noisy']
        if len(clean)!=36*k or len(noisy)!=180*k or any(r['noise_level']!=0 for r in clean):
            raise ValueError('Incomplete clean/noisy sensory coverage')
        labels={r['source_id']:r['label'] for r in clean}
        if len(labels)!=36*k or any(sum(label==c for label in labels.values())!=36 for c in range(k)):
            raise ValueError('Wrong clean class/source balance')
        expected={(s,n,c) for s,c in labels.items() for n in (.68,.74,.8,.86,.92)}
        if {(r['source_id'],r['noise_level'],r['label']) for r in noisy}!=expected:
            raise ValueError('Noise/source identity does not match the clean set')

    def bound(self,relative,digest):
        path=(self.root/relative).resolve()
        if path==self.root or not path.is_relative_to(self.root) or sha256(path)!=digest:
            raise ValueError('Changed or unsafe portable evidence file')
        return path

    def gain_hz(self,name,multiplier):
        if not np.isfinite(multiplier) or multiplier<0:raise ValueError('Invalid global sensory gain')
        return 40.*float(multiplier)/self.cases[name]['positive_scale95']

    def evidence(self,name,item):
        split,index=item['split'],item['index']
        if index<0 or index>=len(self.samples[split]) or any(self.samples[split][index][key]!=item[key] for key in ('source_id','label','noise_level')):
            raise ValueError('Image/label/noise/rate schedule misalignment')
        return self.arrays[name][split][index].copy()
