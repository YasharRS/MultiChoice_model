"""New kernel-capable capsule; original reader and completed producers stay unchanged.

Copied legacy validation source SHA256: 8acaebf7aeaf2615c394cf07ad631468d69abdb901bc549775d0f59bffbcca80
Only the new kernel metadata/review branch is added. All neural dynamics are elsewhere.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from .data import sha256


class KernelEvidenceCapsule:
    def __init__(self,root,manifest_sha256,task,checkpoint_sha256):
        self.root=Path(root).resolve();path=self.root/'manifest.json'
        if sha256(path)!=manifest_sha256:raise ValueError('Evidence bank manifest changed')
        manifest=json.loads(path.read_text())
        if (manifest['schema']!='prepared_robust_spike_evidence_bank_v1' or manifest['status']!='prepared' or
            manifest['human_data_included'] or manifest['wang_simulated'] or manifest['test_training']):raise ValueError('Wrong sensory evidence bank scope')
        spec=manifest['tasks'][task];self.classes=tuple(spec['classes']);self.task=task
        if len(self.classes)!=int(task[0]) or spec['checkpoint_sha256']!=checkpoint_sha256:raise ValueError('Sensory task/checkpoint differs')
        lock=self.bound('visual_train_selection.json',manifest['selection_sha256']);self.locked_selection=json.loads(lock.read_text())
        if self.locked_selection['test_used_for_selection'] or self.locked_selection['human_outcomes_used']:raise ValueError('Sensory selection used forbidden outcomes')
        self.cases=spec['cases'];self.arrays={};self.samples={};self.manifest=manifest
        for name,case in self.cases.items():
            if not np.isfinite(case['positive_scale95']) or case['positive_scale95']<=0:raise ValueError('Invalid clean TRAIN sensory scale')
            if case.get('mapping_bytes_embedded',True):mapping=self.bound(case['mapping_relative_path'],case['mapping_sha256'])
            else:
                mapping=self.root/case['mapping_relative_path']
                if len(case['mapping_sha256'])!=64 or any(c not in '0123456789abcdef' for c in case['mapping_sha256']):raise ValueError('Invalid archived mapping digest')
            meta=json.loads(self.bound(mapping.relative_to(self.root).with_suffix('.json').as_posix(),case['mapping_metadata_sha256']).read_text())
            calibrated=case['family']=='causal_calibrated_linear'
            kernel=case['family']=='causal_cumulative_anchored_rff'
            expected='causal_cumulative_kernel_mapping_v1' if kernel else 'spike_evidence_mapping_v1' if name=='original' else 'causal_calibrated_spike_mapping_v1' if calibrated else 'causal_temporal_spike_mapping_v1' if case['family']=='linear_temporal' else 'robust_spike_evidence_mapping_v1'
            if (meta['schema']!=expected or meta['npz_sha256']!=case['mapping_sha256'] or tuple(meta['classes'])!=self.classes or
                meta['positive_scale95']!=case['positive_scale95'] or meta['family']!=case['family'] or meta['representation']!=case['representation'] or
                meta.get('temporal',False)!=case.get('temporal',False)):
                raise ValueError('Sensory model metadata differs')
            if name!='original':
                by_case=self.locked_selection.get('schema') in ('locked_activation_case_selection_v1','locked_causal_train_selection_v1')
                selected=self.locked_selection['selection'][task].get(name if by_case else case['family'])
                if (selected is None or selected['model_sha256']!=case['mapping_sha256'] or selected['threshold']!=case['threshold'] or
                    selected['mode']!=case['drive_mode'] or meta['fit_manifest']['drive_mode']!=case['drive_mode'] or
                    meta['fit_manifest']['training_data']!='clean_and_noisy_visual_TRAIN_only'):
                    raise ValueError('Mapping differs from locked noisy TRAIN choice')
                if by_case and (selected['metadata_sha256']!=case['mapping_metadata_sha256'] or selected['family']!=case['family'] or selected['representation']!=case['representation']):raise ValueError('Case-specific mapping metadata differs')
                if calibrated and (self.locked_selection.get('schema')!='locked_causal_train_selection_v1' or
                    any(selected.get(key)!=case.get(key) or meta['fit_manifest'].get(key)!=case.get(key) for key in ('class_rms_beta','time_power'))):
                    raise ValueError('Causal calibration differs from its visual TRAIN lock')
            if kernel:
                proof=json.loads(self.bound(case['training_review_relative_path'],case['training_review_sha256']).read_text())
                if (proof['status']!='verified' or proof['task']!=task or proof['model_sha256']!=case['mapping_sha256']
                        or proof['test_or_human_labels_read'] or proof['wang_simulated']
                        or proof['contexts_replayed']!=41 or proof['max_relative_residual']>1e-8):
                    raise ValueError('Kernel TRAIN verification differs')
                original=self.bound(case['original_training_metadata_relative_path'],case['original_training_metadata_sha256'])
                if case['original_training_metadata_sha256']!=proof['model_metadata_sha256']:
                    raise ValueError('Kernel original metadata identity differs')
                original_meta=json.loads(original.read_text())
                for key in ('schema','classes','representation','gamma','positive_scale95','seed','family','temporal','bias','npz_sha256'):
                    if original_meta[key]!=meta[key]:raise ValueError('Kernel wrapper changed the TRAIN-locked model')
            self.arrays[name]={}
            for split,entry in case['splits'].items():
                if split not in ('test_clean','test_noisy'):raise ValueError('Unknown sensory split')
                p=self.bound(entry['relative_path'],entry['sha256'])
                with np.load(p,allow_pickle=False) as a:
                    e=a['evidence'].copy();labels=a['labels'].copy();noise=a['noise'].copy();ids=a['source_ids'].copy()
                n=entry['n'];k=len(self.classes)
                if (e.shape!=(n,30,k) or labels.shape!=(n,) or noise.shape!=(n,) or ids.shape!=(n,) or
                    labels.dtype.kind not in 'iu' or np.any((labels<0)|(labels>=k)) or not np.isfinite(noise).all() or
                    not np.isfinite(e).all() or np.any(e<0)):raise ValueError('Malformed sensory arrays')
                rows=[dict(source_id=str(ids[i]),label=int(labels[i]),noise_level=float(noise[i]),split=split) for i in range(n)]
                if len({(r['source_id'],r['noise_level']) for r in rows})!=n:raise ValueError('Duplicate sensory source/noise rows')
                if split in self.samples and self.samples[split]!=rows:raise ValueError('Sensory row order differs across mappings')
                self.samples[split]=rows;e.setflags(write=False);self.arrays[name][split]=e
            if set(self.arrays[name])!={'test_clean','test_noisy'}:raise ValueError('Both diagnostic sensory splits required')
        k=len(self.classes);expected_clean=36*k;noises=(.68,.74,.8,.86,.92)
        if len(self.samples['test_clean'])!=expected_clean or len(self.samples['test_noisy'])!=5*expected_clean:
            raise ValueError('Incomplete clean/noisy sensory coverage')
        clean={r['source_id']:r['label'] for r in self.samples['test_clean']}
        if len(clean)!=expected_clean or any(r['noise_level']!=0 for r in self.samples['test_clean']):raise ValueError('Invalid clean sensory identities')
        if any(sum(c==i for c in clean.values())!=36 for i in range(k)):raise ValueError('Clean sensory classes are unbalanced')
        expected={(source,level,label) for source,label in clean.items() for level in noises}
        if {(r['source_id'],r['noise_level'],r['label']) for r in self.samples['test_noisy']}!=expected:
            raise ValueError('Noise levels/source classes do not match clean sensory coverage')

    def bound(self,relative,digest):
        path=(self.root/relative).resolve()
        if path==self.root or self.root not in path.parents or sha256(path)!=digest:raise ValueError('Evidence file outside capsule or hash differs')
        return path

    def gain_hz(self,name,multiplier):
        if not np.isfinite(multiplier) or multiplier<0:raise ValueError('Invalid sensory gain')
        return 40.*float(multiplier)/self.cases[name]['positive_scale95']

    def evidence(self,name,item):
        split=item['split'];index=item['index'];sample=self.samples[split][index]
        if index<0 or any(sample[key]!=item[key] for key in ('source_id','label','noise_level')):raise ValueError('Sensory identity/label/noise/index misalignment')
        return self.arrays[name][split][index].copy()
