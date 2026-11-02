"""Explicit native-choice-surrogate-trained K4 heads; raw sensory evidence."""
from .human_bridge_capsule import HumanBridgeEvidenceCapsule,batch_input

LEARNING='human_TRAIN_CE_through_conditional_native_choice_surrogate'


class NativeLinkEvidenceCapsule(HumanBridgeEvidenceCapsule):
    def __init__(self,root,manifest_sha256,task,checkpoint_sha256):
        super().__init__(root,manifest_sha256,task,checkpoint_sha256)
        m=self.manifest
        if (task!='4class' or m.get('head_learning_method')!=LEARNING
                or m.get('surrogate_probabilities_are_sensory_input') is not False
                or m.get('native_input_transform')!='raw_rectified_evidence'
                or not m.get('independent_source_TRAIN_review_sha256')
                or not m.get('independent_subject_TRAIN_review_sha256')):
            raise ValueError('Explicit reviewed native-link learning scope required')
        if set(self.human_contexts)!={f'{group}_{i}' for group in ('source','subject') for i in range(5)}:
            raise ValueError('All ten independently reviewed K4 heads required')
        visual=self.base.cases['causal-kernel']['mapping_sha256']
        for name,record in self.human_contexts.items():
            group,fold=name.split('_')
            if (record['grouping']!=group or record['outer_fold']!=int(fold)
                    or record['source_frozen_RFF_mapping_sha256']!=visual
                    or record.get('head_learning_method')!=LEARNING
                    or record.get('surrogate_temperature_used_as_native_parameter') is not False):
                raise ValueError('Wrong fold, frozen basis or learning/native boundary')
