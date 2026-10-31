"""A supervised, class-modulated STDP control with up to eight real winners.

The original convolutional reference uses k3=8. This variant keeps its spatial
inhibition but reinforces each winner according to that winner's assigned class.
It is a class-specific teaching rule, not an exact reproduction of Mozafari's
single-winner/global-reward implementation. No target label selects a winner.
"""
from __future__ import annotations
import numpy as np
import torch
from SpykeTorch import functional as sf,snn
from .reward import RewardLearning


class MultiWinnerLearning(RewardLearning):
    def __init__(self,model,mapping,*,ap=.0004,an=-.0003,use_stabilizer=False):
        super().__init__(model,mapping,family='rstdp',ap=ap,an=an)
        if model.k3!=8 or model.r3!=1:raise ValueError('Registered original Conv3 k3=8/r3=1 required')
        self.use_stabilizer=bool(use_stabilizer)
        device=model.conv3.weight.device
        self.reward=snn.STDP(model.conv3,(self.ap,self.an),self.use_stabilizer,0,1).to(device)
        self.punish=snn.STDP(model.conv3,(-self.ap,self.ap*.125),self.use_stabilizer,0,1).to(device)

    @torch.no_grad()
    def context(self,x):
        trace=self.model._layers(x,3,training=False)
        inputs=sf.pad(sf.pooling(trace[2][1],2,2),(2,2,2,2))
        potential=sf.pointwise_inhibition(trace[3][2].clone());wave=potential.sign()
        winners=sf.get_k_winners(potential,self.model.k3,self.model.r3,wave)
        return inputs,potential,wave,winners

    @torch.no_grad()
    def update_context(self,inputs,potential,wave,winners,label):
        label=int(label)
        if label<0 or label>int(self.mapping.max()):raise ValueError('Invalid visual TRAIN class')
        channels=[int(w[0]) for w in winners]
        if len(channels)>8 or len(set(channels))!=len(channels):raise ValueError('At most eight distinct physical channels required')
        for channel,y,x in winners:
            if not 0<=channel<len(self.mapping) or not bool((wave[:,channel,y,x]>0).any()):
                raise ValueError('A selected plasticity winner has no real spike')
        self.totals[f'images_class_{label}']+=1
        if not winners:
            self.totals['silence']+=1;self.totals[f'silence_class_{label}']+=1;return -1
        correct=[w for w in winners if int(self.mapping[int(w[0])])==label]
        wrong=[w for w in winners if int(self.mapping[int(w[0])])!=label]
        if correct:
            self.reward.update_all_learning_rate(self.ap*self.reward_factor,self.an*self.reward_factor)
            self.reward(inputs,potential,wave,correct)
        if wrong:
            self.punish.update_all_learning_rate(-self.ap*self.punish_factor,self.ap*.125*self.punish_factor)
            self.punish(inputs,potential,wave,wrong)
        for channel in channels:self.winners[channel]+=1
        self.totals['correct']+=len(correct);self.totals['wrong']+=len(wrong)
        self.totals['reward']+=len(correct);self.totals['punish']+=len(wrong)
        self.totals['winner_updates']+=len(winners);self.totals[f'winner_updates_class_{label}']+=len(winners)
        self.totals[f'updates_class_{label}']+=1;self.totals['images_with_update']+=1
        choice=int(self.mapping[channels[0]])
        self.totals['first_winner_correct' if choice==label else 'first_winner_wrong']+=1
        return choice

    def adapt(self,stats):
        winners=stats.get('correct',0)+stats.get('wrong',0)
        if winners:
            self.reward_factor=.05+stats.get('wrong',0)/winners
            self.punish_factor=.05+stats.get('correct',0)/winners

    def metadata(self):
        return dict(super().metadata(),plasticity_variant='multiwinner_class_modulated',kwta=8,inhibition_radius=1,
            use_stabilizer=self.use_stabilizer,
            teaching_signal='class-specific per actual winner; not a single global reward',
            correct_wrong_counter_unit='plasticity winners, not classified images',
            adaptive_denominator='actual non-silent plasticity winners',target_label_used_to_select_winners=False,
            paper_replication=False,source='Supervised local three-factor STDP control; k3/r3 from original Kherad convolutional code')
