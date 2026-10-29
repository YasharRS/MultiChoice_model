"""Mozafari-style reward/anti-STDP adapted to the existing 400-channel network.

The original 10-class MNIST architecture and its TEST-selected checkpoint loop
are not imported. Both controlled learning rules use the same frozen lower layers,
winner policy, initial weights, [0,1] bounds and stabilizer. Only the reinforcement
sign and adaptive reward/punishment scaling differ.
"""
from __future__ import annotations
from collections import Counter
import numpy as np
import torch
from SpykeTorch import functional as sf,snn

def assign_channels(class_means,seed=0):
    from scipy.optimize import linear_sum_assignment
    means=np.asarray(class_means,dtype=float)
    if means.ndim!=2 or not np.isfinite(means).all() or np.any(means<0):raise ValueError("Invalid clean-TRAIN channel responses")
    k,channels=means.shape
    if k not in (3,4) or channels!=400:raise ValueError("Expected three/four classes and 400 channels")
    order=np.random.default_rng(seed).permutation(k);capacities=np.full(k,channels//k)
    capacities[order[:channels%k]]+=1;slots=np.repeat(np.arange(k),capacities)
    preference=means-(means.sum(axis=0,keepdims=True)-means)/(k-1)
    rows,columns=linear_sum_assignment(-preference[slots].T)
    mapping=np.empty(channels,dtype=np.int64);mapping[rows]=slots[columns]
    return mapping

class RewardLearning:
    def __init__(self,model,mapping,*,family="rstdp",ap=.0004,an=-.0003):
        if family not in ("stdp","rstdp"):raise ValueError("Unknown learning rule")
        self.model=model;self.mapping=np.asarray(mapping,dtype=np.int64);self.family=family
        if self.mapping.shape!=(model.conv3.out_channels,) or self.mapping.min()<0:raise ValueError("Invalid channel/class map")
        self.ap,self.an=float(ap),float(an);device=model.conv3.weight.device
        self.reward=snn.STDP(model.conv3,(self.ap,self.an),True,0,1).to(device)
        self.punish=snn.STDP(model.conv3,(-self.ap,self.ap*.125),True,0,1).to(device)
        self.totals=Counter();self.winners=np.zeros(len(self.mapping),dtype=np.int64)
        self.reward_factor=self.punish_factor=1.

    @torch.no_grad()
    def context(self,x):
        trace=self.model._layers(x,3,training=False)
        inputs=sf.pad(sf.pooling(trace[2][1],2,2),(2,2,2,2))
        potential=sf.pointwise_inhibition(trace[3][2].clone());wave=potential.sign()
        winners=sf.get_k_winners(potential,1,0,wave)
        return inputs,potential,wave,winners

    @torch.no_grad()
    def update_context(self,inputs,potential,wave,winners,label):
        self.totals[f"images_class_{label}"]+=1
        if not winners:self.totals["silence"]+=1;self.totals[f"silence_class_{label}"]+=1;return -1
        channel=int(winners[0][0]);choice=int(self.mapping[channel]);self.winners[channel]+=1
        correct=choice==int(label);self.totals["correct" if correct else "wrong"]+=1
        if self.family=="stdp" or correct:
            factor=self.reward_factor if self.family=="rstdp" else 1.
            self.reward.update_all_learning_rate(self.ap*factor,self.an*factor)
            self.reward(inputs,potential,wave,winners);kind="reward" if self.family=="rstdp" else "stdp"
        else:
            self.punish.update_all_learning_rate(-self.ap*self.punish_factor,self.ap*.125*self.punish_factor)
            self.punish(inputs,potential,wave,winners);kind="punish"
        self.totals[kind]+=1;self.totals[f"updates_class_{label}"]+=1
        return choice

    def step(self,x,label):return self.update_context(*self.context(x),int(label))

    def adapt(self,epoch_stats):
        total=sum(epoch_stats.get(key,0) for key in ("correct","wrong","silence"))
        if total:
            # A nonzero floor prevents an all-silent or temporarily perfect batch
            # from permanently disabling learning. This adaptation is logged.
            self.reward_factor=.05+epoch_stats.get("wrong",0)/total
            self.punish_factor=.05+epoch_stats.get("correct",0)/total

    def metadata(self):
        return dict(family=self.family,mapping=self.mapping.tolist(),ap=self.ap,an=self.an,
            anti_ap=-self.ap,anti_an=self.ap*.125,use_stabilizer=True,bounds=[0,1],kwta=1,
            adaptive_floor=.05,reward_factor=self.reward_factor,punish_factor=self.punish_factor,
            totals=dict(self.totals),winner_counts=self.winners.tolist(),source="adapted Mozafari reward/anti-STDP, not MNIST architecture")
