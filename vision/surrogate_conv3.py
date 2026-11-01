"""Prospective Conv3-only surrogate-gradient control; importing never trains.

The physical forward path retains the saved incoming-mass thresholds and real
latched first-crossing events. Only its backward derivative is replaced by an
explicit smooth first-event approximation. This is supervised global gradient
learning, not local STDP/R-STDP or an exact biological learning-rule claim.
The bias-free teacher head is diagnostic/training machinery, never Wang input.
"""
from __future__ import annotations
from dataclasses import dataclass
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from SpykeTorch import functional as sf
from .model import first_crossing_events
from .homeostatic_controls import IncomingMassVisionModel
from .balanced_retraining import layer_hash,unique_cpu_state
from .checkpoints import state_sha256

CLASSES=('cow','dog','horse')
PREFIXES=(5,10,15,20,25,30)
SETTINGS=dict(conv1_t=5.,conv2_t=5.,conv3_t=10.)


@torch.no_grad()
def lower_layer_inputs(model,spikes):
    """Run the unchanged frozen prefix once; share this image only across arms."""
    if (not isinstance(model,IncomingMassVisionModel) or model.training
            or tuple(spikes.shape)!=(30,2,262,262) or spikes.device!=model.conv3.weight.device):
        raise ValueError('Eval-mode physical parent and30x2x262x262 encoded TRAIN input required')
    if not bool(torch.isfinite(spikes).all()) or not bool(((spikes==0)|(spikes==1)).all()):
        raise ValueError('Encoded inputs must contain only physical binary spike flags')
    trace=model._layers(spikes,2,training=False)
    inputs=sf.pad(sf.pooling(trace[2][1],2,2),(2,2,2,2)).detach()
    if tuple(inputs.shape)!=(30,400,19,19):raise ValueError('Conv3 input geometry changed')
    return inputs


class _FirstEvents(torch.autograd.Function):
    @staticmethod
    def forward(ctx,potentials,thresholds,slope):
        if (potentials.ndim!=4 or not len(potentials) or thresholds.shape!=(potentials.shape[1],)
                or potentials.device!=thresholds.device or not potentials.is_floating_point()
                or not bool(torch.isfinite(potentials).all()) or not bool(torch.isfinite(thresholds).all())
                or bool((thresholds<=0).any()) or not math.isfinite(float(slope)) or slope<=0):
            raise ValueError('Finite potentials, positive fixed channel thresholds and smooth slope required')
        ctx.save_for_backward(potentials.detach(),thresholds.detach())
        ctx.slope=float(slope)
        # STRICT > is the IncomingMassVisionModel rule, including exact equality.
        wave=(potentials>thresholds[None,:,None,None]).to(torch.uint8)
        return first_crossing_events(wave).to(potentials.dtype)

    @staticmethod
    def backward(ctx,grad_output):
        potentials,thresholds=ctx.saved_tensors
        with torch.enable_grad():
            raw=potentials.detach().requires_grad_(True)
            relative=(raw-thresholds[None,:,None,None])/thresholds[None,:,None,None]
            # Smooth arctan hazard has nonzero finite tails. Its survival product
            # gives a differentiable first-event approximation only in BACKWARD.
            hazard=.5+torch.atan(ctx.slope*relative)/math.pi
            survival=torch.cumprod(1-hazard,dim=0)
            prior=torch.cat((torch.ones_like(survival[:1]),survival[:-1]),dim=0)
            soft_events=hazard*prior
            grad,=torch.autograd.grad(soft_events,raw,grad_outputs=grad_output,
                                     create_graph=False,retain_graph=False)
        if not bool(torch.isfinite(grad).all()):raise RuntimeError('Nonfinite surrogate gradient')
        return grad,None,None


def surrogate_first_events(potentials,thresholds,*,slope=10.):
    """Exactly binary first events in forward; arctan-survival derivative only."""
    return _FirstEvents.apply(potentials,thresholds,float(slope))


def regional_first_events(events):
    if tuple(events.shape)!=(30,400,15,15):raise ValueError('Expected30x400x15x15 physical first-event maps')
    # Nine disjoint5x5 regions; preserve the temporal axis and channel ordering.
    return events.reshape(30,400,3,5,3,5).sum(dim=(3,5))


@dataclass
class SurrogateConv3Output:
    events:torch.Tensor
    regional:torch.Tensor
    logits:torch.Tensor
    potentials:torch.Tensor


def _cpu_clone(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {key:_cpu_clone(v) for key,v in value.items()}
    if isinstance(value,list):return [_cpu_clone(v) for v in value]
    if isinstance(value,tuple):return tuple(_cpu_clone(v) for v in value)
    return copy.deepcopy(value)


class Conv3SurrogateLearner:
    """One explicit training step at a time; the matched driver owns all budgets.

    No data loader, TEST access, epoch loop or remote submission exists here.
    The future driver must cap training at2epochs, group source holdouts, reuse
    identical clean/noisy presentations for both learning arms, and retain its
    schedule/RNG/cursor in addition to this learner's exact optimizer state.
    """
    def __init__(self,model,*,classes=CLASSES,learning_rate=.0004,surrogate_slope=10.,
                 seed=0,grad_clip_norm=1.,preprocessing='gray_background',parent_identity=None):
        if (not isinstance(model,IncomingMassVisionModel) or tuple(classes)!=CLASSES
                or preprocessing!='gray_background' or seed!=0
                or {name:float(getattr(model,name)) for name in SETTINGS}!=SETTINGS
                or tuple(model.conv3.weight.shape)!=(400,400,5,5)
                or tuple(model.conv2.weight.shape)!=(400,4,16,16)
                or tuple(model.conv1.weight.shape)!=(4,2,5,5)
                or model.conv3_channel_thresholds is None):
            raise ValueError('The matched threeclass physical parent, saved thresholds and gray_background are required')
        if (not math.isfinite(learning_rate) or not 0<learning_rate<=.01
                or not math.isfinite(surrogate_slope) or not 0<surrogate_slope<=100
                or not math.isfinite(grad_clip_norm) or grad_clip_norm<=0):
            raise ValueError('Finite bounded learning rate/surrogate and positive gradient limit required')
        for layer in (1,2,3):
            weight=getattr(model,f'conv{layer}').weight
            if weight.dtype!=torch.float32 or not bool(torch.isfinite(weight).all()) or bool(((weight<0)|(weight>1)).any()):
                raise ValueError('Matched physical weights must be finite float32 within[0,1]')
        self.model=model.eval();self.classes=tuple(classes);self.learning_rate=float(learning_rate)
        self.surrogate_slope=float(surrogate_slope);self.grad_clip_norm=float(grad_clip_norm)
        self.preprocessing=preprocessing;self.seed=seed;self.parent_identity=copy.deepcopy(parent_identity)
        self.initial_parameter_sha256=state_sha256(model)
        if parent_identity is not None:
            if (parent_identity.get('parameter_sha256')!=self.initial_parameter_sha256
                    or parent_identity.get('profile')!=preprocessing):
                raise ValueError('Explicit original parent parameter/preprocessing identity differs')
        self.frozen_layers={str(i):layer_hash(model,i) for i in (1,2)}
        self.thresholds=model.conv3_channel_thresholds.detach().clone()
        self.threshold_metadata=copy.deepcopy(model.channel_threshold_metadata())
        for p in model.parameters():p.requires_grad_(False)
        model.conv3.weight.requires_grad_(True)
        device=model.conv3.weight.device;devices=[] if device.type=='cpu' else [device.index or 0]
        # The diagnostic head seed must not advance the driver's random streams.
        with torch.random.fork_rng(devices=devices):
            self.head=nn.Linear(3600,len(classes),bias=False,device=device,dtype=torch.float32)
            generator=torch.Generator(device=device).manual_seed(seed)
            nn.init.kaiming_uniform_(self.head.weight,a=math.sqrt(5),generator=generator)
        self.optimizer=torch.optim.Adam([model.conv3.weight,*self.head.parameters()],lr=learning_rate,weight_decay=0.)
        self._optimizer_contract=_cpu_clone(self.optimizer.state_dict()['param_groups'])
        self.step_count=0;self.zero_input_skips=0
        self.assert_frozen()

    def _guard(self):
        if self.model.training or self.head.bias is not None:raise RuntimeError('Physical inference or bias-free teacher contract changed')
        if {name:float(getattr(self.model,name)) for name in SETTINGS}!=SETTINGS:
            raise RuntimeError('Physical scalar thresholds changed')
        if not torch.equal(self.model.conv3_channel_thresholds,self.thresholds):raise RuntimeError('Frozen channel thresholds changed')
        expected={id(self.model.conv3.weight),id(self.head.weight)}
        actual={id(p) for group in self.optimizer.param_groups for p in group['params']}
        if expected!=actual or any(getattr(self.model,f'conv{i}').weight.requires_grad for i in (1,2)):
            raise RuntimeError('Only Conv3 and the diagnostic head may receive gradient updates')
        groups=self.optimizer.state_dict()['param_groups']
        if (len(groups)!=len(self._optimizer_contract) or any(
                {k:v for k,v in group.items() if k!='params'}!={k:v for k,v in expected.items() if k!='params'}
                for group,expected in zip(groups,self._optimizer_contract))):
            raise RuntimeError('Registered optimizer hyperparameters changed')

    def assert_frozen(self):
        self._guard()
        if {str(i):layer_hash(self.model,i) for i in (1,2)}!=self.frozen_layers:
            raise RuntimeError('Frozen Conv1/2 weight hashes changed')
        weight=self.model.conv3.weight
        if not bool(torch.isfinite(weight).all()) or bool(((weight<0)|(weight>1)).any()):
            raise RuntimeError('Conv3 left the physical[0,1] interval')
        if self.model.channel_threshold_metadata()!=self.threshold_metadata:
            raise RuntimeError('Saved physical activation metadata changed')
        return dict(frozen_layers=dict(self.frozen_layers),threshold_sha256=self.threshold_metadata['sha256'])

    def forward_inputs(self,conv3_inputs):
        self._guard()
        if (tuple(conv3_inputs.shape)!=(30,400,19,19) or conv3_inputs.device!=self.model.conv3.weight.device
                or conv3_inputs.requires_grad or not bool(torch.isfinite(conv3_inputs).all())
                or not bool(((conv3_inputs==0)|(conv3_inputs==1)).all())):
            raise ValueError('Detached unchanged binary Conv1/2 inputs with physical geometry required')
        raw=self.model.conv3(conv3_inputs.float())
        events=surrogate_first_events(raw,self.thresholds,slope=self.surrogate_slope)
        regional=regional_first_events(events)
        # A fixed25-neuron spatial scale, no per-image/noise normalization.
        causal_features=regional.reshape(30,3600).cumsum(dim=0)/25.
        logits=self.head(causal_features)
        return SurrogateConv3Output(events,regional,logits,raw)

    def step_inputs(self,conv3_inputs,label):
        if type(label) is not int or label not in range(3):raise ValueError('A threeclass visual TRAIN label is required')
        self.optimizer.zero_grad(set_to_none=True)
        output=self.forward_inputs(conv3_inputs)
        if not bool(conv3_inputs.any()):
            # Avoid Adam's retained momentum changing weights on a blank control.
            if bool(output.events.any()) or bool(output.logits.any()):raise RuntimeError('Zero input fabricated forward activity')
            self.zero_input_skips+=1
            return dict(updated=False,zero_input=True,events=0,loss=math.log(3.),choice=None,step=self.step_count)
        logits=output.logits[torch.tensor(PREFIXES,device=output.logits.device)-1]
        target=torch.full((len(PREFIXES),),label,device=logits.device,dtype=torch.long)
        loss=F.cross_entropy(logits,target)
        if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite supervised training loss')
        loss.backward()
        if self.model.conv3.weight.grad is None or self.head.weight.grad is None:
            raise RuntimeError('Surrogate Conv3/head gradient path was disconnected')
        conv3_norm=float(self.model.conv3.weight.grad.detach().norm())
        head_norm=float(self.head.weight.grad.detach().norm())
        norm=nn.utils.clip_grad_norm_([self.model.conv3.weight,self.head.weight],self.grad_clip_norm,error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():self.model.conv3.weight.clamp_(0.,1.)
        self.step_count+=1
        if self.step_count%200==0:self.assert_frozen()
        final=output.logits[-1].detach();unique=int((final==final.max()).sum())==1
        return dict(updated=True,zero_input=False,events=int(output.events.detach().sum()),
            loss=float(loss.detach()),choice=int(final.argmax()) if unique else None,gradient_norm_before_clip=float(norm),
            conv3_gradient_norm_before_clip=conv3_norm,head_gradient_norm_before_clip=head_norm,step=self.step_count)

    def step(self,spikes,label):
        return self.step_inputs(lower_layer_inputs(self.model,spikes),label)

    def metadata(self):
        return dict(schema='conv3_surrogate_pilot_v1',classes=list(self.classes),geometry=[30,400,15,15],
            preprocessing=self.preprocessing,model_class='IncomingMassVisionModel',model_settings=dict(SETTINGS),
            initial_parameter_sha256=self.initial_parameter_sha256,parent_identity=copy.deepcopy(self.parent_identity),
            frozen_layers=dict(self.frozen_layers),channel_thresholds=copy.deepcopy(self.threshold_metadata),
            learning_rate=self.learning_rate,optimizer='Adam',weight_decay=0.,surrogate_slope=self.surrogate_slope,
            surrogate='backward_only_arctan_hazard_times_prior_survival; exact_hard_latched_first_crossings_forward',
            teacher=dict(type='Linear3600to3',bias=False,features='causal cumulative3x3regional firstevents dividedbyfixed25',
                prefixes=list(PREFIXES),objective='mean sixprefix crossentropy',used_for_Wang=False),
            maximum_epochs=2,seed=self.seed,gradient_clip_norm=self.grad_clip_norm,step_count=self.step_count,
            zero_input_skips=self.zero_input_skips,plasticity='global supervised surrogate backpropagation; not local STDP or RSTDP',
            SNN_weight_update_layers=[3],TEST_used=False,human_data_used=False,human_fit_accepted=False)

    def training_state(self):
        self.assert_frozen()
        return dict(schema='conv3_surrogate_pilot_resume_v1',metadata=self.metadata(),
            model_state=_cpu_clone(unique_cpu_state(self.model)),head_state=_cpu_clone(self.head.state_dict()),
            optimizer_state=_cpu_clone(self.optimizer.state_dict()))

    def load_training_state(self,state):
        if state.get('schema')!='conv3_surrogate_pilot_resume_v1':raise ValueError('Unknown SG learner resume schema')
        current=self.metadata();stored=state['metadata']
        fields=('schema','classes','geometry','preprocessing','model_class','model_settings','initial_parameter_sha256',
                'parent_identity','frozen_layers','channel_thresholds','learning_rate','optimizer','weight_decay',
                'surrogate_slope','surrogate','teacher','maximum_epochs','seed','gradient_clip_norm','plasticity','SNN_weight_update_layers',
                'TEST_used','human_data_used','human_fit_accepted')
        if any(current[key]!=stored[key] for key in fields):raise ValueError('SG resume parent, learning rule or activation contract changed')
        if type(stored['step_count']) is not int or stored['step_count']<0 or type(stored['zero_input_skips']) is not int or stored['zero_input_skips']<0:
            raise ValueError('Invalid SG resume counters')
        live=self.model.state_dict();payload=state['model_state']
        if set(payload)!=set(live):raise ValueError('Resume physical state keys changed')
        aliases={};mutable=self.model.conv3.weight.data_ptr()
        for key,tensor in live.items():
            value=payload[key]
            if (not torch.is_tensor(value) or value.shape!=tensor.shape or value.dtype!=tensor.dtype
                    or not bool(torch.isfinite(value).all())):raise ValueError('Malformed resume physical tensor')
            identity=(tensor.data_ptr(),tuple(tensor.shape),tuple(tensor.stride()))
            if identity in aliases and not torch.equal(value.cpu(),aliases[identity].cpu()):
                raise ValueError('Aliased physical checkpoint tensors disagree')
            aliases[identity]=value
            if tensor.data_ptr()==mutable:
                if bool(((value<0)|(value>1)).any()):raise ValueError('Resume Conv3 weight outside physical interval')
            elif not torch.equal(value.cpu(),tensor.cpu()):raise ValueError('Resume changed a frozen physical tensor')
        head=state['head_state'];live_head=self.head.state_dict()
        if set(head)!=set(live_head) or any(not torch.is_tensor(head[k]) or head[k].shape!=v.shape
                or head[k].dtype!=v.dtype or not bool(torch.isfinite(head[k]).all()) for k,v in live_head.items()):
            raise ValueError('Malformed diagnostic teacher head')
        optimizer=state['optimizer_state'];groups=optimizer.get('param_groups',[])
        if (set(optimizer)!={'state','param_groups'} or len(groups)!=1 or
                {k:v for k,v in groups[0].items() if k!='params'}!=
                {k:v for k,v in self._optimizer_contract[0].items() if k!='params'}):
            raise ValueError('Resume changed registered Adam hyperparameters')
        ids=groups[0]['params'];parameters=[self.model.conv3.weight,self.head.weight]
        if len(ids)!=2 or len(set(ids))!=2 or any(type(i) is not int for i in ids) or set(optimizer['state'])-set(ids):
            raise ValueError('Resume optimizer parameter identity/count changed')
        if (stored['step_count']==0 and optimizer['state']) or (stored['step_count']>0 and set(optimizer['state'])!=set(ids)):
            raise ValueError('Resume optimizer state/counter coverage differs')
        for identifier,parameter in zip(ids,parameters):
            if identifier not in optimizer['state']:continue
            entry=optimizer['state'][identifier]
            if set(entry)!={'step','exp_avg','exp_avg_sq'}:raise ValueError('Unexpected Adam resume state')
            step=entry['step']
            if (not torch.is_tensor(step) or step.shape!=torch.Size([]) or step.dtype!=torch.float32
                    or not bool(torch.isfinite(step).all()) or float(step)!=stored['step_count']):
                raise ValueError('Resume Adam step/counter changed')
            for key in ('exp_avg','exp_avg_sq'):
                value=entry[key]
                if (not torch.is_tensor(value) or value.shape!=parameter.shape or value.dtype!=parameter.dtype
                        or not bool(torch.isfinite(value).all()) or key=='exp_avg_sq' and bool((value<0).any())):
                    raise ValueError('Malformed Adam moment tensor')
        # All declared inputs are validated before touching a live learner. Roll
        # back even an unexpected backend load error rather than leaving a half
        # restored model available to a caller that catches the exception.
        before=self.training_state()
        try:
            self.model.load_state_dict(payload,strict=True);self.head.load_state_dict(head,strict=True)
            self.optimizer.load_state_dict(optimizer)
            self.step_count=stored['step_count'];self.zero_input_skips=stored['zero_input_skips']
            self.assert_frozen()
        except BaseException:
            self.model.load_state_dict(before['model_state'],strict=True);self.head.load_state_dict(before['head_state'],strict=True)
            self.optimizer.load_state_dict(before['optimizer_state'])
            self.step_count=before['metadata']['step_count'];self.zero_input_skips=before['metadata']['zero_input_skips']
            raise
