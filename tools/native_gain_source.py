"""Derive only a declared gain hook from the qualified native executor."""
from pathlib import Path
import ast,hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.human_head_contrast_source import derive as qualified


def once(text,old,new):
    if text.count(old)!=1:raise ValueError('Expected exact native gain source marker: '+old[:70])
    return text.replace(old,new)


def derive(raw,kind):
    if kind in ('gpu','validation'):
        text=qualified(raw,kind).decode().replace('human_head_contrast','native_gain')
        if kind=='gpu':text=once(text,'from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule as EvidenceCapsule','from bridge.native_link_capsule import NativeLinkEvidenceCapsule as EvidenceCapsule')
        return text.encode()
    text=raw.decode().replace('\r\n','\n')
    if kind=='plan':
        text=text.replace('native_link','native_gain').replace('native-link-','native-gain-')
        text=once(text,"    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan", "    for b in plan['batches']:b['setting']['input_compression']=dict(gain_fraction=.25 if b['phase']==DATA_PHASE else 1.,contrast_fraction=1.)\n    for c in plan['candidates']:c['input_compression']=dict(gain_fraction=.25,contrast_fraction=1.)\n    plan['coverage']['conditions']=[c['id'] for c in plan['candidates']]\n    plan['coverage']['scope']='quarter_gain_K4_human_foldheads_R1'\n    plan['plan_sha256']=fingerprint(plan);dispatch(plan);return plan")
        text=once(text,"setting=deepcopy(batch['setting'])","setting=deepcopy(batch['setting']);spec=setting.pop('input_compression')\n            if spec!=dict(gain_fraction=.25,contrast_fraction=1.):raise ValueError('Only the registered gain fraction')")
        text=once(text,"batch['setting']!=reference:","batch['setting']!=dict(reference,input_compression=dict(gain_fraction=1.,contrast_fraction=1.)):")
        return text.encode()
    if kind=='collector':
        text=text.replace('native_link','native_gain')
        text=once(text,'from behavioral.research.native_gain_validation import validate_rows,verify_old_anchor','from behavioral.research.native_gain_validation import evidence as independent_evidence,validate_rows,verify_old_anchor')
        text=once(text,'else:e[slot]=capsule.evidence(name,item)',"else:e[slot]=independent_evidence(capsule.evidence(name,item),setting['input_compression'],item,task,capsule.classes)")
        text=once(text,"input_audit['spec']==dict(evidence_case=name,mapping_sha256=case['mapping_sha256'])","input_audit['spec']==setting['input_compression'] and input_audit['original_mapping_sha256']==case['mapping_sha256']")
        text=text.replace('only_output_heads_changed=True','only_input_gain_changed=True,head_weights_changed=False')
        return text.encode()
    raise ValueError('Unknown native-gain adapter')


def prepare():
    pairs=(('plan','behavioral/research/native_link_plan.py','behavioral/research/native_gain_plan.py'),
        ('gpu','behavioral/research/input_compression_gpu.py','behavioral/research/native_gain_gpu.py'),
        ('validation','behavioral/research/input_compression_validation.py','behavioral/research/native_gain_validation.py'),
        ('collector','tools/collect_native_link.py','tools/collect_native_gain.py'))
    records=[]
    for kind,parent,target in pairs:
        p=ROOT/parent;t=ROOT/target
        if t.exists():raise FileExistsError('Do not overwrite a prepared native adapter')
        raw=derive(p.read_bytes(),kind);compile(raw.decode(),str(t),'exec');t.write_bytes(raw)
        records.append(dict(parent=parent,parent_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),target=target,target_sha256=hashlib.sha256(raw).hexdigest()))
    return records


if __name__=='__main__':
    import json
    print(json.dumps(prepare()))
