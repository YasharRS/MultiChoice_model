"""Preserve qualified native stepping; derive only declared input hooks."""
import ast,hashlib

PARENTS=dict(gpu='753fb0daaa554245875cf61165e1796adca564ee36ed39dc0fc54938d642212e',
 validation='a07a0fa5070aba9e3bbc6f0de82e63c103e656a322a9cb88e474e4367000e031',
 collector='0ef6df529cd05b247edcdaba6b4309e1507c03723bf703ac6f5487d650159d6b')


def once(text,old,new):
    if text.count(old)!=1:raise ValueError('Expected unchanged scope marker: '+old[:70])
    return text.replace(old,new)


def derive(raw,kind):
    if hashlib.sha256(raw).hexdigest()!=PARENTS[kind]:raise ValueError('Frozen source parent changed')
    text=raw.decode('utf-8')
    if kind in ('gpu','validation'):
        text=text.replace('input_compression','human_head_contrast')
        if kind=='gpu':
            text=once(text,'from bridge.evidence_capsule import EvidenceCapsule','from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule as EvidenceCapsule')
            before,after=ast.parse(raw),ast.parse(text)
            for name in ('worker_environment','validate_counts','verify_old_anchor','merge_worker_results','physical_device','child','run_stage'):
                left=next(n for n in before.body if isinstance(n,ast.FunctionDef) and n.name==name)
                right=next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name==name)
                if ast.dump(left,include_attributes=False)!=ast.dump(right,include_attributes=False):raise ValueError('Protected executor changed: '+name)
        return text.encode('utf-8')
    text=text.replace('\r\n','\n').replace('human_bridge','human_head_contrast')
    text=once(text,'from tools.build_human_head_contrast_native import ADDITIONS','from tools.build_human_head_contrast_jobs import ADDITIONS')
    text=once(text,'from bridge.human_head_contrast_capsule import HumanBridgeEvidenceCapsule as EvidenceCapsule','from bridge.human_bridge_capsule import HumanBridgeEvidenceCapsule as EvidenceCapsule')
    text=once(text,'import validate_rows,verify_old_anchor','import evidence as independent_evidence,validate_rows,verify_old_anchor')
    text=once(text,'else:e[slot]=capsule.evidence(name,item)',"else:e[slot]=independent_evidence(capsule.evidence(name,item),setting['input_compression'],item,task,capsule.classes)")
    text=once(text,"input_audit['spec']==dict(evidence_case=name,mapping_sha256=case['mapping_sha256'])","input_audit['spec']==setting['input_compression'] and input_audit['original_mapping_sha256']==case['mapping_sha256']")
    return text[:text.index('def collect(')]
