"""Derive task/capsule hooks from frozen qualified executors and reviewers."""
import ast,hashlib

GPU_PARENT='c08836cabd41e28f044a2dd5eff829b706dc93e2c428472f8cc9700e6980a45a'
VALIDATION_PARENT='ee305223da2322f25432934cbd30d47a90abcf19cf0318328b3be73d682f06e3'
COLLECTOR_PARENT='0ef6df529cd05b247edcdaba6b4309e1507c03723bf703ac6f5487d650159d6b'


def checked(raw,expected):
    if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('The frozen parent changed')
    return raw.decode('utf-8')


def once(text,old,new):
    if text.count(old)!=1:raise ValueError('Expected source fragment once: '+old[:80])
    return text.replace(old,new)


def derive_gpu(raw):
    text=checked(raw,GPU_PARENT).replace('human_bridge','native_link').replace('HumanBridgeEvidenceCapsule','NativeLinkEvidenceCapsule')
    before,after=ast.parse(raw),ast.parse(text)
    for name in ('worker_environment','validate_counts','verify_old_anchor','merge_worker_results','physical_device','child','run_stage'):
        left=next(n for n in before.body if isinstance(n,ast.FunctionDef) and n.name==name)
        right=next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name==name)
        if ast.dump(left,include_attributes=False)!=ast.dump(right,include_attributes=False):raise ValueError('Protected native executor changed: '+name)
    return text.encode('utf-8')


def derive_validation(raw):
    text=checked(raw,VALIDATION_PARENT).replace('human_bridge','native_link')
    text=once(text,'noisy_images=540','noisy_images=720').replace('all540images','all720images')
    ast.parse(text);return text.encode('utf-8')


def derive_collector(raw):
    text=checked(raw,COLLECTOR_PARENT).replace('\r\n','\n').replace('human_bridge','native_link').replace('HumanBridgeEvidenceCapsule','NativeLinkEvidenceCapsule')
    text=once(text,'from tools.build_native_link_native import ADDITIONS','from tools.build_native_link_jobs import ADDITIONS')
    text=text.replace('review_human_native_evidence','review_native_link_evidence')
    text=text.replace('input_compression_coverage','native_link_coverage')
    # verify() retains all existing raw-spike, source, gate and clock checks.
    start=text.index('def collect(')
    text=text[:start]
    return text
