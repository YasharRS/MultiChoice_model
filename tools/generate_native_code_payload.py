"""Give visual-only native code its own strict assembler, no human-head alias."""
import ast,hashlib
from pathlib import Path

def generate(root):
    root=Path(root);src=(root/'tools/human_head_payload.py').read_text();tree=ast.parse(src)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='with_heads_file')
    function=ast.get_source_segment(src,node).replace('def with_heads_file(','def with_code_file(')
    function=function.replace("pm.get('package_role')!='qualified_code_and_human_heads_overlay_v1'", "pm.get('package_role')!='native_parameter_search_code_overlay_v1' or pm.get('human_supervision_used') is not False or final.get('human_supervision_used') is not False")
    function=function.replace("prefixes=('human_evidence/','behavioral/','bridge/','validation_evidence/','input_anchor/')", "prefixes=('behavioral/','bridge/','validation_evidence/','input_anchor/')")
    header_source=(root/'tools/build_human_head_contrast_jobs.py').read_text();header_tree=ast.parse(header_source)
    node=next(n for n in header_tree.body if isinstance(n,ast.FunctionDef) and n.name=='header')
    header=ast.get_source_segment(header_source,node).replace('with_heads_file','with_code_file')
    prefix='"""Strict private visual-only native code assembly; no human heads/targets."""\nimport base64,hashlib,inspect,json,lzma\nfrom pathlib import Path\nROOT=Path(__file__).resolve().parents[1]\nfrom behavioral.pilot.common import sha\n\n'
    text=prefix+function+'\n\n'+header+'\n';ast.parse(text)
    target=root/'tools/native_code_payload.py'
    if target.exists():raise FileExistsError('Keep generated assembler immutable')
    target.write_text(text,encoding='utf-8');return dict(path=str(target),sha256=hashlib.sha256(text.encode()).hexdigest())

if __name__=='__main__':print(generate(Path(__file__).resolve().parents[1]))
