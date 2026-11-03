"""Private visual-only source plus the registered background-variance physics; no human heads/targets."""
import base64,hashlib,inspect,json,lzma
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from behavioral.pilot.common import sha

def with_code_file(base_path,base_sha,overlay,patch_path,patch_sha,destination):
    """The same deterministic stored ZIP, with bounded streaming memory."""
    import hashlib,json,zipfile
    from pathlib import Path
    base_path,patch_path,destination=map(Path,(base_path,patch_path,destination))
    def digest(path):
        with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    if destination.exists():raise FileExistsError('Never overwrite assembled immutable source')
    if digest(base_path)!=base_sha or digest(patch_path)!=patch_sha:raise ValueError('Base/patch byte identity differs')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(base_path) as base,zipfile.ZipFile(patch_path) as patch:
        bm=json.loads(base.read('source_manifest.json'));pm=json.loads(patch.read('source_manifest.json'));final=overlay['source_manifest']
        for archive,manifest in ((base,bm),(patch,pm)):
            if len(archive.namelist())!=len(set(archive.namelist())) or set(archive.namelist())!=set(manifest['files'])|{'source_manifest.json'}:raise ValueError('Uninventoried source member')
        if (pm.get('package_role')!='native_background_variance_overlay_v1' or pm.get('human_supervision_used') is not False or final.get('human_supervision_used') is not False or pm['contains_human_data']
                or pm['human_outcomes_included'] or pm['contains_vision_weights'] or overlay['replacements_base64']):raise ValueError('Only registered private patch files required')
        prefixes=('behavioral/','bridge/','validation_evidence/','input_anchor/')
        if any((not n.startswith(prefixes) and n not in ('decision/background_variance.py','decision/background_variance_validation.py','decision/variable_background_graph.py')) or any(p in ('','..') or '\\' in p or ':' in p for p in n.split('/')) for n in pm['files']):raise ValueError('Unsafe or forbidden patch path')
        if set(final['files'])!=set(bm['files'])|set(pm['files']):raise ValueError('Final source member set differs')
        # Verify also superseded base bytes; source provenance is never inferred
        # from an unexamined central directory or a cache hit.
        for name,expected in bm['files'].items():
            with base.open(name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:raise ValueError('Private base member changed')
        with zipfile.ZipFile(destination,'x',zipfile.ZIP_STORED) as out:
            for name in sorted([*final['files'],'source_manifest.json']):
                info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.create_system=3;info.external_attr=0o600<<16
                if name=='source_manifest.json':out.writestr(info,json.dumps(final,sort_keys=True,separators=(',',':')).encode());continue
                archive=patch if name in pm['files'] else base;hash_state=hashlib.sha256()
                with archive.open(name) as src,out.open(info,'w') as dst:
                    while True:
                        block=src.read(1024*1024)
                        if not block:break
                        hash_state.update(block);dst.write(block)
                if hash_state.hexdigest()!=final['files'][name]:raise ValueError('Assembled member differs')
    return digest(destination)

def header(job,overlay,private,patch):
    encoded=lambda value:base64.b64encode(lzma.compress(json.dumps(value,sort_keys=True,separators=(',',':')).encode())).decode()
    text='import base64,hashlib,io,json,lzma,zipfile\nfrom pathlib import Path\n'
    text+='JOB=json.loads(lzma.decompress(base64.b64decode('+repr(encoded(job))+')))\n'
    text+='OVERLAY=json.loads(lzma.decompress(base64.b64decode('+repr(encoded(overlay))+')))\n'
    text+=inspect.getsource(with_code_file)+'\n'
    namespace={};exec(compile(text,'exact_private_patch_literals','exec'),namespace)
    temporary=(Path(job['directory'])/'header_source_check.zip').resolve()
    if not temporary.is_relative_to((ROOT/'dist').resolve()):raise ValueError('Header verification path escaped dist')
    actual=namespace['with_code_file'](private,sha(private),namespace['OVERLAY'],patch,sha(patch),temporary)
    if actual!=job['bundle_sha256'] or sha(temporary)!=sha(job['bundle_path']):raise ValueError('Notebook assembly is not byte-identical')
    temporary.unlink()  # Verified duplicate of the retained canonical source ZIP.
    text+="_base=[p for p in Path('/kaggle/input').rglob('wang_source.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['bundle_assembly']['base_sha256']]\n_patch=[p for p in Path('/kaggle/input').rglob('wang_patch.bin') if hashlib.sha256(p.read_bytes()).hexdigest()==JOB['private_patch_input']['sha256']]\nif len(_base)!=1 or len(_patch)!=1:raise ValueError('Exact privatebase and reviewedpatch required')\n_output=Path('/kaggle/temp')/(JOB['job']+'-assembled.zip')\n_actual=with_code_file(_base[0],JOB['bundle_assembly']['base_sha256'],OVERLAY,_patch[0],JOB['private_patch_input']['sha256'],_output)\nif _actual!=JOB['bundle_sha256']:raise ValueError('Assembled source identity differs')\nBUNDLE_BASE64=base64.b64encode(_output.read_bytes()).decode()\n"
    return text
