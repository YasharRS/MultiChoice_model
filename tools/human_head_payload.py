"""Assemble a small reviewed code/head patch with an existing private base."""
import base64,hashlib,io,json,zipfile
from tools.wang_source_overlay import assemble


def with_heads(base,base_sha,overlay,heads,heads_sha):
    if hashlib.sha256(heads).hexdigest()!=heads_sha:raise ValueError('Private head capsule differs')
    with zipfile.ZipFile(io.BytesIO(heads)) as z:
        manifest=json.loads(z.read('source_manifest.json'))
        if (len(z.namelist())!=len(set(z.namelist())) or set(z.namelist())!=set(manifest['files'])|{'source_manifest.json'}
                or manifest.get('package_role')!='qualified_code_and_human_heads_overlay_v1'
                or manifest['contains_human_data'] or manifest['human_outcomes_included'] or manifest['contains_vision_weights']):raise ValueError('Wrong head-only source inventory')
        extra={n:z.read(n) for n in manifest['files']}
    prefixes=('human_evidence/','behavioral/','bridge/','validation_evidence/','input_anchor/')
    if any(not n.startswith(prefixes) or hashlib.sha256(raw).hexdigest()!=manifest['files'][n] for n,raw in extra.items()):raise ValueError('Only reviewed code/head/fixture patch files may be added')
    actual=dict(overlay,replacements_base64=dict(overlay['replacements_base64']))
    for name,raw in extra.items():
        if name in actual['replacements_base64']:raise ValueError('Head and code overlays overlap')
        actual['replacements_base64'][name]=base64.b64encode(raw).decode()
    return assemble(base,base_sha,actual)


def with_heads_file(base_path,base_sha,overlay,patch_path,patch_sha,destination):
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
        if (pm.get('package_role')!='qualified_code_and_human_heads_overlay_v1' or pm['contains_human_data']
                or pm['human_outcomes_included'] or pm['contains_vision_weights'] or overlay['replacements_base64']):raise ValueError('Only registered private patch files required')
        prefixes=('human_evidence/','behavioral/','bridge/','validation_evidence/','input_anchor/')
        if any(not n.startswith(prefixes) or any(p in ('','..') or '\\' in p or ':' in p for p in n.split('/')) for n in pm['files']):raise ValueError('Unsafe or forbidden patch path')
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
