"""Deterministically assemble a hash-bound source overlay over a private base ZIP.

Stored ZIP members avoid dependency on platform-specific compression output.
The base dataset remains private and unchanged; the final assembled ZIP has its
own SHA256 and manifest. Overlay payloads are source/validation files only.
"""
import base64
import hashlib
import io
import json
import zipfile


def assemble(base,base_sha256,overlay):
    if hashlib.sha256(base).hexdigest()!=base_sha256:raise ValueError('Private base source hash differs')
    with zipfile.ZipFile(io.BytesIO(base)) as z:
        manifest=json.loads(z.read('source_manifest.json'))
        if len(z.namelist())!=len(set(z.namelist())) or set(z.namelist())!=set(manifest['files'])|{'source_manifest.json'}:
            raise ValueError('Unbound or duplicate base payload')
        files={name:z.read(name) for name in manifest['files']}
    if any(hashlib.sha256(files[name]).hexdigest()!=digest for name,digest in manifest['files'].items()):
        raise ValueError('Base source payload changed')
    for name,encoded in overlay['replacements_base64'].items():
        if name.startswith('/') or any(p in ('','..') or '\\' in p or ':' in p for p in name.split('/')):
            raise ValueError('Unsafe source overlay path')
        if name.startswith('evidence_inputs/') or name.startswith('decision/'):
            raise ValueError('A readout overlay cannot change evidence or Wang equations')
        files[name]=base64.b64decode(encoded,validate=True)
    final=overlay['source_manifest']
    if set(files)!=set(final['files']) or any(hashlib.sha256(files[name]).hexdigest()!=digest for name,digest in final['files'].items()):
        raise ValueError('Final source manifest differs from assembled payloads')
    files['source_manifest.json']=json.dumps(final,sort_keys=True,separators=(',',':')).encode()
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w') as z:
        for name,value in sorted(files.items()):
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_STORED
            info.create_system=3;info.external_attr=0o600<<16
            z.writestr(info,value)
    return memory.getvalue()
