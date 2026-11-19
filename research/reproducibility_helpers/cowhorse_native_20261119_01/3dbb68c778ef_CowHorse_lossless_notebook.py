"""Lossless model/source packaging below the notebook API source-size limit.

Only the outer overlay codec changes. Every unpacked source/model byte and its
SHA256, base capsule, CUDA setup, aggregate-skip guard and simulation stay exact.
"""
import base64,hashlib,inspect,lzma
from pathlib import Path
from types import SimpleNamespace

APPROVED_DEPLOY_SHA256='fec844541e75dba5bc16e12a665ace359af89ff37c237b57b87834dcf95a8c5e'
ENCODING='LZMA2_preset9_dictionary1MiB_base85_v1'
FILTERS=[dict(id=lzma.FILTER_LZMA2,preset=9,dict_size=2**20)]

def compress(data,level):
    assert level==9
    encoded=lzma.compress(data,filters=FILTERS)
    assert lzma.decompress(encoded)==data
    return encoded

def notebook_function(deploy):
    assert hashlib.sha256(Path(deploy.__file__).read_bytes()).hexdigest()==APPROVED_DEPLOY_SHA256
    source=inspect.getsource(deploy.notebook)
    changes=[('"from base64 import b64decode\\nfrom zlib import decompress"',
              '"from base64 import b85decode\\nfrom lzma import decompress"'),
             ('"decompress(b64decode(payload, validate=True))"','"decompress(b85decode(payload))"')]
    for before,after in changes:
        assert source.count(before)==1
        source=source.replace(before,after)
    namespace=dict(deploy.notebook.__globals__,compress=compress,b64encode=base64.b85encode)
    exec(compile(source,__file__+':outer_codec_only','exec'),namespace)
    return namespace['notebook'],source

def deployment_proxy(deploy):
    function,_=notebook_function(deploy)
    return SimpleNamespace(**dict(vars(deploy),notebook=function))

def notebook_source(deploy,payload,overlays,task,geometry):
    """Use the authenticated constructor text, without reflecting dynamic code."""
    _,source=notebook_function(deploy)
    marker='    with path.open("x", encoding="utf-8") as out:'
    assert source.count(marker)==1
    source=source[:source.index(marker)]+"    return package, source\n"
    namespace=dict(deploy.notebook.__globals__,compress=compress,b64encode=base64.b85encode)
    exec(compile(source,__file__+':RAM_exact_notebook_source','exec'),namespace)
    return namespace['notebook'](Path('RAM_ONLY_NEVER_WRITTEN.ipynb'),payload,overlays,task,geometry)

def decode_overlay(value):
    return lzma.decompress(base64.b85decode(value))
