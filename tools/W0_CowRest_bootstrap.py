"""The verified lossless codec with the measured-stage optional display field."""
from pathlib import Path
from tools.CowHorse_lossless_notebook import notebook_function as codec_function
def constructor(deploy,ram=False):
    function,source=codec_function(deploy)
    old='"recommended": report["recommended"]';new='"recommended": report.get("recommended")'
    assert source.count(old)==1 and new not in source
    source=source.replace(old,new)
    if ram:
        marker='    with path.open("x", encoding="utf-8") as out:';assert source.count(marker)==1
        source=source[:source.index(marker)]+"    return package, source\n"
    namespace=dict(function.__globals__);exec(compile(source,__file__+':lossless_optional_display_only','exec'),namespace)
    return namespace['notebook'],source
def notebook(deploy,path,payload,overlays,task,geometry):
    return constructor(deploy)[0](path,payload,overlays,task,geometry)
def notebook_source(deploy,payload,overlays,task,geometry):
    return constructor(deploy,ram=True)[0](Path('RAM_ONLY.ipynb'),payload,overlays,task,geometry)
