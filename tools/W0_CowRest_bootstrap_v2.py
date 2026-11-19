"""Render the authenticated code before changing its optional display accessor."""
from pathlib import Path
from tools.CowHorse_lossless_notebook import notebook_source as lossless_source
def notebook_source(deploy,payload,overlays,task,geometry):
    package,source=lossless_source(deploy,payload,overlays,task,geometry)
    old='"recommended": report["recommended"]';new='"recommended": report.get("recommended")'
    assert source.count(old)==1 and new not in source
    return package,source.replace(old,new,1)
def notebook(deploy,path,payload,overlays,task,geometry):
    package,source=notebook_source(deploy,payload,overlays,task,geometry);compile(source,str(path),'exec')
    book=deploy.nbformat.v4.new_notebook(cells=[deploy.nbformat.v4.new_markdown_cell('# Four alternatives · shared Cow–rest input weights on the full Wang circuit'),
        deploy.nbformat.v4.new_code_cell(source)],metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
    deploy.nbformat.validate(book)
    with Path(path).open('x',encoding='utf8') as f:deploy.nbformat.write(book,f)
    return package,deploy.bind(path)
