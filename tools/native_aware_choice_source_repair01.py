"""Permit the explicitly bound corrective collector without changing any gate."""
import ast
from pathlib import Path

OLD="reg['source_sha256']['tools/collect_native_aware_coupling.py']"
NEW="reg['native_collector']['sha256']"


def derive(path):
    original=Path(path).read_text(encoding='utf-8-sig')
    if original.count(OLD)!=1:
        raise ValueError('Unexpected frozen collector binding')
    updated=original.replace(OLD,NEW)
    if ast.dump(ast.parse(updated.replace(NEW,OLD)),include_attributes=False)!=ast.dump(ast.parse(original),include_attributes=False):
        raise ValueError('Choice, training, physical or acceptance logic changed')
    return updated.encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    for name in ('screen_native_aware_choices','review_native_aware_choices'):
        target=root/'tools'/(name+'_repair01.py')
        with target.open('xb') as stream:
            stream.write(derive(root/'tools'/(name+'.py')))
        print(str(target))
