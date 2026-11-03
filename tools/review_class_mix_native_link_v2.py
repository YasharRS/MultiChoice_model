"""Scalar reviewer with exact original/new endpoint mean definitions."""
from pathlib import Path
import ast


def source(root):
    original=(Path(root)/'tools/review_class_mix_native_link.py').read_text(encoding='utf-8-sig')
    old="input_errors.append(max(abs(sum(float(ee[i,b,k]) for b in range(30))/30*320/scale-r['input_mean_hz'][k]) for k in range(4)))"
    new="""mean_weights=[(round((50+(b+1)*1000/30)/.1)-round((50+b*1000/30)/.1))/10000 if name=='reference' else 1/30 for b in range(30)]
            input_errors.append(max(abs(sum(mean_weights[b]*float(ee[i,b,k]) for b in range(30))*320/scale-r['input_mean_hz'][k]) for k in range(4)))"""
    if original.count(old)!=1:raise ValueError('Retained independent reviewer changed')
    result=original.replace(old,new)
    if ast.dump(ast.parse(result.replace(new,old)))!=ast.dump(ast.parse(original)):
        raise ValueError('Undeclared independent replay change')
    return result


if __name__=='__main__':
    exec(compile(source(Path(__file__).resolve().parents[1]),__file__,'exec'),globals())
