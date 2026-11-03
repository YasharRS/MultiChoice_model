"""Repair only a copied local verifier import, retaining the frozen checks."""
import ast
from pathlib import Path
from tools.native_aware_collector_source import derive as original_derive

OLD_IMPORT='from behavioral.research.incumbent_wang_validation import verify_parallel'
NEW_IMPORT='from behavioral.research.native_aware_validation import verify_parallel'
OLD_HASHES="('behavioral/research/case_parallel_gpu.py','behavioral/research/incumbent_wang_gpu.py','behavioral/research/dual_gpu.py','behavioral/research/incumbent_wang_plan.py')"
NEW_HASHES="('behavioral/research/case_parallel_gpu.py','behavioral/research/incumbent_wang_gpu.py','behavioral/research/dual_gpu.py','behavioral/research/incumbent_wang_plan.py','behavioral/research/native_aware_gpu.py','behavioral/research/native_aware_plan.py','behavioral/research/native_aware_validation.py')"


def derive(root):
    original=original_derive(root).decode('utf-8')
    if original.count(OLD_IMPORT)!=1 or original.count(OLD_HASHES)!=1:
        raise ValueError('Unexpected frozen local-import/source-guard shape')
    repaired=original.replace(OLD_IMPORT,NEW_IMPORT).replace(OLD_HASHES,NEW_HASHES)
    reverse=repaired.replace(NEW_IMPORT,OLD_IMPORT).replace(NEW_HASHES,OLD_HASHES)
    if ast.dump(ast.parse(reverse),include_attributes=False)!=ast.dump(ast.parse(original),include_attributes=False):
        raise ValueError('A numerical, physical, scope or acceptance check changed')
    return repaired.encode('utf-8')


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    target=root/'tools/collect_native_aware_coupling_repair01.py'
    with target.open('xb') as stream:
        stream.write(derive(root))
    print(str(target))
