import ast
from pathlib import Path

from tools.native_aware_collector_dispatch_repair01 import derive,NEW_IMPORT,OLD_IMPORT,NEW_HASHES,OLD_HASHES
from tools.native_aware_collector_source import derive as original
from tools.native_aware_choice_source_repair01 import derive as choice_derive,OLD,NEW


def test_corrective_collector_changes_only_explicit_dispatch_and_additional_source_hashes():
    root=Path(__file__).resolve().parents[1]
    before=original(root).decode('utf-8');after=derive(root).decode('utf-8')
    assert NEW_IMPORT in after and OLD_IMPORT not in after
    assert NEW_HASHES in after and OLD_HASHES in before
    reverse=after.replace(NEW_IMPORT,OLD_IMPORT).replace(NEW_HASHES,OLD_HASHES)
    assert ast.dump(ast.parse(reverse),include_attributes=False)==ast.dump(ast.parse(before),include_attributes=False)
    assert "gate['passed']" in after and 'verify_old_anchor(inv,job,code)' in after


def test_choice_repair_only_binds_the_registered_corrective_collector():
    root=Path(__file__).resolve().parents[1]
    for name in ('screen_native_aware_choices.py','review_native_aware_choices.py'):
        source=root/'tools'/name
        before=source.read_text(encoding='utf-8-sig');after=choice_derive(source).decode('utf-8')
        assert NEW in after and OLD not in after
        assert ast.dump(ast.parse(after.replace(NEW,OLD)),include_attributes=False)==ast.dump(ast.parse(before),include_attributes=False)
