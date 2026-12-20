"""Prevent a local import/CLI typo from triggering a new neural attempt."""
from pathlib import Path
import ast
from tools.windows_artifact_inventory import WindowsArtifactInventory,verify_source

ROOT=Path(__file__).resolve().parents[1]


def functions(raw):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}


def test_collector_repairs_change_only_an_import_alias():
    import tools.collect_native_critic_wang_repair01 as visual
    import tools.collect_incumbent_wang_repair01 as human
    assert visual.Inventory is human.Inventory is WindowsArtifactInventory
    for name in ('native_critic_wang','incumbent_wang'):
        old=(ROOT/f'tools/collect_{name}.py').read_bytes();new=(ROOT/f'tools/collect_{name}_repair01.py').read_bytes()
        assert old.replace(b'from tools.windows_artifact_inventory import Inventory',
            b'from tools.windows_artifact_inventory import WindowsArtifactInventory as Inventory')==new
        assert functions(old)==functions(new)
    assert verify_source()['all_identity_hash_size_scope_checks_preserved']


def test_original_and_repaired_cli_both_parse_with_identical_review_functions():
    old=(ROOT/'tools/review_native_source0_choices.py').read_text()
    fixed=(ROOT/'tools/review_native_source0_choices_repair01.py').read_text()
    assert functions(old[:old.index("if __name__=='__main__':")])==functions(fixed)
    ast.parse(old)
    ast.parse(fixed)
