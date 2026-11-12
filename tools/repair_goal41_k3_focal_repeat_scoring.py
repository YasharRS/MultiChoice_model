"""Run the registered focal scorer with one verified in-memory syntax repair."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ORIGINAL = Path(__file__).resolve().with_name("score_goal41_k3_focal_repeat.py")
ORIGINAL_SHA256 = "953a9bb9090edce0ca40cebbdb577eef0ff66ba80b7934cd0bbdbe28d06a35cc"
BROKEN = b', +                patch.object(NEUTRAL, "read_proof", schema_repair.compatible_read):'
REPAIRED = BROKEN.replace(b"+", b" ", 1)


def run_context_fixture(original_items, repaired_items):
    class Inventory:
        def __init__(self):
            pass

    original_init = Inventory.__init__
    original_read = object()
    replacement_init = lambda self: None
    replacement_read = object()
    neutral = SimpleNamespace(Inventory=Inventory, read_proof=original_read)
    observed = []

    def inspect():
        observed.append((Inventory.__init__, neutral.read_proof))

    namespace = dict(NEUTRAL=neutral, patch=patch, inspect=inspect,
                     inventory_repair=SimpleNamespace(inventory_init=replacement_init),
                     schema_repair=SimpleNamespace(compatible_read=replacement_read))

    def execute(items):
        body = ast.parse("inspect()").body
        fixture = ast.Module(body=[ast.With(items=items, body=body, type_comment=None)], type_ignores=[])
        exec(compile(ast.fix_missing_locations(fixture), "<isolated patch fixture>", "exec"), namespace)

    try:
        execute(original_items)
    except TypeError as error:
        if "unary +" not in str(error) or observed:
            raise
    else:
        raise ValueError("The archived context manager did not reproduce its unary-plus failure")
    if Inventory.__init__ is not original_init or neutral.read_proof is not original_read:
        raise ValueError("The failed context did not restore its first patch")
    execute(repaired_items)
    if observed != [(replacement_init, replacement_read)] or Inventory.__init__ is not original_init \
            or neutral.read_proof is not original_read:
        raise ValueError("The repaired context did not enter and restore both patches")


def verify_repair():
    archived = ORIGINAL.read_bytes()
    if sha256(archived).hexdigest() != ORIGINAL_SHA256 or archived.count(BROKEN) != 1:
        raise ValueError("The exact registered scorer bytes are required")
    fixed = archived.replace(BROKEN, REPAIRED, 1)
    if len(fixed) != len(archived) or sum(a != b for a, b in zip(fixed, archived, strict=True)) != 1:
        raise ValueError("The repair must replace exactly one byte")

    before, after = ast.parse(archived), ast.parse(fixed)
    score, = [node for node in before.body if isinstance(node, ast.FunctionDef) and node.name == "score"]
    context, = [
        node for node in ast.walk(score)
        if isinstance(node, ast.With) and len(node.items) == 2
        and isinstance(node.items[1].context_expr, ast.UnaryOp)
    ]
    accidental = context.items[1].context_expr
    if not isinstance(accidental.op, ast.UAdd):
        raise ValueError("The registered failure must be unary plus on the second context manager")
    original_items = [ast.withitem(item.context_expr, item.optional_vars) for item in context.items]
    context.items[1].context_expr = accidental.operand
    if ast.dump(before) != ast.dump(after):
        raise ValueError("The repair changed more than the malformed context manager")
    run_context_fixture(original_items, context.items)

    proof = dict(schema="goal41_k3_focal_repeat_scoring_technical_repair_v1",
                 original=dict(path=str(ORIGINAL), sha256=ORIGINAL_SHA256),
                 repaired_in_memory_sha256=sha256(fixed).hexdigest(),
                 replacement="One stray unary plus in the second patch context replaced by a space",
                 line=context.lineno, changed_bytes=1,
                 ast_equivalent_after_unary_plus_removal=True,
                 synthetic_failure_reproduced=True, synthetic_patch_entry_and_restoration_verified=True)
    return fixed, proof


def run_score(fixed, proof, args):
    namespace = dict(__name__="tools.score_goal41_k3_focal_repeat",
                     __file__=str(ORIGINAL), __package__="tools")
    exec(compile(fixed, str(ORIGINAL), "exec"), namespace)
    output = namespace["new_output"](args.output)
    provenance = namespace["new_output"](args.provenance)
    if output == provenance:
        raise ValueError("The score and repair proof need distinct fresh outputs")
    bind = namespace["bind"]
    registration, bank = bind(args.registration), bind(args.bank)
    if registration["sha256"] != args.sha256 or bank["sha256"] != args.bank_sha256:
        raise ValueError("The registered inputs must match their expected hashes")
    receipt = namespace["save_new"](provenance, dict(
        **proof, adapter=bind(Path(__file__)), registration=registration, bank=bank, score_output=str(output),
        scope="Technical verification before invoking the registered ownTRAIN scorer",
        scientific_scores_opened=False, recorded_at=namespace["now"](),
    ))
    result = namespace["score"](args.registration, args.sha256, args.bank, args.bank_sha256, output)
    print(json.dumps(dict(score=result, repair=receipt)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check", help="Verify the byte and AST change with a synthetic context-manager test")
    score = actions.add_parser("score", help="Write technical provenance, then invoke the registered scorer")
    score.add_argument("--registration", required=True, type=Path)
    score.add_argument("--sha256", required=True)
    score.add_argument("--bank", required=True, type=Path)
    score.add_argument("--bank-sha256", required=True)
    score.add_argument("--output", required=True, type=Path)
    score.add_argument("--provenance", required=True, type=Path)
    args = parser.parse_args()
    fixed, proof = verify_repair()
    if args.action == "check":
        print(json.dumps(proof))
    else:
        run_score(fixed, proof, args)


if __name__ == "__main__":
    main()
