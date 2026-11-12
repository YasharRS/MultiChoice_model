"""Prepare an immutable argument-transport repair of the exact Goal43 t11 package."""

from argparse import ArgumentParser
import ast
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tools import build_goal43_t11_recurrence as builder
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read
from tools.validate_goal43_t11_nominal import fixture as local_fixture


MEMBER = "decision/goal43_recurrence.py"
FIRST_RUN = "goal43-k3-t11-recurrence-20261112t072959z"
FIRST_SOURCE_SHA = "465f53e8a9f09bdf1f09f6b90cb55cb87b9488c1127c68e680c604766c45b269"
OLD_CODE_SHA = "1d2ecf65f4e33b7c945fe40ebc9bd72347f7e17b8f52607934f3dcebce27b603"
WORK = builder.ROOT.parent/"work/kaggle_parallel_vision"


def unchanged_graph(original, replacement):
    """Remove exactly one method body before comparing the two complete ASTs."""
    trees = [ast.parse(text) for text in (original,replacement)]
    for tree in trees:
        cls, = [node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="SwitchedNetwork"]
        method, = [node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=="run_arm_args"]
        method.body = [ast.Pass()]
    builder.require(ast.dump(trees[0])==ast.dump(trees[1]),
                    "Repair may change only the argument mapping method body")


def prepare(run_id,replacement,proof):
    replacement,proof = replacement.resolve(strict=True),proof.resolve(strict=True)
    replacement_ref = bind(replacement)
    proof_ref = bind(proof)
    result = read(proof)
    builder.require(result["status"]=="verified_exact_B1_B20_transport"
                    and result["corrected_source"]["sha256"]==replacement_ref["sha256"]
                    and result["original_source"]["sha256"]==OLD_CODE_SHA
                    and result["unchanged_circuit_and_numeric_arguments"] is True,
                    "Independent exact Brian2 transport verification required")
    first_path = WORK/FIRST_RUN/"preparation.json"
    first = read(first_path)
    builder.require(first["source_bundle"]["sha256"]==FIRST_SOURCE_SHA,"Exact first capsule differs")
    initial = builder.checked(first["source_bundle"])
    with ZipFile(initial) as old:
        original=old.read(MEMBER)
    builder.require(sha256(original).hexdigest()==OLD_CODE_SHA,"Exact first method changed")
    unchanged_graph(original.decode("utf-8-sig"),replacement.read_text(encoding="utf-8-sig"))

    pack = builder.pack_bundle

    def transport_only(path,parent,additions):
        builder.require(bind(additions[MEMBER])["sha256"]==OLD_CODE_SHA,
                        "The original package builder supplied unexpected bytes")
        return pack(path,parent,{**additions,MEMBER:replacement})

    with patch.object(builder,"pack_bundle",transport_only):
        ref = builder.prepare(run_id)
    repaired=read(builder.checked(ref))
    with ZipFile(initial) as old, ZipFile(builder.checked(repaired["source_bundle"])) as new:
        builder.require(set(old.namelist())==set(new.namelist()),"Unexpected added portable member")
        changed=sorted(name for name in old.namelist() if old.read(name)!=new.read(name))
        builder.require(changed==[MEMBER,"source_manifest.json"],
                        "Repair capsule must preserve every other model/input byte")
    root = Path(ref["path"]).parent
    return local_fixture.save_new(root/"transport_repair_offline_01.json",dict(
        schema="goal43_t11_exact_recurrent_argument_transport_repair_v1",
        status="prepared_offline_only",original_preparation=bind(first_path),corrective_preparation=ref,
        original_zip=first["source_bundle"],corrected_zip=repaired["source_bundle"],
        replacement_source=replacement_ref,technical_proof=proof_ref,changed_members=changed,
        changed_science=False,automatic_dispatch=False,no_raw_human_data=True,recorded_at=now()))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--replacement",required=True,type=Path)
    parser.add_argument("--proof",required=True,type=Path)
    print(prepare(**vars(parser.parse_args())))
