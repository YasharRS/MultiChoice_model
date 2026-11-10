"""Derive only Goal37 input/module identities from the proven native executor."""
import ast
import hashlib
from pathlib import Path

PARENTS = {
    "worker": ("behavioral/research/column_joint_gpu.py",
               "14805aea9c56e27c230001495a559623d1892c86ebd48a4b44a97eca9276f72f"),
    "collector": ("tools/collect_column_joint_native.py",
                  "e7dd2eb30b89d7a75a9dd3b25c40273001a3bdfdd08bb6836041fb304d24fb59"),
}


def derive(root, kind):
    name, expected = PARENTS[kind]
    raw = (Path(root) / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Exact independently verified native parent required")
    text = raw.decode("utf-8").replace("column_joint", "temporal_contrast")
    if kind == "collector":
        text = text.replace('"cj-" + key[:14]', '"tc-" + key[:14]')
        text = text.replace("EvidenceCapsule, batch_input, dispatch,",
                            "EvidenceCapsule, independent_batch_input as batch_input, dispatch,")
        text = text.replace("verified_precontrast_temporal_contrast_ownTRAIN_R1_v1",
                            "verified_goal37_temporal_contrast_ownTRAIN_R1_v1")
    ast.parse(text)
    return text.encode("utf-8")


def verify(root):
    for kind, target in (("worker", "behavioral/research/temporal_contrast_gpu.py"),
                         ("collector", "tools/collect_goal37_temporal_contrast.py")):
        if (Path(root) / target).read_bytes() != derive(root, kind):
            raise ValueError("Goal37 changes exceed declared module and input hooks")
    return True
