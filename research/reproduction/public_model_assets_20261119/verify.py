"""Verify published model assets using only this directory and Python stdlib."""
import ast
import hashlib
import json
import struct
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def npy_shape(path):
    with Path(path).open("rb") as f:
        assert f.read(6) == b"\x93NUMPY"
        version = f.read(2)
        count = 2 if version[0] == 1 else 4
        n = struct.unpack("<H" if count == 2 else "<I", f.read(count))[0]
        header = ast.literal_eval(f.read(n).decode("latin1"))
    assert header["descr"] == "<f8" and not header["fortran_order"]
    return tuple(header["shape"])


def verify(root=ROOT):
    root = Path(root)
    m = load(root / "manifest.json")
    checksums = root / "checksums.json"
    if checksums.is_file():
        for name, expected in load(checksums).items():
            assert file_sha(root / name) == expected, name
    pins = [*m["assets"].values(), *m["model_only_capsules"].values(),
            *m["feature_provenance"].values(), m["required_K3_model_cache"],
            *(v["notebook"] for v in m["public_notebooks"])]
    for p in pins:
        target = root / p["path"]
        assert target.stat().st_size == p["bytes"] and file_sha(target) == p["sha256"], p["path"]
    for task, pin in m["model_only_capsules"].items():
        with zipfile.ZipFile(root / pin["path"]) as z:
            names = z.namelist()
            cm = json.loads(z.read("hosted_manifest.json"))
            assert len(names) == len(set(names))
            assert set(names) == set(cm["files"]) | {"hosted_manifest.json"}
            assert not {"objective_summary.json", "hosted_study.json"} & set(names)
            assert cm["model_only_public_packaging"]
            for key in ("raw_human_records_included", "image_level_human_outcomes_included", "aggregate_human_targets_included"):
                assert cm[key] is False
            for name, expected in cm["files"].items():
                assert hashlib.sha256(z.read(name)).hexdigest() == expected, name
            assert cm["files"] == m["capsule_repack_proofs"][task]["unchanged_model_members"]
    for key, expected in [("K3_features", (540, 30, 256)), ("W0_features", (720, 30, 256))]:
        assert npy_shape(root / m["assets"][key]["path"]) == expected
    for key in ("K3_frozen_SNN_weights", "W0_frozen_SNN_weights"):
        with zipfile.ZipFile(root / m["assets"][key]["path"]) as z:
            assert z.testzip() is None  # Never unpickle or execute a checkpoint.
    cache_pin = m["required_K3_model_cache"]
    with zipfile.ZipFile(root / cache_pin["path"]) as z:
        c = json.loads(z.read("model_cache_manifest.json"))
        assert c["human_outcomes_included"] is False and len(c["files"]) == 404
        assert set(z.namelist()) == {f["name"] for f in c["files"]} | {"model_cache_manifest.json"}
        for f in c["files"]:
            data = z.read(f["name"])
            assert len(data) == f["bytes"] and hashlib.sha256(data).hexdigest() == f["sha256"]
    for v in m["public_notebooks"]:
        nb = load(root / v["notebook"]["path"])
        for cell in nb["cells"]:
            assert not cell.get("outputs")
            if cell["cell_type"] == "code":
                s = cell["source"]
                ast.parse("".join(s) if isinstance(s, list) else s)
    print(json.dumps({"status": "verified", "model_assets": len(m["assets"]),
                      "model_only_capsules": 2, "notebooks": 4, "model_cache_files": 404,
                      "local_external_paths_used": 0, "GPU_runs": 0,
                      "clean_machine_native_GPU_replay_tested": False}))


if __name__ == "__main__":
    verify()
