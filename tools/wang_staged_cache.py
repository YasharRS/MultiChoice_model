"""Reuse only byte-exact native Wang GPU traces from an attested parent output."""

from hashlib import file_digest
from pathlib import Path, PurePosixPath
from shutil import copyfile


SCHEMA = "wang_accuracy_dt_native_cache_v1"


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def restore(output, plan, permitted_root=Path("/kaggle/input")):
    if plan["schema"] != SCHEMA:
        raise ValueError("Unknown staged Wang native cache format")
    output = Path(output).resolve()
    allowed = Path(permitted_root).resolve(strict=True)
    results = []
    for parent in plan["parents"]:
        root = (allowed / "notebooks" / parent["ref"] / "wang_fit").resolve(strict=True)
        if not root.is_dir() or not root.is_relative_to(allowed):
            raise ValueError("Parent cache is outside the mounted private notebook outputs")
        for item in parent["files"]:
            relative = PurePosixPath(item["name"])
            if (relative.is_absolute() or len(relative.parts) < 3 or relative.parts[:2] not in
                    (("native", "sessions"), ("native", "trials"))
                    or any(part in (".", "..") or "\\" in part or ":" in part for part in relative.parts)):
                raise ValueError("Unregistered staged native checkpoint member")
            source = (root / Path(*relative.parts)).resolve(strict=True)
            dest = (output / Path(*relative.parts)).resolve()
            if (not source.is_file() or not source.is_relative_to(root) or not dest.is_relative_to(output)
                    or source.stat().st_size != item["bytes"] or file_sha(source) != item["sha256"]):
                raise ValueError("Mounted staged native cache failed SHA256 attestation")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                tmp = dest.with_name(dest.name + ".cache_copy")
                copyfile(source, tmp)
                if file_sha(tmp) != item["sha256"]:
                    raise ValueError("Copied staged cache differed from its attested original")
                tmp.replace(dest)
            elif file_sha(dest) != item["sha256"]:
                raise ValueError("Two staged caches conflict at an identical logical path")
        results.append({"ref": parent["ref"], "version": parent["version"], "files": len(parent["files"])})
    return results
