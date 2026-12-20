"""Download checksum-pinned R10 outputs into a new or partially populated folder."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request
from zipfile import ZipFile

BASE = "https://github.com/YasharRS/MultiChoice_model/releases/download/r10-gpu-20261220/"
HERE = Path(__file__).resolve().parent


def check(path, entry):
    with path.open("rb") as stream:
        if (path.stat().st_size != entry["bytes"] or
                hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]):
            raise ValueError(f"Release file differs from the manifest: {path}")


def fetch(root, name, entry):
    archive = root / name
    if not archive.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            part = Path(tmp) / name
            with urllib.request.urlopen(BASE + name, timeout=120) as src, part.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            check(part, entry)
            part.replace(archive)
    check(archive, entry)
    with ZipFile(archive) as z:
        for member in z.infolist():
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root) or member.is_dir():
                raise ValueError(f"Unexpected member: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src:
                if target.exists():
                    if hashlib.file_digest(src, "sha256").digest() != hashlib.sha256(target.read_bytes()).digest():
                        raise FileExistsError(f"Move the existing file before retrying: {target}")
                else:
                    with target.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
    print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--task", choices=["3class", "4class", "both"], default="both")
    parser.add_argument("--include-updates", action="store_true")
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for name, entry in json.loads((HERE / "downloads.json").read_text()).items():
        if name == "r10-learned-updates.zip":
            if not args.include_updates:
                continue
        elif args.task != "both" and name != f"r10-{args.task}.zip":
            continue
        fetch(directory, name, entry)
