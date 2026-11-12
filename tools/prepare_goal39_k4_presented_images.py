"""Preserve the exact 560 K4 source_0 TRAIN JPEGs from ETH-animal v32."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
from shutil import copyfile
import subprocess
from urllib.parse import urlsplit
from zipfile import ZipFile

from tools.kaggle_parallel_vision import account_client


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent / "work"
RESULT = WORK / "pooled_human_fit_20261112_v39/k4_presented_images_01"
CASE = WORK / "iterative_human_fit/20261031t201300z/frozen_case_analysis_4class/verified/comparison.json"
PROTOCOL = WORK / "pooled_human_fit_20261101/protocol_01.json"
CASE_SHA256 = "a79fa5996a670e2a91acf1bc824bc82cc2ca5341e5e2c9c1c0357f54cab01b98"
PROTOCOL_SHA256 = "a66fc488cf004c2e5ac901cb6a610832ca799befbf8ab0bbff03d07472541518"
SAMPLE_SHA256 = "262c3ef419e62fdbb000d8164e8ba0a71f7d9a33eb5a7f1c9cc74e6f81c82688"
PREFIX = PurePosixPath("4-class/4-class/test_noisy")
CLASSES = ("car", "cow", "cup", "pear")
NOISE = (.68, .74, .8, .86, .92)
OWNER, SLUG, VERSION = "yasharrs", "eth-animal", 32
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bind(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": digest(path)}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def preserve(path, data):
    if path.exists():
        require(read(path) == data, f"Existing receipt differs: {path.name}")
        return
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def selection(output):
    case_ref, protocol_ref = bind(CASE), bind(PROTOCOL)
    require(case_ref["sha256"] == CASE_SHA256 and protocol_ref["sha256"] == PROTOCOL_SHA256,
            "Exact original source-fold and frozen-case manifests required")
    spec = read(CASE)["splits"]["test_noisy"]
    samples_ref = bind(spec["samples_path"])
    require(samples_ref["sha256"] == spec["samples_sha256"] == SAMPLE_SHA256 and spec["n"] == 720,
            "Exact presented stimulus manifest required")
    protocol = read(PROTOCOL)["tasks"]["4class"]
    scope = protocol["folds"]["source"][0]
    train, held = set(scope["train_ids"]), set(scope["validation_ids"])
    require(protocol["classes"] == list(CLASSES) and len(train) == 112 and not train & held
            and scope["train_rows"] == 11200, "Source_0 TRAIN partition differs")
    rows = []
    for sample in read(spec["samples_path"]):
        if sample["source_id"] not in train:
            continue
        stimulus = sample["input"]
        name = PurePosixPath(stimulus["relative_path"])
        label, level = sample["label"], sample["noise_level"]
        require(stimulus["kind"] == "original_TEST_file" and len(name.parts) == 2
                and name.parts[0] == CLASSES[label] and name.suffix == ".jpg"
                and not {"..", "."}.intersection(name.parts)
                and level in NOISE and re.fullmatch(r"[0-9a-f]{64}", stimulus["image_sha256"]),
                "Invalid original JPEG specification")
        target = output / "images" / name.parent.name / name.name
        rows.append(dict(index=sample["row_index"], source_id=sample["source_id"], label=label,
                         noise_level=level, path=str(target), sha256=stimulus["image_sha256"],
                         relative_path=(PREFIX / name).as_posix()))
    rows.sort(key=lambda r: r["index"])
    cells = Counter((r["label"], r["noise_level"]) for r in rows)
    profiles = Counter(r["source_id"] for r in rows)
    require(len(rows) == len({r["index"] for r in rows}) == len({r["relative_path"] for r in rows}) == 560
            and set(profiles) == train and set(profiles.values()) == {5}
            and cells == Counter({(k, n): 28 for k in range(4) for n in NOISE}),
            "Missing or duplicated source_0 ownTRAIN stimuli")
    return rows, dict(sample_manifest=samples_ref, case_manifest=case_ref, protocol=protocol_ref)


def local_reuse(rows):
    pending = {Path(r["path"]).name: r for r in rows if not Path(r["path"]).exists()}
    require(len(pending) == sum(not Path(r["path"]).exists() for r in rows), "Duplicate ownTRAIN basename")
    result = subprocess.run(["rg", "--files", "-g", "*.jpg", str(WORK)], text=True,
                            encoding="utf-8", capture_output=True, check=False)
    require(result.returncode in (0, 1), "Local archive file search failed")
    reused = 0
    for line in result.stdout.splitlines():
        source = Path(line)
        row = pending.get(source.name)
        if row is None or digest(source) != row["sha256"]:
            continue
        destination = Path(row["path"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, destination)
        require(digest(destination) == row["sha256"], "Reused JPEG copy differs")
        del pending[source.name]
        reused += 1
    return reused


class RemoteZip(io.RawIOBase):
    """Seekable ZIP view whose authenticated URL is kept in memory only."""

    def __init__(self, url):
        self._url = url
        self._position = 0
        self._cache = []
        self.length = None
        self.bytes_received = 0
        lo, hi, length, payload = self._fetch("bytes=-65536")
        require(hi == length - 1 and lo == max(0, length - 65536) and length < 512 * 1024**2,
                "Unexpected exact-version ZIP size")
        self.length = length
        self._store(lo, payload)

    def _fetch(self, header):
        import requests

        try:
            with requests.get(self._url, headers={"Range": header, "Accept-Encoding": "identity"},
                              timeout=(15, 45), stream=True) as response:
                require(response.status_code == 206 and urlsplit(response.url).scheme == "https",
                        f"Exact ZIP range read failed HTTP {response.status_code}")
                m = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                require(m is not None, "Malformed exact ZIP range")
                lo, hi, length = map(int, m.groups())
                require(0 <= lo <= hi < length and hi-lo < 16 * 1024**2,
                        "Unexpected ZIP range dimensions")
                payload = response.content
                require(len(payload) == hi-lo+1, "Short exact ZIP range read")
                return lo, hi, length, payload
        except requests.RequestException as exc:
            raise RuntimeError("Exact ZIP HTTPS read failed") from None

    def _store(self, start, payload):
        self.bytes_received += len(payload)
        self._cache.append((start, start + len(payload), payload))

    def _range(self, start, stop):
        lo, hi, length, payload = self._fetch(f"bytes={start}-{stop-1}")
        require((lo, hi+1, length) == (start, stop, self.length), "Wrong exact ZIP response range")
        return start, payload

    def prefetch(self, intervals):
        merged = []
        for start, stop in sorted(intervals):
            if merged and start - merged[-1][1] <= 64 * 1024 and stop - merged[-1][0] <= 1024**2:
                merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
            else:
                merged.append((start, stop))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start, payload in pool.map(lambda pair: self._range(*pair), merged):
                self._store(start, payload)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._position

    def seek(self, offset, whence=0):
        positions = {0: 0, 1: self._position, 2: self.length}
        require(whence in positions and positions[whence] + offset >= 0, "Invalid ZIP seek")
        self._position = positions[whence] + offset
        return self._position

    def read(self, size=-1):
        start = self._position
        stop = min(self.length, start+size) if size >= 0 else self.length
        if stop <= start:
            return b""
        for lo, hi, payload in self._cache:
            if lo <= start <= stop <= hi:
                self._position = stop
                return payload[start-lo:stop-lo]
        offset, payload = self._range(start, stop)
        self._store(offset, payload)
        self._position = stop
        return payload


def download(rows):
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    request = ApiDownloadDatasetRequest()
    request.owner_slug, request.dataset_slug = OWNER, SLUG
    request.dataset_version_number, request.raw = VERSION, True
    try:
        with account_client(dict(account=OWNER, profile=OWNER)) as client:
            redirect = client.datasets.dataset_api_client.download_dataset(request)
    except Exception:
        raise RuntimeError("Official dataset exact-v32 authorization or download request failed") from None
    require(urlsplit(redirect.url).scheme == "https", "Official dataset redirect requires HTTPS")
    with RemoteZip(redirect.url) as remote, ZipFile(remote) as archive:
        ordered = sorted(archive.infolist(), key=lambda info: info.header_offset)
        offsets = {info.filename: ordered[i+1].header_offset if i+1 < len(ordered) else archive.start_dir
                   for i, info in enumerate(ordered)}
        require(len(offsets) == len(ordered), "Duplicate original ZIP members")
        members = [archive.getinfo(row["relative_path"]) for row in rows]
        intervals = []
        for item in members:
            stop = offsets[item.filename]
            require(0 < item.file_size <= 1024**2 and item.header_offset + item.compress_size < stop,
                    "Unexpected original JPEG entry dimensions")
            intervals.append((item.header_offset, stop))
        remote.prefetch(intervals)
        for row, item in zip(rows, members, strict=True):
            data = archive.read(item)
            require(data.startswith(b"\xff\xd8") and sha256(data).hexdigest() == row["sha256"],
                    f"Original v32 JPEG hash differs at stimulus {row['index']}")
            path = Path(row["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        return dict(zip_total_bytes=remote.length, range_bytes_received=remote.bytes_received)


def run(output):
    output = output.resolve()
    require(output == RESULT.resolve(), "Choose the registered Goal39 K4 image archive path")
    rows, provenance = selection(output)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "manifest.json"
    if destination.exists():
        data = read(destination)
        require(data["rows"] == rows and all(digest(r["path"]) == r["sha256"] for r in rows),
                "Existing K4 archive differs")
        return data
    preserve(output / "selection.json", dict(schema="goal39_k4_JPEG_selection_v1", rows=rows,
        dataset=f"{OWNER}/{SLUG}", version=VERSION, **provenance, raw_human_data_read=False))
    reused = local_reuse(rows)
    pending = [row for row in rows if not Path(row["path"]).exists()]
    print(f"Exact local JPEGs reused: {reused}. Official version-32 members required: {len(pending)}.", flush=True)
    network = download(pending) if pending else {}
    require(all(digest(row["path"]) == row["sha256"] for row in rows), "Final JPEG SHA verification failed")
    result = dict(schema="goal39_k4_presented_images_v1", status="original_JPEGs_verified",
                  dataset=f"{OWNER}/{SLUG}", version=VERSION, rows=rows, images=len(rows),
                  selected_scope="source_0 ownTRAIN K4 exact original presented JPEGs",
                  raw_human_data_read=False, held_human_outcomes_read=False,
                  source=bind(__file__), local_reused=reused, official_members_fetched=len(pending),
                  storage_bytes=sum(Path(row["path"]).stat().st_size for row in rows),
                  **provenance, **network)
    preserve(destination, result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    finished = run(args.output)
    print(json.dumps({k: finished[k] for k in ("status", "images", "local_reused",
                                               "official_members_fetched", "storage_bytes")}))
