"""Offline full-byte rehash of the exact completed K3 output; no API calls."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import time

BASE = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project")
REPO = Path(r"C:\Users\YRS\Documents\ChatGPT\Multi Alternative Decision-Making\Multichoice_goal38_restart")
OUT = BASE / "output/filtered_wang_fit_20261118_01"
DEST = OUT / "recorded_COMPLETE_preservation_01"

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def pin(p):
    return {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}

def fresh(p, data):
    with p.open("xb") as f:
        f.write(data)

def main():
    start = time.perf_counter()
    result_path = DEST / "backup_01/result.json"
    result = load(result_path)
    assert result["status"] == "exact_completed_backup_preserved"
    ip = Path(result["inventory"]["path"])
    assert sha(ip) == result["inventory"]["sha256"] == "3906992abb040d7665c3f6db489f4c8dda3abe1437d2acf0194498cba4643729"
    inv = load(ip)
    oldp = DEST / "recorded_terminal_inventory.json"
    assert sha(oldp) == "21efbfd87792162c8a90ccd4a14a467125c0b44556aba220480b8ffc48ba9ba0"
    old = load(oldp)
    assert inv["ref"] == old["ref"] == "hmohammadi03/t11-explore-primary-2cafae5533da"
    assert inv["version_number"] == old["version_number"] == 1
    assert inv["session_status"] == old["session_status"] == "COMPLETE"
    assert inv["backup_complete"] and not inv["listing_stale"] and not inv["errors"]
    assert inv["status"] == "backed_up"
    assert inv["available_files"] == inv["downloaded_files"] == len(inv["files"]) == 1248
    assert {v["name"] for v in inv["files"]} == {v["name"] for v in old["files"]}
    assert len({v["name"] for v in inv["files"]}) == 1248
    assert dt.datetime.fromisoformat(inv["terminal_status_checked_at"]) == dt.datetime.fromisoformat(old["terminal_status_checked_at"]) == dt.datetime.fromisoformat(result["terminal_status_checked_at"])
    source_path = DEST / "backup_01/fresh_source.json"
    source = load(source_path)
    assert source["ref"] == inv["ref"] and source["version"] == 1 and source["is_private"]
    assert source["source_fingerprint"] == "e560000e6c2d8cc75950afccc99f8ce7d9b1fcaed1e892cd7074e3ade097a391"
    assert source["machine_shape"] == "NvidiaTeslaT4" and source["GetKernelSessionStatus_calls"] == 0
    assert len(source["parents"]) == 2 and all(v["fresh_exact_source_verified"] and v["historical_terminal_status_retained"] for v in source["parents"])
    total = 0
    root = Path(inv["local_directory"]).resolve()
    for row in inv["files"]:
        p = Path(row["local_path"]).resolve()
        assert p.is_relative_to(root), p
        assert row["backup_status"] in {"downloaded", "verified"} and row["currently_published"]
        assert p.stat().st_size == row["size_bytes"] == row["downloaded_bytes"]
        assert sha(p) == row["sha256"], row["name"]
        total += p.stat().st_size
    assert total == inv["downloaded_bytes"] == inv["available_bytes"]
    finalp = DEST / "final_terminal_inventory.json"
    fresh(finalp, ip.read_bytes())
    att = {
        "schema": "exact_recorded_completed_K3_preservation_attestation_v1",
        "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "ref": inv["ref"], "version_number": 1, "session_status": "COMPLETE",
        "is_private": True, "source_fingerprint": source["source_fingerprint"],
        "inventory_sha256": sha(finalp), "backup_complete": True, "listing_stale": False,
        "available_files": 1248, "downloaded_files": 1248, "downloaded_bytes": total,
        "recorded_terminal_inventory_sha256": sha(oldp),
        "terminal_status_checked_at": inv["terminal_status_checked_at"],
        "exact_private_v1_current_source_verified": True,
        "exact_private_v1_parent_sources_verified": True,
        "all_published_files_rehashed": True,
        "fresh_terminal_status_inferred": False,
        "rehash_wall_seconds": time.perf_counter() - start,
        "inventory": pin(finalp), "result": pin(result_path), "fresh_source": pin(source_path),
        "registration": pin(REPO / "research/RECORDED_COMPLETE_K3_BACKUP_20261118.json"),
        "reviewer": pin(Path(__file__)),
        "scientific_admission": False,
    }
    ap = DEST / "preservation_attestation.json"
    fresh(ap, (json.dumps(att, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"status": "all_1248_published_files_rehashed", "proof": pin(ap), "inventory": pin(finalp), "bytes": total, "seconds": att["rehash_wall_seconds"]}))

if __name__ == "__main__":
    main()
