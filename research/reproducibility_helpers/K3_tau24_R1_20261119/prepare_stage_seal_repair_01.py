"""Preserve the failed self-scanning intake; refine only secret detection."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

P = Path(__file__).resolve().parent
old = P / "seal_timing_stage_20261118_01.py"
data = old.read_bytes()
source = data.decode("utf-8")
before = 'assert b"KGAT_" not in data and b"\\\"api_token\\\":" not in data'
after = 'assert re.search(rb"\\x4bGAT_[0-9a-fA-F]{24,}", data) is None and b"\\\"api_token\\\":" not in data'
assert source.count(before) == 1
source = source.replace("import hashlib\n", "import hashlib\nimport re\n", 1).replace(before, after, 1)
for name in ("reviews", "reproducibility_helpers"):
    before = f'research/{name}/timing_native_execution_20261118'
    assert source.count(before) >= 1
    source = source.replace(before, before + "_02")
fresh = P / "seal_timing_stage_20261118_02.py"
with fresh.open("x", encoding="utf-8", newline="\n") as f:
    f.write(source)
failure = dict(
    schema="stage_seal_self_scan_intake_failure_v1", checked_at=datetime.now(timezone.utc).isoformat(),
    source=dict(path=str(old), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)),
    failure="The generic credential prefix string in the bookkeeping source triggered its own scanner before authority updates.",
    repair="Fresh immutable02 source detects actual token-shaped values instead of the harmless prefix string. Partially copied01 directories preserved;02 uses fresh directories.",
    model_sources_changed=False, API_calls=0, fits=0, remote_submissions=0,
)
with (P / "stage_seal_intake_failure_01.json").open("x", encoding="utf-8", newline="\n") as f:
    json.dump(failure, f, indent=2)
    f.write("\n")
print(json.dumps(dict(repaired_source=str(fresh), sha256=hashlib.sha256(fresh.read_bytes()).hexdigest())))
