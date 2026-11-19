"""Same six checked tau24 cases; head weights do not alter the equations."""
from pathlib import Path
import hashlib
from tools import shared_half_globalgain_fixture as base
assert hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()=='bf7044eef6cc0e480f407b262f47a28567f2251531935eccf732a00ed6b95cad'
FIXTURE_SHA256=base.FIXTURE_SHA256
CASES=base.CASES
overlay=base.overlay
target_parameters=base.target_parameters
verify_additional_cases=base.verify_additional_cases
verifier=base.verifier
