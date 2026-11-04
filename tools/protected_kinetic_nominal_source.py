"""Minimal, auditable derivation of the retained full-neuron nominal probe."""
from pathlib import Path


def derive(root):
    text = (Path(root)/'behavioral/research/synaptic_precision_nominal.py').read_text(encoding='utf-8')
    replacements = {
        "'decision.synaptic_precision_validation'": "'decision.protected_kinetic_validation'",
        "schema='full_Wang_synaptic_precision_nominal_v30'": "schema='full_Wang_protected_kinetic_nominal_v30'",
        "NUMEXPR_NUM_THREADS='1')": "NUMEXPR_NUM_THREADS='1',PYTHONPATH=str(Path(__file__).resolve().parents[2]))",
    }
    for old, new in replacements.items():
        if text.count(old) != 1:
            raise ValueError('Retained full-neuron probe derivation anchor changed: '+old)
        text = text.replace(old, new)
    # Save partially produced CUDA proof files too, if a gate fails.
    old = "        subprocess.run(gate_command,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(1200,deadline-time.monotonic())))\n    shutil.copytree(temp/'gate',folder/'gate',ignore=shutil.ignore_patterns('cuda_build'))"
    new = "        try:\n            subprocess.run(gate_command,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,min(1200,deadline-time.monotonic())))\n        finally:\n            if (temp/'gate').exists():shutil.copytree(temp/'gate',folder/'gate',ignore=shutil.ignore_patterns('cuda_build'))"
    if text.count(old) != 1:
        raise ValueError('Retained gate preservation anchor changed')
    return text.replace(old, new).encode('utf-8')
