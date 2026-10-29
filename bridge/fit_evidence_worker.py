"""One native-thread, process-bounded evidence fit."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import json,sys,traceback
from pathlib import Path
import numpy as np
from .evidence import fit_evidence


def main(path):
    p=json.loads(Path(path).read_text());out=Path(p["output"])
    try:
        x=np.load(p["array"],mmap_mode="r",allow_pickle=False)[p["indices"]]
        model=fit_evidence(x,p["labels"],p["classes"],family=p["family"],representation=p["representation"],
            temporal=p["temporal"],source_ids=p["source_ids"],provenance=p["provenance"],alpha=p["alpha"])
        model.save(out)
        result=dict(status="complete",parameters=model.parameters)
    except Exception as exc:
        result=dict(status="invalid",error=f"{type(exc).__name__}: {exc}");traceback.print_exc()
    out.with_suffix(".status.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":raise SystemExit(0 if main(sys.argv[1])["status"]=="complete" else 2)
