from __future__ import annotations
import hashlib,json,os,time
from pathlib import Path

BASE_RUN="20261029t130700z"
NOISES=(.68,.74,.80,.86,.92)
THRESHOLDS=(10.,15.,20.,25.,30.,35.,40.)
PREFIXES=(5,10,15,20,25,30)

def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def sha(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()
def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+"\n",encoding="utf-8")
    for attempt in range(20):
        try:tmp.replace(path);return
        except PermissionError:
            if attempt==19:raise
            time.sleep(.05)
def rank(value,namespace):return hashlib.sha256(f"0|{namespace}|{value}".encode()).hexdigest(),value
def artifact(inventory,name):
    inv=read(inventory) if not isinstance(inventory,dict) else inventory
    if not inv.get("backup_complete") or inv.get("version_number")!=1:raise ValueError("Exact-v1 publication is not fully preserved")
    entry=next(f for f in inv["files"] if f["name"]==name)
    path=Path(entry["local_path"])
    if entry.get("backup_status") not in ("downloaded","verified") or sha(path)!=entry["sha256"]:raise ValueError("Artifact digest differs: "+name)
    return path

def load_model(inventory,name):
    import numpy as np
    from bridge.evidence import EvidenceModel
    p=artifact(inventory,name);m=read(artifact(inventory,name[:-4]+".json"))
    if sha(p)!=m["npz_sha256"]:raise ValueError("Model/metadata binding differs")
    with np.load(p,allow_pickle=False) as a:w=a["weights"].copy();r=a["rms"].copy()
    return EvidenceModel(tuple(m["classes"]),m["family"],m["representation"],m["temporal"],w,r,m["positive_scale95"],m["fit_manifest"],m["alpha"])
