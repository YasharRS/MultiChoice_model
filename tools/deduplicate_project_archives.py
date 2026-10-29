"""Remove explicit superseded ZIPs only after every readable payload is preserved.

Original ZIP containers change; entry bytes and names remain recoverable from
the retained archive plus the residual archive and its mapping manifest.
"""
import argparse,hashlib,json,zipfile
from pathlib import Path,PurePosixPath

def digest(stream):
    h=hashlib.sha256()
    for part in iter(lambda:stream.read(1024*1024),b""):h.update(part)
    return h.hexdigest()

def deduplicate(keep,expected,older,residual,manifest,delete=False):
    folder=Path(r"C:\Users\YRS\Downloads").resolve();keep=Path(keep).resolve();residual=Path(residual).resolve();manifest=Path(manifest).resolve()
    paths=[Path(p).resolve() for p in older]
    if any(p.parent!=folder or p.suffix!=".zip" for p in [keep,residual,*paths]) or keep in paths:raise ValueError("Only explicit Downloads ZIPs are allowed")
    if residual.exists() or manifest.exists():raise FileExistsError("Cleanup proofs must be new")
    with keep.open("rb") as stream:
        if digest(stream)!=expected:raise ValueError("Retained certified archive differs")
    index={};mapping=[]
    with zipfile.ZipFile(keep) as archive:
        for entry in archive.infolist():
            if entry.is_dir():continue
            with archive.open(entry) as stream:h=digest(stream)
            index.setdefault(h,dict(archive=str(keep),member=entry.filename,bytes=entry.file_size))
    with zipfile.ZipFile(residual,"x",zipfile.ZIP_DEFLATED,compresslevel=5) as target:
        for path in paths:
            with path.open("rb") as stream:original_sha=digest(stream)
            record=dict(original_archive=str(path),original_sha256=original_sha,original_bytes=path.stat().st_size,entries=[])
            with zipfile.ZipFile(path) as archive:
                for entry in archive.infolist():
                    if entry.is_dir():continue
                    parts=PurePosixPath(entry.filename)
                    if parts.is_absolute() or ".." in parts.parts or ":" in entry.filename:raise ValueError("Unsafe ZIP member")
                    with archive.open(entry) as stream:h=digest(stream)
                    if h not in index:
                        name=path.stem+"/"+entry.filename
                        with archive.open(entry) as source,target.open(name,"w") as dest:
                            for part in iter(lambda:source.read(1024*1024),b""):dest.write(part)
                        index[h]=dict(archive=str(residual),member=name,bytes=entry.file_size)
                    record["entries"].append(dict(original_member=entry.filename,sha256=h,bytes=entry.file_size,preserved=index[h]))
            mapping.append(record)
        target.writestr("preservation_map.json",json.dumps(mapping,indent=2)+"\n")
    with zipfile.ZipFile(residual) as archive:
        if archive.testzip():raise ValueError("Residual archive CRC differs")
        for entry in archive.infolist():
            if entry.filename=="preservation_map.json":continue
            with archive.open(entry) as stream:h=digest(stream)
            if index[h]["member"]!=entry.filename:raise ValueError("Residual payload identity differs")
    result=dict(retained_archive=str(keep),retained_sha256=expected,residual_archive=str(residual),
        residual_bytes=residual.stat().st_size,preserved_original_entries=sum(len(m["entries"]) for m in mapping),
        originals=mapping,deleted=False)
    manifest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if delete:
        for path,record in zip(paths,mapping):
            if path.parent!=folder:raise ValueError("Deletion escaped explicit Downloads folder")
            with path.open("rb") as stream:
                if digest(stream)!=record["original_sha256"]:raise ValueError("Original changed before removal")
            path.unlink()
        result["deleted"]=True;result["net_bytes_freed"]=sum(m["original_bytes"] for m in mapping)-residual.stat().st_size
        manifest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return {k:v for k,v in result.items() if k!="originals"}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keep",required=True);p.add_argument("--expected-sha256",required=True);p.add_argument("--older",nargs="+",required=True)
    p.add_argument("--residual",required=True);p.add_argument("--manifest",required=True);p.add_argument("--delete-verified",action="store_true")
    a=p.parse_args();print(json.dumps(deduplicate(a.keep,a.expected_sha256,a.older,a.residual,a.manifest,a.delete_verified),indent=2))
