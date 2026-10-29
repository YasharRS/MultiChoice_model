"""Local reference/recovery checks; never submit a notebook or read held-out outcomes."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.pilot.cohort import permitted_rows
from behavioral.pilot.observation import make_target,make_native,moments,loss
from behavioral.pilot.fitting import read_endpoints,bounded_attempts

def reference_fit(root,task,output_name="reference_cpu"):
    root=Path(root);human_root=root/"human";path=root/"reference"/(task+"_endpoints.jsonl")
    if Path(output_name).name!=output_name:raise ValueError("Output name must be a local directory name")
    out=root/output_name/task;out.mkdir(parents=True,exist_ok=True)
    if (out/"fit.json").exists():raise FileExistsError(out/"fit.json")
    human=permitted_rows(human_root,task,"inner_fit");sources={r["source_id"] for r in human};k=int(task[0])
    rows=[r for r in read_endpoints(path) if r["threshold_hz"]==25 and r["source_id"] in sources]
    view=make_native(rows,k);target=make_target(human,k);initial=moments(target,view)
    def progress(info):
        write(out/"progress.json",dict(status="running",task=task,phase="reference_calibration",**info));print("REFERENCE_FIT "+json.dumps(dict(task=task,**info)),flush=True)
    best,attempts=bounded_attempts(human_root,task,path,rows[0]["candidate"],25.,sources,target.norms,initial,out/"attempts",time.monotonic()+480,progress)
    result=dict(status="converged" if best else "failed",task=task,scope="reference H25; inner-fit humans only; no input selection",cohort_sha256=sha(human_root/"cohort.json"),
        endpoints_sha256=sha(path),attempts=attempts,initial_score=loss(target,view,initial,True),best=best)
    if best:
        val=permitted_rows(human_root,task,"inner_validation");ids={r["source_id"] for r in val}
        nv=make_native([r for r in read_endpoints(path) if r["threshold_hz"]==25 and r["source_id"] in ids],k)
        result["inner_validation"]=loss(make_target(val,k,target.norms),nv,best["theta"],True)
    write(out/"fit.json",result);write(out/"progress.json",dict(status=result["status"],task=task))
    print("REFERENCE_FIT_DONE "+json.dumps(dict(task=task,status=result["status"])),flush=True)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-root",type=Path,required=True);p.add_argument("--task",choices=("3class","4class"));p.add_argument("--recovery",action="store_true");p.add_argument("--output-name",default="reference_cpu")
    a=p.parse_args()
    if a.recovery:
        from behavioral.pilot.recovery import run
        r=run(a.run_root/"reference",a.run_root/"limited_recovery.json");print(json.dumps(r))
    else:reference_fit(a.run_root,a.task,a.output_name)
