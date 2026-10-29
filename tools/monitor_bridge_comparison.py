"""Follow submitted exact versions and back up files; never submit/retry/cancel jobs."""
from __future__ import annotations
import argparse,json,subprocess,sys,time
from pathlib import Path


def main(args):
    script=Path(__file__).resolve().parent;terminal={"COMPLETE","ERROR","CANCEL_ACKNOWLEDGED","CANCELLED"}
    started=time.monotonic();last=None;post_terminal=0
    while time.monotonic()-started<args.max_seconds:
        status=subprocess.run([sys.executable,str(script/"kaggle_parallel_vision.py"),"--jobs",str(args.jobs),"--state",str(args.state),"--action","status"],check=False)
        backup=subprocess.run([sys.executable,str(script/"vision_artifacts.py"),"--jobs",str(args.jobs),"--state",str(args.state),"--download","--retain-live-logs"],check=False)
        try:
            state=json.loads(args.state.read_text());jobs=json.loads(args.jobs.read_text())["jobs"]
            statuses={j["job"]:state["jobs"].get(j["job"],{}).get("status") for j in jobs}
            complete=True
            for job in jobs:
                path=args.state.parent/"artifact_inventory"/(job["job"]+".json")
                complete=complete and path.exists() and json.loads(path.read_text()).get("backup_complete",False)
            snapshot=dict(statuses=statuses,all_files_backed_up=bool(complete))
            if snapshot!=last:print("BRIDGE_MONITOR "+json.dumps(snapshot),flush=True);last=snapshot
            if all(value in terminal for value in statuses.values()):
                if complete:return 0
                post_terminal+=1
                if post_terminal>=3:print("BRIDGE_MONITOR published-file backup remains incomplete; inspect inventories",flush=True);return 2
        except (OSError,ValueError,KeyError) as exc:print("BRIDGE_MONITOR read error "+type(exc).__name__,flush=True)
        time.sleep(args.interval)
    print("BRIDGE_MONITOR local monitoring time limit reached; remote jobs unchanged",flush=True);return 3


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--jobs",type=Path,required=True);p.add_argument("--state",type=Path,required=True)
    p.add_argument("--interval",type=int,default=60);p.add_argument("--max-seconds",type=int,default=4500)
    raise SystemExit(main(p.parse_args()))
