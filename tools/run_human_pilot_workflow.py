"""Supervise the authorized stages, without retrying any remote notebook.

Existing corrected screen v1 submissions are required. Later confirmation and
evaluation are separate registered stages, submitted at most once. A scientific
gate, local fit, publication or submission failure stops advancement and preserves
the available files. No raw human observations leave this computer.
"""
from __future__ import annotations
import argparse,ctypes,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha

TERMINAL={"COMPLETE","ERROR","CANCEL_ACKNOWLEDGED","CANCELLED"}

def alive(pid):
    if not pid:return False
    if os.name=="nt":
        kernel=ctypes.windll.kernel32
        kernel.OpenProcess.restype=ctypes.c_void_p
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:return False
        code=ctypes.c_ulong()
        try:return bool(kernel.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code))) and code.value==259
        finally:kernel.CloseHandle(ctypes.c_void_p(handle))
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False

class Workflow:
    def __init__(self,args):
        self.args=args;self.root=args.run_root.resolve();self.run_id=self.root.name
        self.prepared=ROOT/"dist/kaggle_human_pilot"/self.run_id
        self.logroot=self.root/"workflow_logs";self.logroot.mkdir(exist_ok=True)
        self.progress_path=self.root/"workflow.json";self.started=time.monotonic()
        self.env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",BLIS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        self.env["PYTHONPATH"]=str(ROOT)
        self.count=0

    def progress(self,phase,**detail):
        status=detail.pop("status","running")
        value=dict(schema="human_pilot_workflow_v1",pid=os.getpid(),run_id=self.run_id,status=status,phase=phase,
                   elapsed_seconds=time.monotonic()-self.started,updated_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**detail)
        write(self.progress_path,value);print("HUMAN_WORKFLOW "+json.dumps(value),flush=True)

    def command(self,runtime,arguments,label,timeout=3600):
        self.count+=1;log=self.logroot/f"{self.count:03d}-{label}.log"
        with log.open("w",encoding="utf-8") as stream:
            p=subprocess.run([str(runtime),"-u",*map(str,arguments)],cwd=ROOT,env=self.env,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
        if p.returncode:raise RuntimeError(f"{label} failed ({p.returncode}); see {log}")

    def paths(self,stage):return self.prepared/stage/"jobs_manifest.json",self.root/stage/"deployment.json"

    def watch(self,stage,existing_monitor_pid=None):
        jobs,state=self.paths(stage);spec=read(jobs);maximum=max(j["wall_seconds"] for j in spec["jobs"])+900
        end=time.monotonic()+maximum;self.progress("waiting_gpu",stage=stage)
        while time.monotonic()<end:
            external=stage=="screen-fixed" and alive(existing_monitor_pid)
            if not external:
                # Status and published-file download are repeatable read-only
                # operations. Submission is deliberately outside this loop.
                self.command(self.args.api_python,["tools/kaggle_parallel_vision.py","--jobs",jobs,"--state",state,"--action","status"],stage+"-status",120)
                self.command(self.args.api_python,["tools/vision_artifacts.py","--jobs",jobs,"--state",state,"--download","--retain-live-logs"],stage+"-backup",1200)
            deployment=read(state);statuses=[];backups=[]
            for job in spec["jobs"]:
                entry=deployment["jobs"][job["job"]]
                if entry.get("version_number")!=1 or entry.get("ref")!=job["kernel_slug"]:raise ValueError("Expected the submitted exact v1 only")
                statuses.append(entry.get("status"));inventory=state.parent/"artifact_inventory"/(job["job"]+".json")
                backups.append(inventory.exists() and read(inventory).get("backup_complete",False))
            self.progress("waiting_gpu",stage=stage,remote_statuses=statuses,all_files_preserved=all(backups))
            if all(s in TERMINAL for s in statuses):
                if all(backups):
                    if not all(s=="COMPLETE" for s in statuses):raise RuntimeError(f"{stage} ended with {statuses}; files preserved; no notebook retry")
                    return
                if not external:
                    # Another check may expose files whose publication lagged
                    # session completion, but never starts a replacement job.
                    self.progress("awaiting_published_files",stage=stage,remote_statuses=statuses)
            time.sleep(45)
        raise TimeoutError(f"{stage} monitoring limit; remote jobs unchanged")

    def collect(self,stage):
        jobs,state=self.paths(stage);out=self.root/stage/"verified"
        self.progress("verify_native_bank",stage=stage)
        if (out/"comparison.json").exists():
            proof=read(out/"comparison.json")
            if proof["status"]!="verified" or proof["deployment_sha256"]!=sha(state):raise ValueError("Existing bank proof is incomplete or stale")
        else:self.command(self.args.wang_python,["tools/collect_human_pilot.py","--jobs",jobs,"--state",state,"--run-root",self.root,"--output",out],stage+"-verify",1800)

    def paired_cpu(self,stage,action=None):
        self.progress("local_cpu",stage=stage,action=action)
        running=[]
        try:
            for task in ("3class","4class"):
                if action is None:
                    destination=self.root/stage/"cpu"/task/"selection.json"
                    arguments=["-m","behavioral.pilot.fitting","--run-root",self.root,"--stage-root",self.root/stage,"--task",task]
                else:
                    destination=self.root/"final"/task/("calibration.json" if action=="calibrate" else "evaluation.json")
                    arguments=["-m","behavioral.pilot.finalize","--run-root",self.root,"--task",task,"--action",action]
                if destination.exists():
                    expected="complete" if action!="calibrate" else "locked"
                    if read(destination)["status"]!=expected:raise RuntimeError("Existing local result is incomplete; no automatic restart")
                    continue
                log=(self.logroot/f"{stage}-{action or 'select'}-{task}.log").open("w",encoding="utf-8")
                process=subprocess.Popen([str(self.args.cpu_python),"-u",*map(str,arguments)],cwd=ROOT,env=self.env,stdout=log,stderr=subprocess.STDOUT)
                running.append((process,log,destination,task))
            deadline=time.monotonic()+2750
            while any(p.poll() is None for p,_,_,_ in running):
                if time.monotonic()>deadline:raise TimeoutError("Local per-task stage limit")
                time.sleep(1)
            for p,log,destination,task in running:
                log.close()
                expected="locked" if action=="calibrate" else "complete"
                if p.returncode or not destination.exists() or read(destination)["status"]!=expected:
                    raise RuntimeError(f"{task} {stage} {action or 'selection'} incomplete; see {log.name}")
        finally:
            for p,log,_,_ in running:
                if p.poll() is None:p.kill();p.wait()
                if not log.closed:log.close()

    def submit_new_stage(self,stage):
        self.progress("prepare_next_stage",stage=stage)
        jobs,state=self.paths(stage)
        if jobs.exists():
            # An existing prepared/submitted later stage requires deliberate
            # inspection; never infer permission to create another version.
            raise FileExistsError(f"{stage} already prepared; no automatic resubmission")
        self.command(self.args.wang_python,["tools/build_human_pilot.py","--run-id",self.run_id,"--stage",stage,"--screen-stage","screen-fixed"],stage+"-prepare",600)
        self.command(self.args.api_python,["tools/kaggle_parallel_vision.py","--jobs",jobs,"--state",state,"--action","preflight"],stage+"-preflight",180)
        self.progress("submit_new_registered_stage",stage=stage)
        self.command(self.args.api_python,["tools/kaggle_parallel_vision.py","--jobs",jobs,"--state",state,"--action","submit"],stage+"-submit",180)

    def report(self):
        self.command(self.args.wang_python,["tools/report_human_pilot.py","--run-root",self.root],"report",120)

    def run(self):
        lock=self.root/"workflow.lock"
        with lock.open("x") as stream:stream.write(str(os.getpid()))
        try:
            jobs,state=self.paths("screen-fixed")
            spec=read(jobs);deployment=read(state)
            if any(deployment["jobs"][j["job"]].get("version_number")!=1 for j in spec["jobs"]):raise ValueError("The corrected initial screens must already be explicitly submitted")
            for stage in ("screen-fixed","confirm","evaluate"):
                if stage!="screen-fixed":self.submit_new_stage(stage)
                self.watch(stage,self.args.existing_monitor_pid if stage=="screen-fixed" else None)
                self.collect(stage)
                if stage!="evaluate":self.paired_cpu(stage)
                self.report()
            self.paired_cpu("final",action="calibrate")
            self.paired_cpu("final",action="evaluate")
            self.report()
            self.progress("preserve_final_delivery")
            if shutil.disk_usage(self.root).free<750*1024**2:raise OSError("Not enough free space for an independent archive; all raw artifacts remain in the run directory")
            output=Path.home()/"Downloads"/f"human_pilot_results_{self.run_id}.zip"
            self.command(self.args.cpu_python,["tools/package_human_pilot.py","--run-root",self.root,"--output",output],"archive",900)
            self.progress("finished",delivery=str(output),status="complete")
            return 0
        except Exception as exc:
            self.progress("stopped_without_retry",status="needs_review",error=type(exc).__name__+": "+str(exc))
            (self.root/"workflow_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
            try:self.report()
            except Exception:pass
            return 2
        finally:lock.unlink(missing_ok=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-root",type=Path,required=True)
    p.add_argument("--api-python",type=Path,required=True);p.add_argument("--cpu-python",type=Path,required=True);p.add_argument("--wang-python",type=Path,required=True)
    p.add_argument("--existing-monitor-pid",type=int)
    raise SystemExit(Workflow(p.parse_args()).run())
