from pathlib import Path
import importlib.util,json
from datetime import datetime,timezone
BASE=Path(r"C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project")
REPO=Path(r"C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart")
spec=importlib.util.spec_from_file_location("_bounded_W0_next_accounts",REPO/"research/reproducibility_helpers/probe_preferred_gpu_accounts.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=[m.probe(owner) for owner in ("arminarabi","aahm18766")]
p=BASE/"output/filtered_wang_fit_20261118_01/W0_next_compute_readiness_01.json"
with p.open("x",encoding="utf8") as f:json.dump(dict(checked_at=datetime.now(timezone.utc).isoformat(),accounts=rows,submissions_performed=0),f,indent=2)
for r in rows:print(json.dumps(dict(account=r["account"],status=r["status"],quota=r.get("quota"),occupancy=r.get("occupancy"))))
