from pathlib import Path
import hashlib,json,sys
BASE=Path(r"C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project")
R=Path(r"C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart")
O=BASE/"output/filtered_wang_fit_20261118_01";I=BASE/"output/filtered_wang_fit_20261118_01_independent"
sys.path.insert(0,str(R))
from tools import intrinsic_filtered_wang_gpu as builder
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock
review=I/"W0_post_bottleneck_GP_independent_review_03.json"
assert hashlib.sha256(review.read_bytes()).hexdigest()=="1a6b48523bced25623b4b700d2a4492c78cc819ac19b6fbd21669293c7908934"
v=json.loads(review.read_bytes());assert v["status"]=="passed" and v["actual_R1_points"]==7
with numerical_slot(state_lock,R.parent/"work/native_intrinsic_observer_coordination"):
 result=builder.prepare(R.parent/"Multichoice_goal38_approved_c119e37",O/"prepared.json",O/"W0_post_bottleneck_GP_01/next_request.json",O/"W0_post_bottleneck_GP_01/history.json",BASE/"work/W0_post_bottleneck_GP_n1","aahm18766",parent_banks=(),active_deployments=(BASE/"work/k3_half_R3_01/arminarabi/t11-half-r3-d94875f42809/deployment.json",))
with (I/"W0_post_bottleneck_GP_preparation_01.json").open("x",encoding="utf8") as f:json.dump(dict(result=result,independent_review=str(review),remote_submissions=0,accepted=False),f,indent=2)
print(json.dumps(result))
