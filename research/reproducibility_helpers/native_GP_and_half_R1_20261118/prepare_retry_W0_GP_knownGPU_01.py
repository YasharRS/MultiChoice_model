"""Move one preserved failed transport request to a previously working owner."""
import hashlib,json,sys
from pathlib import Path
BASE=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
REPO=Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
OUT=BASE/'output/filtered_wang_fit_20261118_01'
IND=BASE/'output/filtered_wang_fit_20261118_01_independent'
sys.path.insert(0,str(REPO))
from tools import intrinsic_filtered_wang_gpu as frozen
from tools.monitor_intrinsic_filtered_wang import numerical_slot
from tools.kaggle_parallel_vision import state_lock
def main():
    failed=IND/'W0_GP_no_GPU_failure_review_01.json'
    assert hashlib.sha256(failed.read_bytes()).hexdigest()=='840f12c8c1e5e57ce72b77395b2f2e0e9cbce6900a369f830b3656b0d25642de'
    proof=json.loads(failed.read_bytes());assert proof['official_status']['status']=='ERROR' and proof['native_DATA_paths']==0
    with numerical_slot(state_lock,REPO.parent/'work/native_intrinsic_observer_coordination'):
        result=frozen.prepare(REPO.parent/'Multichoice_goal38_approved_c119e37',OUT/'prepared.json',OUT/'W0_post_R3_GP_01/next_request.json',OUT/'W0_post_R3_GP_01/history.json',BASE/'work/W0_post_R3_GP_retry_n1','aahm18766',parent_banks=(),active_deployments=(BASE/'work/k3_rank_one_half_n1/arminarabi/t11-rank-one-80bee3be0308/deployment.json',))
    path=IND/'W0_post_R3_GP_known_GPU_retry_preparation_01.json'
    with path.open('x',encoding='utf8') as f:json.dump(dict(result=result,prior_failure=str(failed),source=str(Path(__file__).resolve()),remote_submissions=0,accepted=False),f,indent=2)
    print(json.dumps(dict(deployment=result['deployment'],preparation=str(path))))
if __name__=='__main__':main()
