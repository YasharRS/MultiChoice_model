"""Read two authorized isolated accounts; no uploads or submissions."""
from datetime import datetime,timezone
import json
from pathlib import Path
from tools import kaggle_parallel_vision as k
rows=[]
for owner in ('mehrdaddolatabadi','yasharkhiabanian'):
    try:
        with k.account_client(dict(account=owner,profile=owner,credential_store='os_keychain'),timeout=(10,30)) as client:
            q=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
            total,used,reserved=[x.total_seconds() for x in (q.total_time_allowed,q.time_used,q.time_reserved)]
        rows.append(dict(account=owner,status='available',total_seconds=total,used_seconds=used,
                         reserved_seconds=reserved,unreserved_seconds=max(0.,total-used-reserved)))
    except Exception as error:
        rows.append(dict(account=owner,status='read_error',error_type=type(error).__name__,http=k.http_code(error)))
record=dict(schema='W0_two_alternative_real_quota_probe_v1',checked_at=datetime.now(timezone.utc).isoformat(),rows=rows,submissions=0)
p=Path(__file__).with_name('alternative_quota_01.json')
with p.open('x',encoding='utf8') as f:json.dump(record,f,indent=2);f.write('\n')
print(json.dumps(record))
