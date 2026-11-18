"""Read one exact existing run and the same account's official quota. No submission."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from tools import kaggle_parallel_vision as kaggle

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
D = B / 'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'
OUT = B / 'output/filtered_wang_fit_20261118_01/YPK_read_only_retest_20261118_01.json'


def main():
    raw = D.read_bytes()
    doc = json.loads(raw)
    job = doc['job']
    assert job['account'] == job['profile'] == 'yasharkhiabanian'
    assert job['credential_store'] == 'os_keychain'
    assert doc['submission']['version_number'] == 1
    assert not OUT.exists(), 'Preserve previous observation; do not overwrite it'
    record = dict(schema='exact_account_readonly_retest_v1',
                  started_at=datetime.now(timezone.utc).isoformat(),
                  ref=job['kernel_slug'], version_number=1,
                  deployment_sha256=hashlib.sha256(raw).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  submissions=0, cancellations=0, shared_credentials_modified=False)
    try:
        with kaggle.account_client(job, timeout=(10, 30)) as client:
            status = kaggle.status_request(client, job, 1)
            quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
            def seconds(value):
                return value.total_seconds() if value is not None else None
            total = seconds(quota.total_time_allowed) if quota else None
            used = seconds(quota.time_used) if quota else None
            reserved = seconds(quota.time_reserved) if quota else None
        record.update(status='read_only_retest_succeeded', exact_run=status,
                      quota_seconds=dict(total=total, used=used, reserved=reserved,
                        unreserved_remaining=max(0., total-used-reserved)
                        if all(x is not None for x in (total, used, reserved)) else None),
                      quota_is_not_runtime_utilization_or_guaranteed_admission=True)
    except Exception as error:
        record.update(status='read_only_retest_failed', error_type=type(error).__name__,
                      http_code=kaggle.http_code(error))
        raise
    finally:
        record['checked_at'] = datetime.now(timezone.utc).isoformat()
        with OUT.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(record, stream, indent=2)
            stream.write('\n')
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
