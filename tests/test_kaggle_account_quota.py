from datetime import datetime,timezone,timedelta
from tools.kaggle_account_quota import snapshot


def test_quota_cache_is_account_isolated_and_does_not_repeat_fresh_requests(tmp_path):
    profiles={a:dict(name=a,role='compute') for a in ('first','second')};calls=[]
    def fetch(account,profile):
        calls.append((account,profile))
        return dict(account=account,remaining_hours=12 if account=='first' else 29,checked_at=datetime.now(timezone.utc).isoformat(),status='available')
    path=tmp_path/'quotas.json';a=snapshot(path,profiles,fetch=fetch);b=snapshot(path,profiles,fetch=fetch)
    assert a['first']['remaining_hours']==12 and b['second']['remaining_hours']==29 and len(calls)==2


def test_failed_refresh_preserves_a_stale_value_without_claiming_it_is_fresh(tmp_path):
    profiles={'first':dict(name='first',role='compute')}
    old=dict(account='first',remaining_hours=15,checked_at=(datetime.now(timezone.utc)-timedelta(hours=1)).isoformat(),status='available')
    snapshot(tmp_path/'quotas.json',profiles,fetch=lambda *args:old)
    def failed(*args):raise ConnectionError('temporary')
    result=snapshot(tmp_path/'quotas.json',profiles,fetch=failed)['first']
    assert result['remaining_hours']==15 and result['status']=='unavailable' and result['checked_at']==old['checked_at']
