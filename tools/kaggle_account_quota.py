"""Read account GPU allowance with isolated auth and a short-lived local cache.

Kaggle quota is account-wide allowance, not physical GPU utilization, project
budget, guaranteed availability or evidence of a running numerical computation.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import json

from tools.kaggle_parallel_vision import account_client,registered_profiles,state_lock,write_json,safe_message,parallel_workers

BASE_PROFILES={'yasharrs':'yasharrs','yasharrshahir':'personal','yshahir':'yshahir','thisisyrs':'thisisyrs'}


def account_profiles(profiles=None):
    profiles=registered_profiles() if profiles is None else profiles
    result={account:profile for account,profile in BASE_PROFILES.items() if profile in profiles}
    for profile,metadata in profiles.items():
        if metadata.get('role')=='compute' and metadata.get('name')==profile:result[profile]=profile
    return result


def query(account,profile):
    with account_client(dict(account=account,profile=profile),timeout=(10,20)) as client:
        response=client.kernels.kernels_api_client.get_accelerator_quota_statistics();gpu=response.gpu_quota
        total=gpu.total_time_allowed.total_seconds()/3600 if gpu and gpu.total_time_allowed is not None else None
        used=(gpu.time_used.total_seconds()/3600 if gpu.time_used is not None else 0.) if gpu else None
    return dict(account=account,profile=profile,total_hours=total,used_hours=used,
        remaining_hours=max(0.,total-used) if total is not None and used is not None else None,
        checked_at=datetime.now(timezone.utc).isoformat(),source='official_kaggle_account_accelerator_quota',status='available')


def cache_age(value,now):
    try:return (now-datetime.fromisoformat(value['checked_at'])).total_seconds()
    except (KeyError,ValueError,TypeError):return float('inf')


def snapshot(path,profiles=None,*,fetch=query,ttl=120):
    path=Path(path);now=datetime.now(timezone.utc);accounts=account_profiles(profiles)
    try:cached=json.loads(path.read_text())
    except (OSError,ValueError):cached={}
    pending={account:profile for account,profile in accounts.items() if not 0<=cache_age(cached.get(account,{}),now)<=ttl}
    if not pending:return {a:cached[a] for a in accounts}
    try:
        with state_lock(path):
            def one(item):
                account,profile=item
                try:return account,fetch(account,profile)
                except Exception as exc:
                    old=dict(cached.get(account,{}));old.update(account=account,profile=profile,status='unavailable',
                        error=safe_message(type(exc).__name__),last_attempt_at=now.isoformat())
                    return account,old
            with ThreadPoolExecutor(max_workers=parallel_workers(len(pending))) as pool:
                for account,value in pool.map(one,pending.items()):cached[account]=value
            write_json(path,cached)
    except RuntimeError:
        # Another viewer owns a refresh. Keep its last measured values rather
        # than launching duplicate account requests or blocking the terminal.
        pass
    return {a:cached.get(a,dict(account=a,status='refresh_pending',remaining_hours=None)) for a in accounts}
