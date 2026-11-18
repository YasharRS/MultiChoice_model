"""Shared process-safe SDK pacing and Retry-After; no credential or model edits."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time


class Gate:
    def __init__(self, path, interval=1.5, clock=time.time, sleep=time.sleep):
        self.path=Path(path).resolve();self.interval=interval;self.clock=clock;self.sleep=sleep
        if not 0.1 <= interval <= 60:raise ValueError('Bounded API spacing required')
        self.path.parent.mkdir(parents=True,exist_ok=True)

    @contextmanager
    def lock(self):
        import msvcrt
        with self.path.with_suffix('.lock').open('a+b') as stream:
            if stream.tell()==0:stream.write(b'0');stream.flush()
            while True:
                try:stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1);break
                except OSError:self.sleep(.05)
            try:yield
            finally:stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)

    def read(self):
        if not self.path.exists():return {}
        return json.loads(self.path.read_text(encoding='utf-8'))

    def write(self,value):
        temp=self.path.with_name(self.path.name+f'.{os.getpid()}.tmp')
        temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');os.replace(temp,self.path)

    def delay(self):return max(0.,self.read().get('blocked_until_epoch',0)-self.clock())

    def reserve(self):
        while True:
            with self.lock():
                x=self.read();now=self.clock()
                wait=max(x.get('blocked_until_epoch',0),x.get('next_call_epoch',0))-now
                if wait<=0:
                    x.update(schema='native_Kaggle_shared_API_backoff_v1',next_call_epoch=now+self.interval,
                             last_call_epoch=now,api_calls=x.get('api_calls',0)+1,minimum_spacing_seconds=self.interval)
                    self.write(x);return
            self.sleep(min(wait,1.))

    def postpone(self,seconds,reason='HTTP429'):
        if not isinstance(seconds,(int,float)) or isinstance(seconds,bool) or not 0<=seconds<=86400:
            raise ValueError('Invalid cooldown')
        with self.lock():
            x=self.read();now=self.clock();x.update(schema='native_Kaggle_shared_API_backoff_v1',
                blocked_until_epoch=max(x.get('blocked_until_epoch',0),now+seconds),
                last_cooldown_epoch=now,last_cooldown_seconds=seconds,last_cooldown_reason=reason)
            if reason=='HTTP429':x['http429_count']=x.get('http429_count',0)+1
            self.write(x)


def retry_seconds(value,now):
    try:return max(0.,float(value))
    except (TypeError,ValueError):
        try:return max(0.,parsedate_to_datetime(value).timestamp()-now)
        except (TypeError,ValueError,OverflowError):return 60.


def install(gate):
    import kagglesdk.kaggle_http_client as sdk
    previous=sdk.KaggleHttpClient.call
    if getattr(previous,'_native_gate',None):return
    def call(client,*args,**kwargs):
        gate.reserve()
        try:return previous(client,*args,**kwargs)
        except Exception as exc:
            response=getattr(exc,'response',None)
            if response is not None and response.status_code==429:
                gate.postpone(min(86400.,retry_seconds(response.headers.get('Retry-After'),gate.clock())))
            raise
    call._native_gate=gate
    sdk.KaggleHttpClient.call=call


def main():
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True)
    p.add_argument('--interval',type=float,default=1.5)
    x=p.add_mutually_exclusive_group(required=True);x.add_argument('--module');x.add_argument('--script',type=Path)
    p.add_argument('arguments',nargs=argparse.REMAINDER);a=p.parse_args()
    install(Gate(a.state,a.interval))
    args=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments
    sys.argv=[str(a.script) if a.script else a.module,*args]
    if a.script:runpy.run_path(str(a.script.resolve()),run_name='__main__')
    else:runpy.run_module(a.module,run_name='__main__',alter_sys=True)


if __name__=='__main__':main()
