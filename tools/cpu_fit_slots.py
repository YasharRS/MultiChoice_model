"""Two OS-held fitting slots; stale files cannot falsely reserve CPU capacity."""
from contextlib import contextmanager
from pathlib import Path
import errno,os,time


@contextmanager
def reserve(root,*,timeout=2700,on_wait=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+timeout;owned=None
    try:
        while owned is None:
            for number in range(2):
                stream=(root/f'slot_{number}.lock').open('a+b')
                if stream.seek(0,2)==0:stream.write(b'\0');stream.flush()
                stream.seek(0)
                try:
                    if os.name=='nt':
                        import msvcrt
                        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                    else:
                        import fcntl
                        fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                    owned=stream;break
                except OSError as exc:
                    stream.close()
                    if exc.errno not in (errno.EACCES,errno.EAGAIN) and getattr(exc,'winerror',None) not in (32,33,36):raise
            if owned is None:
                if time.monotonic()>=deadline:raise TimeoutError('Both CPU fitting slots are in use; no extra fit started')
                if on_wait:on_wait()
                time.sleep(min(.25,max(0,deadline-time.monotonic())))
        yield
    finally:
        if owned is not None:
            owned.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(owned.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(owned.fileno(),fcntl.LOCK_UN)
            owned.close()
