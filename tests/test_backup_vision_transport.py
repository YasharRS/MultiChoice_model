"""No network or real account credentials are used in these transport tests."""
import os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import requests
from tools import backup_vision_outputs as backup


class TransportTests(unittest.TestCase):
    def test_downloads_ignore_netrc_and_strip_auth_even_when_connection_is_reused(self):
        parent=backup.ROOT.parent/'work/pooled_human_fit_20261101';parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='transport-',dir=parent) as folder:
            assert Path(folder).resolve().is_relative_to(parent.resolve())
            netrc=Path(folder)/'netrc';netrc.write_text('machine files.example.test login placeholder password placeholder\n')
            with patch.dict(os.environ,{'NETRC':str(netrc)}),backup.download_session() as session:
                for url in ('https://files.example.test/a','https://other.example.test/b'):
                    request=requests.Request('GET',url,headers={'Authorization':'placeholder-secret'})
                    prepared=session.prepare_request(request)
                    self.assertNotIn('Authorization',prepared.headers)
                self.assertFalse(session.trust_env)


    def test_separate_jobs_do_not_share_signed_download_sessions_or_sdk_auth(self):
        sessions=[];calls=[];root=backup.ROOT.parent/'work'
        class Session:
            def __init__(self):sessions.append(self);self.closed=False
            def __enter__(self):return self
            def __exit__(self,*args):self.closed=True
            def get(self,*args,**kwargs):raise AssertionError('No network in this test')
        def inventory(job,saved,folder,**options):
            calls.append(options['http_get'].__self__)
            assert options['download'] and options['retain_live'] and folder==root
            return dict(status='awaiting_publication',job=job['job'])
        with patch.object(backup,'inventory_job',side_effect=inventory):
            for name in ('account1','account2'):backup.one(dict(job=name),{},root,session_factory=Session)
        self.assertEqual(len(sessions),2);self.assertIsNot(calls[0],calls[1]);self.assertTrue(all(s.closed for s in sessions))


if __name__=='__main__':unittest.main()
