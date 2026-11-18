import importlib.util,json,unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
path=Path(__file__).with_name('resume_timing_observer_queue_aware_01.py')
spec=importlib.util.spec_from_file_location('queue_recovery_test',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class QueueObservation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).with_name('queued_observation_test_evidence_01');cls.root.mkdir()
        cls.dep=cls.root/'deployment.json';cls.watch=cls.root/'watch.json'
        cls.job=dict(kernel_slug='arminarabi/owned-test',job='owned-test')
        cls.dep.write_text(json.dumps(dict(job=cls.job,task='3class')),encoding='utf8')
        cls.old=dict(ref=cls.job['kernel_slug'],version=1,available_files=7,downloaded_files=7,backup_complete=False)
        cls.watch.write_text(json.dumps(cls.old),encoding='utf8')
    def fake(self,status):
        @contextmanager
        def client(*a,**k):yield object()
        self.full_calls=0;self.saved=None
        def save(path,value):self.saved=value
        def full(path):self.full_calls+=1;return dict(status='FULL_BACKUP_REQUESTED')
        k=SimpleNamespace(account_client=client,status_request=lambda *a:dict(status=status,checked_at='2026-11-18T00:00:00+00:00'),write_json=save)
        return SimpleNamespace(kaggle=k,exact_version=lambda d:1,observe=full)
    def test_queued_retains_inventory_without_querying_logs_or_outputs(self):
        result=m.queue_aware_observe(self.fake('QUEUED'),self.dep)
        self.assertEqual(self.full_calls,0);self.assertEqual(result['available_files'],7)
        self.assertEqual(result['downloaded_files'],7);self.assertFalse(result['backup_complete'])
        self.assertEqual(result['observation_mode'],'exact_status_only_while_queued')
    def test_running_and_terminal_always_use_original_complete_backup(self):
        for status in ('RUNNING','COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'):
            result=m.queue_aware_observe(self.fake(status),self.dep)
            self.assertEqual(self.full_calls,1);self.assertEqual(result['status'],'FULL_BACKUP_REQUESTED')
    def test_a_live_old_observer_cannot_be_replaced(self):
        old_pid=m.pid_alive;m.pid_alive=lambda p:True
        p=self.root/'controller.json';p.write_text(json.dumps(dict(pid=123)),encoding='utf8')
        try:
            with self.assertRaises(AssertionError):m.recovery_state(p,123,{},self.job,1)
        finally:m.pid_alive=old_pid

if __name__=='__main__':unittest.main()
