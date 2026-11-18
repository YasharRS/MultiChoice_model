"""No-network tests for exact cached-COMPLETE backup admission and transport."""
from contextlib import nullcontext
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS, ModuleType
import sys
import unittest
from unittest.mock import patch

PATH=Path(__file__).resolve().parents[1]/'tools/backup_recorded_completed_wang.py'
spec=importlib.util.spec_from_file_location('_offline_recorded_complete',PATH)
adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
TMP=Path(r'C:\Users\YRS\Documents\ChatGPT\Multi alternative decision making project\output\filtered_wang_fit_20261118_01\joint_R1_frozen_confidence_01_independent')


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.folder=Path(tempfile.mkdtemp(prefix='offline_recovery_',dir=TMP))
        self.deployment=self.folder/'deployment.json'
        self.proof_path=self.folder/'frozen_terminal.json'
        ref=adapter.EXACT_REF;self.parent=ref.split('/')[0]+'/parent'
        self.doc={'schema':'wang_accuracy_dt_private_deployment_v1','status':'exact_private_v1','task':'3class','phase':'all',
            'job':dict(job=ref.split('/')[1],task='3class',account=ref.split('/')[0],profile=ref.split('/')[0],kernel_slug=ref,expected_version_number=1),
            'submission':dict(ref=ref,version_number=1,source_fingerprint='frozen-source',status='QUEUED',checked_at='2026-11-18T09:17:57+00:00',parent_sources=[dict(ref=self.parent,version=1,source_fingerprint='parent-source',checked_at='2026-11-18T09:17:55+00:00',resolution='current_exact_private_complete')]),
            'source_fingerprint':'frozen-source','parents':[dict(ref=self.parent,version=1)],'dataset':dict(ref='owner/data',version=1,is_private=True)}
        self.proof=dict(schema='vision_artifact_inventory_v1',ref=ref,account=ref.split('/')[0],job=ref.split('/')[1],version_number=1,session_status='COMPLETE',terminal_status_checked_at='2026-11-18T10:45:31+00:00',inventory_path=str(self.folder/'artifact_inventory'/(ref.split('/')[1]+'.json')),currently_published_files=1248,available_files=1248)
        self.deployment.write_text(json.dumps(self.doc));self.proof_path.write_text(json.dumps(self.proof))
        self.reg=dict(expected_ref=ref,expected_files=1248,deployment=adapter.pin(self.deployment),terminal_proof=adapter.pin(self.proof_path))

    def test_exact_cached_complete_accepts_queued_original_submission(self):
        adapter.validate_terminal(self.reg,self.doc,self.proof)

    def test_reject_wrong_family_version_status_and_mutable_proof(self):
        for key,value in [('session_status','RUNNING'),('session_status','QUEUED'),('version_number',2),('ref','owner/w0'),('account','other'),('terminal_status_checked_at','')]:
            proof=deepcopy(self.proof);proof[key]=value
            with self.subTest(key=key,value=value),self.assertRaises((ValueError,KeyError)):
                adapter.validate_terminal(self.reg,self.doc,proof)
        reg=deepcopy(self.reg);reg['terminal_proof']['path']=self.proof['inventory_path']
        with self.assertRaises(ValueError):adapter.validate_terminal(reg,self.doc,self.proof)

    def test_proof_and_deployment_changed_bytes_rejected(self):
        self.deployment.write_text('{}')
        with self.assertRaisesRegex(ValueError,'Pinned input changed'):adapter.checked(self.reg['deployment'])
        self.proof_path.write_text('{}')
        with self.assertRaisesRegex(ValueError,'Pinned input changed'):adapter.checked(self.reg['terminal_proof'])

    def test_processguard_exact_observer_refused(self):
        command='python -B native_api_backoff.py --module tools.deploy_wang_accuracy_dt -- observe "'+str(self.deployment)+'"'
        with self.assertRaisesRegex(RuntimeError,'live observer'):
            adapter.guard_processes(self.deployment,lambda:[dict(ProcessId=99,CommandLine=command)])
        adapter.guard_processes(self.deployment,lambda:[dict(ProcessId=98,CommandLine='python portal.py')])

    def metadata(self,ref):
        return NS(id=4 if ref==adapter.EXACT_REF else 5,ref=ref,current_version_number=1,is_private=True,enable_gpu=True,enable_tpu=False,machine_shape='NvidiaTeslaT4',dataset_data_sources=['owner/data/versions/1'],kernel_data_sources=[self.parent],competition_data_sources=[],model_data_sources=[])

    def test_fresh_job_and_parent_sources_no_status_method(self):
        calls=[]
        def get(query):
            ref=query.user_name+'/'+query.kernel_slug;calls.append(ref)
            return NS(metadata=self.metadata(ref),blob=NS(source='frozen-source' if ref==adapter.EXACT_REF else 'parent-source'))
        client=NS(kernels=NS(kernels_api_client=NS(get_kernel=get)))
        kaggle=NS(normalize_kernel_ref=lambda actual,expected:self.assertEqual(actual,expected),notebook_fingerprint=lambda source:source)
        def exact(client,ref,version):return self.metadata(ref),'frozen-source' if ref==adapter.EXACT_REF else 'parent-source'
        result=adapter.verify_remote(client,self.doc,{'kaggle_parallel_vision.py':kaggle,'deploy_sized_wang_hosted_resume.py':NS(exact_kernel=exact)},NS)
        self.assertEqual(calls,[adapter.EXACT_REF,self.parent]);self.assertEqual(result['GetKernelSessionStatus_calls'],0)
        self.assertTrue(result['parents'][0]['historical_terminal_status_retained'])

    def test_latest_version_or_source_change_refused(self):
        for change in ('version','fingerprint','private'):
            metadata=self.metadata(adapter.EXACT_REF)
            if change=='version':metadata.current_version_number=2
            if change=='private':metadata.is_private=False
            latest=NS(metadata=metadata,blob=NS(source='wrong' if change=='fingerprint' else 'frozen-source'))
            client=NS(kernels=NS(kernels_api_client=NS(get_kernel=lambda q:latest)))
            kaggle=NS(normalize_kernel_ref=lambda *a:None,notebook_fingerprint=lambda s:s)
            with self.subTest(change=change),self.assertRaises(ValueError):
                adapter.fresh_source(client,adapter.EXACT_REF,1,'frozen-source',kaggle,lambda *a:(self.metadata(adapter.EXACT_REF),'frozen-source'),NS)

    def test_signed_download_reserves_before_request_and_records_cooldown(self):
        events=[];gate=NS(reserve=lambda:events.append('reserved'),postpone=lambda seconds:events.append(('cooldown',seconds)),clock=lambda:0)
        def get(*args,**kwargs):events.append('request');return NS(status_code=429,headers={'Retry-After':'665'})
        adapter.gated_get(gate,get)('unused')
        self.assertEqual(events,['reserved','request',('cooldown',665.)])

    def test_exact_metadata_gpu_machine_private_requirements(self):
        for field,value in [('enable_gpu',False),('enable_tpu',True),('machine_shape','NvidiaTeslaP100'),('is_private',False)]:
            latest=NS(metadata=self.metadata(adapter.EXACT_REF),blob=NS(source='frozen-source'))
            exact_metadata=self.metadata(adapter.EXACT_REF);setattr(exact_metadata,field,value)
            client=NS(kernels=NS(kernels_api_client=NS(get_kernel=lambda q:latest)))
            kaggle=NS(normalize_kernel_ref=lambda *a:None,notebook_fingerprint=lambda s:s)
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'private T4'):
                adapter.fresh_source(client,adapter.EXACT_REF,1,'frozen-source',kaggle,lambda *a:(exact_metadata,'frozen-source'),NS)

    def test_original_inventory_route_historical_time_and_partial_failure(self):
        output=self.folder/'journal';output.mkdir();calls=[]
        complete=dict(self.proof,status='backed_up',listing_stale=False,downloaded_files=1248,backup_complete=True)
        inventory_path=Path(complete['inventory_path']);inventory_path.parent.mkdir();inventory_path.write_text(json.dumps(complete))
        def inventory(job,saved,root,**kwargs):
            calls.append((saved,kwargs));return deepcopy(complete)
        modules={'kaggle_parallel_vision.py':NS(state_lock=lambda p:nullcontext(),account_client=lambda *a,**k:nullcontext(NS())),
                 'vision_artifacts.py':NS(inventory_job=inventory),'backup_vision_outputs.py':NS(download_session=lambda:nullcontext(NS(get=lambda *a,**k:None))),
                 'deploy_wang_accuracy_dt.py':NS(OUTPUT_PRIORITY=('wang_fit/source_identity.json',))}
        fake=ModuleType('kagglesdk.kernels.types.kernels_api_service');fake.ApiGetKernelRequest=NS
        with patch.dict(sys.modules,{'kagglesdk.kernels.types.kernels_api_service':fake}),patch.object(adapter,'verify_remote',return_value=dict(verified=True)):
            result=adapter.run(self.reg,self.doc,self.proof,output,modules,NS(),lambda:[])
        self.assertEqual(result['terminal_status_checked_at'],self.proof['terminal_status_checked_at'])
        saved,kwargs=calls[0];self.assertEqual(saved['checked_at'],self.proof['terminal_status_checked_at'])
        self.assertTrue(kwargs['recorded_terminal']);self.assertFalse(kwargs['retain_live']);self.assertTrue(kwargs['canonical_outputs_only']);self.assertTrue(kwargs['download'])
        self.assertFalse(result['scientific_admission']);self.assertFalse(result['fresh_terminal_status_inferred'])
        partial=self.folder/'partial_journal';partial.mkdir();complete.update(backup_complete=False,downloaded_files=1030,status='partial')
        with patch.dict(sys.modules,{'kagglesdk.kernels.types.kernels_api_service':fake}),patch.object(adapter,'verify_remote',return_value=dict(verified=True)):
            with self.assertRaisesRegex(ValueError,'remains partial'):adapter.run(self.reg,self.doc,self.proof,partial,modules,NS(),lambda:[])
        self.assertTrue((partial/'inventory_result.json').exists())


if __name__=='__main__':unittest.main()
