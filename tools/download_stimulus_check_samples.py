"""Read two pinned shared-cow stimulus files; never expose signed download URLs."""
from pathlib import Path
import argparse,hashlib,json,sys
from urllib.parse import urlsplit
import requests
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools.kaggle_parallel_vision import account_client,write_json


def download(output):
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve each pinned sample download')
    output.mkdir(parents=True);records=[]
    name='cow1-090-000-0.68.jpg'
    samples={'3class':'3-class_sim/3-class_sim/test_noisy/cow/'+name,
             '4class':'4-class/4-class/test_noisy/cow/'+name}
    with account_client(dict(account='yasharrs',profile='yasharrs')) as client:
        for task,relative in samples.items():
            req=ApiDownloadDatasetRequest();req.owner_slug='yasharrs';req.dataset_slug='eth-animal'
            req.file_name=relative;req.dataset_version_number=32;req.raw=True
            redirect=client.datasets.dataset_api_client.download_dataset(req)
            if urlsplit(redirect.url).scheme!='https':raise ValueError('HTTPS source required')
            # Separate request has no account authorization headers. Signed URLs
            # stay in memory; status failures deliberately do not echo the URL.
            raw=bytearray()
            with requests.get(redirect.url,stream=True,timeout=(20,90)) as response:
                if response.status_code!=200:raise RuntimeError('Stimulus read HTTP '+str(response.status_code))
                for block in response.iter_content(65536):
                    raw.extend(block)
                    if len(raw)>10*1024**2:raise ValueError('Expected one small image; full dataset downloads forbidden here')
            if not bytes(raw).startswith(b'\xff\xd8'):raise ValueError('Expected original JPEG bytes, not a rewritten image or archive')
            path=output/(task+'.jpg');path.write_bytes(raw)
            records.append(dict(task=task,dataset='yasharrs/eth-animal',version=32,relative_path=relative,
                path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
            print(json.dumps({key:records[-1][key] for key in ('task','version','bytes','sha256')}),flush=True)
    write_json(output/'manifest.json',dict(schema='pinned_shared_stimulus_sample_v1',samples=records,
        human_data_uploaded=False,notebook_submitted=False,signed_urls_recorded=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    try:download(a.output)
    except Exception as exc:
        print(json.dumps(dict(error=type(exc).__name__,message='Pinned stimulus read did not complete; no signed URL or credential logged.')),file=sys.stderr)
        raise SystemExit(1)
