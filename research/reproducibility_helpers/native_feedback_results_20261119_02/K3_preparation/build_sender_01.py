"""Prepare a single guarded new scientific submission, with exact-owner search."""
import hashlib
import json
from pathlib import Path

B = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi alternative decision making project')
R = Path(r'C:/Users/YRS/Documents/ChatGPT/Multi Alternative Decision-Making/Multichoice_goal38_restart')
P = Path(__file__).resolve().parent

def main():
    preparation = json.loads((P/'preparation_receipt_01.json').read_bytes())
    deployment = Path(preparation['result']['deployment']['path'])
    proposal = R/'research/K3_COW_DOG_IDENTIFICATION_PROPOSAL_20261119.json'
    proposal_sha = hashlib.sha256(proposal.read_bytes()).hexdigest()
    source = (B/'work/K3_gain24_native_preparation_01/submit_registered_gain24_once_01.py').read_text(encoding='utf8')
    old_path = 'work/K3_gain24_R1_01/yasharkhiabanian/t11-gain24-7f6d2b8da15b/deployment.json'
    assert source.count(old_path) == 1
    source = source.replace(old_path, deployment.relative_to(B).as_posix())
    for old, new in [('K3_TAU24_SHARED_GAIN_PROPOSAL_20261119.json', proposal.name),
                     ('de1d80ce1923d6ce7ab4b731ee26cb14318780d86c7234e516a24da595f6bba1', proposal_sha),
                     ("auth['preferred_owner']=='yasharkhiabanian'", "auth['actual_improvement_unknown'] is True and auth['technical_retry'] is False")]:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    source = source.replace('gain24','cowdog24')
    start, end = source.index('def absence(client,job):'), source.index('\ndef main():')
    replacement = '''def absence(client,job):
    observations=[]
    for text,required in [('w0-feedback-49a5b95f7961','yasharkhiabanian/w0-feedback-49a5b95f7961'),(job['job'],None)]:
        query=ApiListKernelsRequest();query.group=KernelsListViewType.PROFILE;query.user=job['account'];query.search=text
        query.language=query.kernel_type=query.output_type='all';query.page_size=100;query.page=1
        response=client.kernels.kernels_api_client.list_kernels(query)
        refs=[x.ref.strip('/').removeprefix('code/') for x in response.kernels or []]
        assert len(refs)<100 and not response.next_page_token and all(ref.startswith(job['account']+'/') for ref in refs)
        if required:assert refs==[required], 'Existing private exact-owner positive control failed'
        else:assert refs==[], 'Prior exact new reference needs reconciliation'
        observations.append(dict(search=text,refs=refs,exhaustive=True))
    return dict(method='Authenticated exact-owner search with private running positive control',observations=observations)
'''
    source = source[:start]+replacement+source[end:]
    source = source.replace('One expressly authorized private same-seed hedge. Never resubmit an intent.',
        'One new registered Cow/Dog identification point. Never resubmit an intent.')
    path = P/'submit_registered_cowdog24_once_01.py'
    compile(source, str(path), 'exec')
    with path.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(source)
    print(json.dumps(dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),submissions=0)))

if __name__ == '__main__':
    main()
