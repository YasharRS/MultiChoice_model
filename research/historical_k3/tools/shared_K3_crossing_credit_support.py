"""Load two independently reviewed heads without forging the canonical base."""
from types import SimpleNamespace
from pathlib import Path
import hashlib,json
import numpy as np
from tools import shared_K3_crossing_credit_native as native
from tools.filtered_wang_native import require
from tools.CowHorse_lossless_notebook import notebook_source

PAIR_MANIFEST_SHA256='7f756a1419a6774ab29e4aced41df8bb4ffd67bcd20aed5c1f4f8ea4026bdd70'

def paired_support(half,path):
    # This is a fresh imported helper instance. Its display and collector guards
    # use the same exact new serializer; no helper source on disk is modified.
    half.original_notebook_source=notebook_source
    path=Path(path).resolve();raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PAIR_MANIFEST_SHA256,'Only the independently reviewed pair manifest is eligible')
    manifest=json.loads(raw)
    require(manifest['schema']=='local_K3_CrossingCredit_pair_native_input_export_v1'
        and manifest['input_pair_identity_sha256']==native.correction_identity()['pair_identity_sha256']
        and manifest['identity']['roles']==native.correction_identity()['roles']
        and not manifest['raw_human_rows_target_counts_or_individuals_in_new_export']
        and not manifest['per_image_fitted_parameters'] and not manifest['accepted'],'Unreviewed or mislabeled two-head export')
    payloads={}
    for name,receipt in manifest['payloads'].items():
        data=Path(receipt['path']).read_bytes()
        require(hashlib.sha256(data).hexdigest()==receipt['sha256'] and len(data)==receipt['bytes'],'Model payload changed')
        payloads[name]=data
    def load_half_export(base_path):
        base=half.load_half_export(base_path)
        require(base['identity']['candidate_head']==manifest['identity']['roles']['reference']['head_file_sha256']
            and base['identity']['candidate_evidence']==manifest['identity']['roles']['reference']['evidence_file_sha256']
            and base['input_identity_sha256']==manifest['identity']['canonical_half_base_input_identity'],
            'The old canonical half-head is the actual paired reference only')
        candidate=np.load(manifest['payloads']['candidate_evidence']['path'],allow_pickle=False)
        require(candidate.shape==(540,30,3) and candidate.dtype==np.float64 and np.isfinite(candidate).all()
            and np.all(candidate>=0),'Corrected DATA evidence domain changed')
        base.update(correction_evidence=candidate,pair_manifest=manifest,pair_manifest_path=str(path))
        require(hashlib.sha256(candidate.tobytes(order='C')).hexdigest()==
            manifest['identity']['roles']['candidate']['evidence_canonical_sha256'],'Corrected canonical array changed')
        return base
    def half_notebook(deploy,*args,**kwargs):
        return half.half_notebook(deploy,*args,**kwargs)
    return SimpleNamespace(**dict(vars(half),load_half_export=load_half_export,
        half_notebook=half_notebook,pair_payload_bytes=payloads,pair_manifest=manifest,pair_manifest_path=path))
