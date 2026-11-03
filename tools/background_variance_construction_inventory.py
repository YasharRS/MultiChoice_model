"""Same physical variant; corrected lifetime bookkeeping and fresh CPU proof."""
from pathlib import Path
from behavioral.pilot.common import read,sha
from tools.background_variance_inventory import ADDITIONS as OLD_ADDITIONS,PrivateSourceInventory,verify_evidence
ADDITIONS=OLD_ADDITIONS+('decision/variable_background_graph.py',)
ROOT=Path(__file__).resolve().parents[1]
CPU=ROOT.parent/'work/pooled_human_fit_20261103_v29/background_variance_CPU_validation_04'


def fixture_members():
    p=ROOT/'research/WANG_BACKGROUND_VARIANCE_CONSTRUCTION_REVIEW_20261103_v29.json';review=read(p)
    if review['status']!='verified_same_physics_ready_for_CUDA_canaries':raise ValueError('Reviewed lifetime repair required')
    if sha(CPU/'report.json')!=review['corrected_CPU_proof']['sha256']:raise ValueError('Corrected CPU proof changed')
    value=read(CPU/'report.json')
    if not value['passed']:raise ValueError('Complete repaired CPU proof required')
    result={'validation_evidence/background_variance/report.json':CPU/'report.json'}
    for c in value['cases'].values():
        for spec in c['files'].values():
            p=CPU/spec['path']
            if sha(p)!=spec['sha256']:raise ValueError('Corrected CPU fixture changed')
            result['validation_evidence/background_variance/'+spec['path']]=p
    return result
