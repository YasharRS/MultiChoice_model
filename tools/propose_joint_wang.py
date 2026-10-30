"""Prepare initial joint inputs/full-Wang configurations after a failed fixed-input phase."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.research.joint_search import initial,BOUNDS,GAINS,CONTRASTS,WINDOWS,PARAMETER_ORDER
from bridge.evidence_capsule import EvidenceCapsule
from decision.extended import ExtendedCircuit


def prepare(round_id,part,bank,start=0,count=4,include_reference=False):
    bank=Path(bank);manifest=read(bank/'manifest.json');root=ROOT.parent/'work/iterative_human_fit'/round_id
    output=root/('proposals_'+part+'.json')
    if output.exists():raise FileExistsError('Never replace joint proposals')
    if manifest['round_id']!=round_id or manifest['status']!='prepared' or not 0<=start<8 or not 1<=count<=4 or start+count>8:raise ValueError('Invalid prepared joint initial batch')
    result=dict(schema='joint_wang_candidates_v1',round_id=round_id,part=part,circuit_variant='extended_runtime_v2',
        evidence_manifest_sha256=sha(bank/'manifest.json'),parameter_order=PARAMETER_ORDER,search_bounds=BOUNDS.tolist(),
        input_search=dict(gain_range=GAINS,gain_scale='log',contrast=CONTRASTS,window_ms=WINDOWS),
        candidates_by_task={},reference_by_task={},sobol_rate_rejections={},sensory_parameters_fitted=True,snn_training=False,human_data_uploaded=False,
        surrogate_only_for_proposals=True,full_native_validation_required=True,
        trust_region_reason='Previous broad fixed-input points were quiescent or failed human CV. Keep a local six-parameter region around responsive original dynamics while jointly testing sensory strength and duration; no one-parameter causal attribution is claimed.')
    for task,entry in manifest['tasks'].items():
        capsule=EvidenceCapsule(bank,sha(bank/'manifest.json'),task,entry['checkpoint_sha256'])
        candidates,rejected=initial(capsule);result['sobol_rate_rejections'][task]=rejected
        selected=candidates[start:start+count]
        reference=dict(id='original-circuit',evidence_case=manifest['reference_case'],gain=8.,contrast=1.,window_ms=1000.,circuit=ExtendedCircuit().to_dict())
        result['reference_by_task'][task]=dict(reference,mapping_sha256=capsule.cases[reference['evidence_case']]['mapping_sha256'])
        if include_reference:selected=[dict(reference,proposal='unchanged_previous_global_temporal_Wang_control')]+selected
        result['candidates_by_task'][task]=selected
    write(output,result);return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('round-id','part'):p.add_argument('--'+name,required=True)
    p.add_argument('--bank',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=4);p.add_argument('--include-reference',action='store_true')
    a=p.parse_args();path=prepare(a.round_id,a.part,a.bank,a.start,a.count,a.include_reference);print(json.dumps(dict(path=str(path.resolve()),sha256=sha(path))))
