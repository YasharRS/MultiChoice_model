"""Bind identical causal readout profiling to verified native circuit history."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from behavioral.research.profiled_search import profile_cases
from behavioral.research.gated_readout import GATE_FRACTIONS


def build(round_id,stages,fitting_stages,gated_proofs,bank,output):
    if len(stages)!=len(fitting_stages) or len(stages)!=len(gated_proofs):raise ValueError('One native/fit/gated proof per stage required')
    output=Path(output)
    if output.exists():raise FileExistsError('Search history is immutable')
    result=dict(schema='profiled_wang_search_history_v1',round_id=round_id,evidence_manifest_sha256=sha(bank),
        gate_fractions=list(GATE_FRACTIONS),stages=list(stages),tasks={task:{} for task in ('3class','4class')},
        new_neural_simulations=0,acquisition_only=True,views_are_not_independent_repetitions=True)
    for stage,fitting_stage,gated_path in zip(stages,fitting_stages,map(Path,gated_proofs)):
        native=ROOT.parent/'work/kaggle_parallel_vision'/(round_id+'-'+stage)/'verified/comparison.json'
        proof=read(native);derived=read(gated_path)
        if proof['status']!='verified' or derived['status']!='verified' or derived['schema']!='verified_gated_wang_readout_bank_v1':raise ValueError('Complete native and derived proofs required')
        if derived['native_source_proof_sha256']!=sha(native) or derived['gate_fractions']!=list(GATE_FRACTIONS):raise ValueError('Native/gate lineage differs')
        for task in result['tasks']:
            directory=ROOT.parent/'work/iterative_human_fit'/round_id/'cpu'/task/fitting_stage
            fitted=directory/'result.json';fit=read(fitted);coarse=directory/'coarse/comparison.json';cv=read(coarse)
            if fit['status']!='complete' or fit['bank_sha256']!=sha(gated_path) or cv['binding']['bank_sha256']!=sha(gated_path):raise ValueError('Fitting history is not complete or bound to the gated native paths')
            endpoint=next(j for j in derived['jobs'] if j['task']==task)
            if sha(endpoint['endpoint_path'])!=endpoint['endpoint_sha256'] or cv['binding']['endpoint_sha256']!=endpoint['endpoint_sha256']:raise ValueError('Derived endpoints changed')
            profiled=profile_cases(cv);destination=output.parent/(output.stem+'_reports')/task/(stage+'.json')
            if destination.exists():raise FileExistsError('Profiled CV report already exists')
            write(destination,profiled)
            result['tasks'][task][stage]=dict(report=str(destination.resolve()),report_sha256=sha(destination),
                coarse=str(coarse.resolve()),coarse_sha256=sha(coarse),fit=str(fitted.resolve()),fit_sha256=sha(fitted),
                native_proof=str(native.resolve()),native_proof_sha256=sha(native),
                gated_proof=str(gated_path.resolve()),gated_proof_sha256=sha(gated_path))
    write(output,result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--round-id',required=True)
    for name in ('stages','fitting-stages','gated-proofs'):p.add_argument('--'+name,nargs='+',required=True)
    for name in ('bank','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=build(a.round_id,a.stages,a.fitting_stages,a.gated_proofs,a.bank,a.output)
    print(r['schema'])
