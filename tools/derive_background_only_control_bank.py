"""Exploratory eligibility view of existing native paths; no new simulation.

The registered strict nominal40 analysis stays intact. Quiet response to a weak
40Hz cue is kept as a diagnostic, instead of excluding a circuit that responds
to its stronger actual sensory inputs. Spontaneous decision exclusion remains.
Human acceptance thresholds, readout outcomes and fitting losses are unchanged.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha


def derive(parent,output):
    parent,output=map(Path,(parent,output))
    if output.exists():raise FileExistsError('Preserve the registered and exploratory analyses separately')
    original=read(parent)
    if (original['schema']!='verified_gated_wang_readout_bank_v1' or
            original['status']!='verified' or original['require_preferred_control'] is not True or
            sha(original['native_source_proof'])!=original['native_source_proof_sha256'] or
            read(original['native_source_proof'])['status']!='verified'):
        raise ValueError('The original strict bank and independently verified native proof are required')
    value=deepcopy(original)
    for entry in value['jobs']:
        if entry['status']!='verified' or sha(entry['endpoint_path'])!=entry['endpoint_sha256']:
            raise ValueError('Native-derived readout payload changed')
        for candidate,thresholds in entry['threshold_eligibility'].items():
            for h,eligible in thresholds.items():
                bg=entry['background_crossings'][candidate][h]
                pref=entry['preferred_controls'][candidate][h]['eligible']
                if eligible is not (bg<=1 and pref):
                    raise ValueError('Parent eligibility is not the declared strict nominal-control rule')
                thresholds[h]=bool(bg<=1)
    value.update(require_preferred_control=False,
        exploratory_control_policy_revision=True,
        parent_strict_bank=str(parent.resolve()),parent_strict_bank_sha256=sha(parent),
        analysis_source_sha256=sha(Path(__file__)),
        control_policy_note='Keep background crossings<=1/20. Treat fixed40Hz preferred-cue responsiveness as an explicit diagnostic: actual sensory gain is fitted and may be much stronger. This post-hoc eligibility sensitivity analysis does not replace the registered strict result.',
        further_validation='A selected nominally-quiet candidate still needs strength-matched preferred-cue checks, full native repeated stimulus coverage and the unchanged human-fit acceptance criteria.',
        human_fit_acceptance_criterion_changed=False,
        new_neural_simulations=0,human_outcomes_used_for_readouts=False,goal_complete=False)
    write(output,value)
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();v=derive(args.parent,args.output)
    print({'status':v['status'],'new_neural_simulations':0,'exploratory':True})
