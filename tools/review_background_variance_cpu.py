"""Replay saved physical proofs and independently check native input moments.

This reviewer uses no producer moment helper, human rows or behavioral loss.
An explicit single event additionally verifies the executed AMPA jump/decay
on both neuron types and isolated replicas in the full recurrent graph.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision.background_variance import BackgroundVarianceCircuit, build_background_variance_network
from decision.config import WangConfig
from decision.validation import _hash, _json, _claim_output


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=_hash(path))


def review(registration, proof, output):
    import brian2 as br
    root = _claim_output(output)
    start, cpu = time.monotonic(), time.process_time()
    registration, proof = Path(registration).resolve(), Path(proof).resolve()
    reg, saved = [json.loads(p.read_text(encoding="utf-8")) for p in (registration, proof)]
    if (reg["physical_parameters"]["eta"] != [1,1.5,2]
            or not saved["passed"] or set(saved["cases"]) != {"3","4"}):
        raise ValueError("Prospective exact envelope and complete two-task CPU proof required")
    for spec in reg["source_hashes"].values():
        if _hash(spec["path"]) != spec["sha256"]:
            raise ValueError("Registered source changed")
    for name, digest in saved["source_hashes"].items():
        if _hash(ROOT/"decision"/name) != digest:
            raise ValueError("Executed CPU validation source changed")
    entries = []
    for task, result in saved["cases"].items():
        if not result["passed"] or not all(c["passed"] for c in result["checks"].values()):
            raise ValueError("A full graph parity or isolation check failed")
        for spec in result["files"].values():
            p = (proof.parent/spec["path"]).resolve()
            if not p.is_relative_to(proof.parent) or _hash(p) != spec["sha256"]:
                raise ValueError("CPU fixture changed or escaped proof directory")
        cfg = WangConfig(int(task), batch_size=2, duration_ms=2, stim_on_ms=.5, stim_off_ms=1.5)
        # Exact graph-source/rate and standalone key inspection.  No simulation
        # or probability estimate substitutes for these physical arrays.
        physical = build_background_variance_network(cfg)
        rows = [BackgroundVarianceCircuit(background_jump_scale=x) for x in (1.5,2)]
        physical.set_parameters(rows)
        arguments = physical.run_args(np.zeros(cfg.n_choices), rows)
        rate_checks = []
        for label, n, jump in (("background_e",1600,2.1/25), ("background_i",400,1.62/20)):
            rates = np.asarray(physical.objects[label].rates[:]/br.Hz).reshape(2,n)
            weights = np.asarray(physical.objects[label+"_connection"].w[:]).reshape(2,n)
            base = np.full(n,2400.)
            if label == "background_e":
                base[:cfg.n_choices*240] = 2392.
            for slot, eta in enumerate((1.5,2)):
                np.testing.assert_array_equal(rates[slot],base/eta)
                np.testing.assert_array_equal(weights[slot],np.full(n,jump*eta))
                p, p0 = rates[slot]*.0001, base*.0001
                mean = (1-p)*0 + p*weights[slot]
                var = (1-p)*(0-mean)**2 + p*(weights[slot]-mean)**2
                np.testing.assert_allclose(mean,jump*p0,rtol=1e-15,atol=0)
                np.testing.assert_allclose(var/(jump**2*p0*(1-p0)),(eta-p0)/(1-p0),rtol=2e-15)
            src = physical.objects[label]
            arg = [v for key,v in arguments.items()
                   if getattr(key,"group_name",None)==src.name and getattr(key,"name",None)=="rates"]
            if len(arg) != 1:
                raise ValueError("Native source must have exactly one executable rates argument")
            np.testing.assert_array_equal(np.asarray(arg[0]/br.Hz),rates.reshape(-1))
            rate_checks.append(dict(source=label,independent_per_neuron=True,
                mean_max_abs=float(np.max(abs(rates*weights-base*jump))),
                finite_step_variance_ratio_eta2=float((2-p0[0])/(1-p0[0]))))
        if np.any(next(iter(arguments.values()))):
            raise ValueError("Zero sensory input became nonzero")
        del physical
        gc.collect()
        # One known external event per replica/type; no sensory/recurrent
        # arrivals are present, since these weak pulses induce no cell spikes.
        tape={"background_e":(np.array([0,1600]),np.zeros(2)),
              "background_i":(np.array([0,400]),np.zeros(2)),
              "stimulus_e":(np.array([],dtype=int),np.array([],dtype=float))}
        graph=build_background_variance_network(cfg,replay=tape,
            stimulus_rates_hz=np.zeros(cfg.n_choices),monitor_state={"e":[0,1600],"i":[0,400]})
        graph.set_parameters(rows)
        graph.E.V=-70*br.mV
        graph.I.V=-70*br.mV
        graph.run()
        counts=graph.collect()["pool_counts"]
        if np.count_nonzero(counts) or len(graph.monitors["excitatory_spikes"].i) or len(graph.monitors["inhibitory_spikes"].i):
            raise ValueError("Single-event analytical fixture unexpectedly spiked")
        arrays={"pool_counts":counts}
        max_error=0.
        for label,jump in (("excitatory",2.1/25),("inhibitory",1.62/20)):
            mon=graph.monitors[label+"_state"]
            values=np.asarray(mon.gea[:]);expected=np.array([1.5,2])[:,None]*jump*.95**np.arange(20)[None,:]
            np.testing.assert_allclose(values,expected,rtol=1e-14,atol=1e-15)
            max_error=max(max_error,float(np.max(abs(values-expected))))
            arrays[label+"_gea"]=values
        path=root/f"K{task}_single_event.npz"
        np.savez_compressed(path,**arrays)
        entries.append(dict(task=task,status="verified",CPU_proof_files_checked=len(result["files"]),
            source_moments=rate_checks,single_event_decay_max_abs=max_error,fixture=bind(path),
            original_parity_and_isolation=saved["cases"][task]["checks"]))
        del graph
        gc.collect()
    report=dict(schema="independent_background_variance_CPU_review_v1",status="verified",
        recorded_at=datetime.now(timezone.utc).isoformat(),registration=bind(registration),
        producer_proof=bind(proof),reviewer=bind(__file__),tasks=entries,
        independent_AMPA_single_event_check=True,source_moments_not_estimated_from_human_data=True,
        CPU_CUDA_proof_pending=True,new_native_data_paths=0,new_behavior_fits=0,
        human_fit_accepted=False,goal_complete=False,
        process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start)
    _json(root/"review.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registration",type=Path,required=True)
    p.add_argument("--proof",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=review(a.registration,a.proof,a.output)
    print(json.dumps(dict(status=r["status"],tasks=len(r["tasks"]),CPU_only=True)))
