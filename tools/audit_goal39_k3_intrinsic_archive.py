"""Bind the six measured protected t11 intrinsic perturbations without rescoring."""
from argparse import ArgumentParser
from pathlib import Path

from tools.audit_goal39_image_choice_localization import OUT, ROOT, WORK, checked, require
from tools.compare_goal38_sensory_reporting import save_new
from tools.kaggle_parallel_vision import now
from tools.protected_kinetic_api import bind, read


BASE = WORK / "pooled_human_fit_20261111_v37"
SCHEMA = "goal39_protected_k3_intrinsic_archive_v1"
WAVES = {
    1: "4c376bfbb5e90b45ab708d00b11464821e3ce83a513a3d24073780c00f7a21c3",
    2: "cf3903c19de1717affa6fda5a572fa9062bfc550ca18b51ba5f381d83babe66f",
}
HEAD = "9506e75dee5b07623b66fcde7646c6b8a285ff5203bb350a0c99e801ed1f8591"
AXES = ("w_plus","inhibition_scale","nmda_conductance_scale")


def summarize(output):
    require(output.resolve().parent == OUT.resolve(), "Use a fresh scoped Goal39 artifact")
    registration = bind(ROOT/"research/GOAL37_RECURRENCE_INTERACTION_20261111_02.json")
    require(registration["sha256"]=="6b5dac913de69e0bb577c3716d717dec22848e9614b0a8bd3402ee30f07c8c14",
            "Original fixed-head proposal registration differs")
    published = bind(ROOT/"research/GOAL37_RECURRENCE_WAVE2_REVIEW_20261111.json")
    seal = read(checked(published))
    require(seal["K3"]["trial"]==6 and not seal["incumbent_promoted"],"Original published disposition differs")
    results, waves, constants = [], {}, []
    for wave,digest in WAVES.items():
        ref = dict(path=str(BASE/f"recurrence_wave0{wave}_paired_effects_01.json"),sha256=digest)
        audit = read(checked(ref))
        require(audit["held_human_outcomes_read"] is False,"A held reanalysis is out of scope")
        waves[str(wave)] = ref
        for row in audit["results"]:
            if row["task"]!="3class":
                continue
            fit = read(checked(row["measurement"]))
            review = read(checked(row["independent_review"]))
            require(fit["actual_output_head_sha256"]==HEAD and fit["context"]=="source_0"
                    and fit["trial_index"]==row["trial"] and review["status"]=="verified"
                    and not fit["held_human_outcomes_read"] and not review["held_human_outcomes_read"],
                    "Foreign model or comparison context")
            constants.append({k:v for k,v in fit["parameters"].items()
                              if k not in (*AXES,"w_minus","effective_w_plus","effective_w_minus")})
            n = fit["ownTRAIN_native_paths"]
            require(n in (0,420) and sum(c["paired_images"] for c in row["cells"])==n,"Archive is incomplete")
            changes, rival_changes, cow_high = 0,0,0
            for cell in row["cells"]:
                label = row["response_states"].index(cell["true_class"])
                require(sum(t["count"] for t in cell["transitions"])==cell["paired_images"],"Invalid transition counts")
                for t in cell["transitions"]:
                    a,b,c = t["reference"],t["candidate"],t["count"]
                    if a==b:
                        continue
                    changes += c
                    rival_changes += c if a<3 and b<3 and a!=label and b!=label else 0
                    if label==0 and cell["noise"]==.92:
                        cow_high += c
            require(changes==sum(c["choice_state_changes"] for c in row["cells"]),"Changed-response recount differs")
            results.append(dict(trial=row["trial"],status=row["status"],parameters={k:fit["parameters"][k] for k in AXES},
                native_image_paths=n,choice_state_changes=changes if n else None,
                unique_wrong_to_other_wrong=rival_changes if n else None,high_noise_cow_changes=cow_high if n else None,
                measurement=row["measurement"],independent_review=row["independent_review"],
                choice_guard_deltas=fit["choice_guard_deltas"],candidate_minus_reference_J=fit.get("candidate_minus_reference_J")))
    require(len(results)==6 and {r["trial"] for r in results}==set(range(1,7))
            and all(c==constants[0] for c in constants),"Fixed-axis provenance differs")
    return save_new(output,dict(schema=SCHEMA,status="protected_t11_intrinsic_archive_reconciled",
        source=bind(__file__),proposal_registration=registration,paired_waves=waves,published_seal=published,
        fixed_head_sha256=HEAD,results=results,previously_published_held_disposition=seal["branch_disposition"],
        previously_published_held_trial6_relative_J_increase=seal["K3"]["held_relative_J_increase"],
        interpretation="Six previously measured joint points, of which three had paired ownTRAIN image paths. "
                       "No direction among these points supports repeating the closed proposal. This finite "
                       "archive does not identify one-coordinate effects or unmeasured behavior.",
        new_native_paths=0,held_outcomes_read=False,recorded_at=now()))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    print(summarize(args.output))
