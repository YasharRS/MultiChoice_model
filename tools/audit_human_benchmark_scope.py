"""Human-only sensitivity to locked stimulus-subset scope, never a new pass bar.

Keep the registered full-data benchmark untouched. Reuse its200 split-half
procedure on the fixed source subset for description only; native R1/R10 sample
size is a separate question, already audited by the hypothetical human oracle.
"""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,fingerprint
from behavioral.pilot.cohort import load_rows
from behavioral.research.study import human_ceiling


def audit(lock_path,human_root,registered,output):
    lock_path,human_root,registered,output=map(lambda p:Path(p).resolve(),(lock_path,human_root,registered,output))
    if output.exists():raise FileExistsError('Preserve every benchmark-scope diagnostic')
    lock=read(lock_path);benchmark=read(registered);task=lock['task'];before=sha(registered)
    if (sha(human_root/'cohort.json')!=lock['cohort_sha256'] or sha(human_root/'trials.csv')!=lock['trials_sha256']
            or benchmark['schema']!='pooled_human_benchmark_v1' or benchmark['subjects']!=20 or benchmark['repetitions']!=200):
        raise ValueError('Original cohort and registered benchmark required')
    all_human=load_rows(human_root,task);sources=set(lock['source_ids']);subset=[r for r in all_human if r['source_id'] in sources]
    if len(all_human)!=benchmark['human_trials'] or fingerprint(subset)!=lock['training_rows_sha256']:
        raise ValueError('Registered full or locked subset observation scope changed')
    output.mkdir(parents=True)
    def progress(p):write(output/'progress.json',dict(status='running',task=task,diagnostic_only=True,**p))
    path=output/'raw_subset_split_half.json';value=human_ceiling(subset,int(task[0]),path,repetitions=200,progress=progress)
    if sha(registered)!=before:raise ValueError('Registered benchmark changed during diagnostic')
    result=dict(schema='human_benchmark_scope_diagnostic_v1',status='diagnostic_only',task=task,
        lock=str(lock_path),lock_sha256=sha(lock_path),cohort_sha256=lock['cohort_sha256'],trials_sha256=lock['trials_sha256'],
        registered_benchmark=str(registered),registered_benchmark_sha256=before,registered_full_trials=len(all_human),
        covered_trials=len(subset),covered_sources=len(sources),covered_noisy_images=len(subset)//20,
        registered_full_human95=benchmark['thresholds_95'],diagnostic_subset_human95=value['thresholds_95'],
        registered_norms=benchmark['norms'],diagnostic_subset_norms=value['norms'],
        raw_subset_split_half=str(path),raw_subset_sha256=sha(path),repetitions=200,seed=0,
        registered_thresholds_changed=False,may_be_used_for_model_selection=False,may_replace_acceptance_benchmark=False,
        native_sample_size_matched=False,model_scores_recomputed=False,new_neural_trials=0,new_optimized_fits=0,
        interpretation='Stimulus-scope sensitivity only. Split-half human data have10responses/image; this does not correct one-neural-path pilot bias. CV scores use TRAIN-fold time scales, whereas these descriptive scales use the full fixed human scope.',
        goal_complete=False,code_sha256=sha(__file__))
    write(output/'comparison.json',result);write(output/'progress.json',dict(status='complete',task=task,phase='human_scope_diagnostic',diagnostic_only=True));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('lock','human-root','registered','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=audit(a.lock,a.human_root,a.registered,a.output)
    print(json.dumps({k:r[k] for k in ('status','task','registered_full_human95','diagnostic_subset_human95','registered_thresholds_changed')}))
