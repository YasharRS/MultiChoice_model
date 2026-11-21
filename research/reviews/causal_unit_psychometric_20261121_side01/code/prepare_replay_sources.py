"""Copy immutable replay inputs into this experiment alone; no learned weights."""
import shutil
import numpy as np
from run_unit_selection import HERE,OUT,SOURCE,archive,pin,write


def main():
    provenance=[]
    for task in ('3class','4class'):
        dest=OUT/'source_reference'/task;dest.mkdir(parents=True,exist_ok=True)
        base=SOURCE/'source_reference'/task
        for name in ('conv3_first_bin.npz','prefix_candidate_cache.npz','pooled_human_targets.npz'):
            shutil.copy2(base/name,dest/name);provenance.append(dict(task=task,source=pin(base/name),saved_relative=str((dest/name).relative_to(OUT))))
        previous=archive(SOURCE/'pooled_candidate_packet'/task/'selected_weights.npz')
        ids={f'{name}_neuron_ids_0':previous[f'{name}_neuron_ids_0'] for name in previous['classes']}
        np.savez_compressed(dest/'previous_unit_pool_ids.npz',classes=previous['classes'],all_neuron_coefficients_one=np.array(True),**ids)
        ref=archive(base/'previous_comparison_arrays.npz')
        np.savez_compressed(dest/'fit_reference.npz',classes=ref['classes'],labels=ref['labels'],noise=ref['noise'],source_id=ref['source_id'])
    write(OUT/'source_provenance.json',dict(source_delivery=pin(SOURCE/'delivery_manifest.json'),sources=provenance,
        raw_human_CSV_not_copied=True,no_learned_neuron_weight_arrays_needed=True,parent_files_or_jobs_modified=False))


if __name__=='__main__':main()
