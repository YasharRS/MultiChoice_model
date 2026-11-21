"""Record the local numerical environment and superseded partial search."""
import sys
import platform
from run_unit_selection import OUT,HERE,write,pin
import numpy
import scipy

write(OUT/'environment.json',dict(python=sys.version,platform=platform.platform(),
    numpy=numpy.__version__,scipy=scipy.__version__,
    CPU_threads_per_selection_process=1,maximum_selection_processes=3,
    randomness='Fixed membership search seeds; source sampling uses fixed SHA256-derived image seeds.',
    code=pin(__file__)))
write(OUT/'superseded_search.json',dict(
    v1_three_class='Complete; selected result preserved.',
    v1_four_class='Partial exploratory trajectories preserved in4class/v1_partial_progress.json and4class/v1_partial_start5_progress.json; own v1 workers stopped before completion.',
    final_four_class='Six fixed membership starts with earlier exact shortlisted exchanges; registration_v2.json.',
    objective_changed=False,all_neuron_coefficients_one=True,
    parent_files_or_jobs_modified=False,new_Wang_runs=0))
