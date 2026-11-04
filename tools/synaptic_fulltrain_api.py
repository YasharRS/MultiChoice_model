"""Standard-library-only bindings for the complementary K3 confirmation."""
from pathlib import Path
from tools.nmda_charge_image_api import read,sha,bind
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'work/pooled_human_fit_20261104_v30'
DESIGN=ROOT/'research/SENSORY_PRECISION_FULL_TRAIN_20261104_v30.json'
PILOT=ROOT/'research/NATIVE_IMAGE_RESULT_REVIEW_20261104_v30.json'
PARENT=ROOT/'dist/kaggle_parallel_vision/goal30-native-images-20261104t111745z/jobs_manifest.json'


def collector_source():
    source=(ROOT/'tools/collect_synaptic_images.py').read_bytes()
    replacements=[(b'from tools.build_recurrence_image_jobs import bind,read,sha,DESIGN',
                   b'from tools.synaptic_fulltrain_api import bind,read,sha,DESIGN'),
        (b"len(manifest['jobs'])==4,'All four registered sensory-precision initial measurements required'",
         b"len(manifest['jobs'])==3,'All three registered complementary K3 shards required'"),
        (b"schema='verified_sensory_precision_initial_image_R3_v30'",
         b"schema='verified_sensory_precision_complementary_K3_image_R3_v30'")]
    for old,new in replacements:
        if source.count(old)!=1:raise ValueError('Preserved full native collector source changed')
        source=source.replace(old,new)
    return source
