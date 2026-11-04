"""Stdlib bindings for a locked K3 log-gain/constant-mean native confirmation."""
from pathlib import Path
from tools.nmda_charge_image_api import read,sha,bind
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'work/pooled_human_fit_20261104_v30'
DESIGN=ROOT/'research/LOG_GAIN_NATIVE_CONFIRMATION_20261104_v30.json'
PARENT=ROOT/'dist/kaggle_parallel_vision/goal30-population-gain-20261104t141500z/jobs_manifest.json'
