"""Offline regression checks of the active two-stage release."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def test_active():
    index = json.loads((HERE.parent / 'current.json').read_text())
    assert (HERE.parent / index['index']).resolve() == HERE / 'current.json'
    subprocess.run([sys.executable, str(HERE/'replay.py')], check=True)


def test_choice_and_confidence():
    for task, valid, hits in [('3class', 4072, 5221), ('4class', 5495, 6987)]:
        p = json.loads((HERE/task/'protocol.json').read_text())
        k = int(task[0])
        with np.load(HERE/task/'expected.npz') as z:
            rep = z['repeat' if k == 3 else 'repeat_ids']
            seeds = z['seed' if k == 3 else 'actual_seeds']
            base = 1750000000 if k == 3 else 1850000000
            image = z['image_indices_0']
            np.testing.assert_array_equal(rep*180*k+image, np.arange(1800*k))
            np.testing.assert_array_equal(seeds, base+100003*rep+101*((image+40)//128))
            assert len(np.unique(seeds)) == 10*(k+2)
            assert (z['choice'] >= 0).sum() == hits
            assert z['confidence_valid_C1'].sum() == valid
            assert z['cell_confidence_defined_count'].sum() == valid
            assert np.isfinite(z['confidence_fixed50'][z['confidence_valid_C1']]).all()
            assert not np.any(z['pre_stimulus_crossing'])
            assert p['reader']['gate_ms'] == (114.7 if k == 3 else 50.)
            assert p['confidence_mapping']['kind'] == 'sigmoid'
            assert p['confidence_window_ms'] == 50.
