"""Standalone queued code owners survive GC without double background input."""
import gc
import weakref
import numpy as np
import pytest
from decision.config import WangConfig
from decision.background_variance import build_background_variance_network


@pytest.mark.parametrize('k',[3,4])
def test_background_connections_are_constructed_once_without_retired_queues(k):
    model=build_background_variance_network(WangConfig(k,batch_size=2,duration_ms=.1))
    refs=[weakref.ref(x) for x in model.retired_connections]
    assert len(refs)==0
    gc.collect()
    assert all(x() is not None for x in refs)
    assert all(x() not in model.network.objects and x() not in model.network.sorted_objects for x in refs)
    import brian2 as br
    active=[x for x in model.network.objects if isinstance(x,br.Synapses) and x.source.name in
            (model.objects['background_e'].name,model.objects['background_i'].name)]
    assert set(active)=={model.objects['background_e_connection'],model.objects['background_i_connection']}


def test_standalone_generates_all_connect_code_with_live_owners(tmp_path):
    import brian2 as br
    cfg=WangConfig(3,batch_size=2,duration_ms=.1)
    model=build_background_variance_network(cfg,backend='cpp_standalone',
        stimulus_rates_hz=np.zeros(3),build_directory=tmp_path/'cpp')
    refs=[weakref.ref(x) for x in model.retired_connections]
    model.run();gc.collect()
    # The same owner access that failed inside Brian2CUDA must be valid for
    # every queued object, including excluded original external connections.
    for obj in br.get_device().code_objects.values():
        owner=obj.owner
        if hasattr(owner,'_N'):
            assert owner._N>=0
    assert all(x() is not None and x() not in model.network.objects for x in refs)
    br.device.build(directory=str(tmp_path/'cpp'),compile=False,run=False)
    assert (tmp_path/'cpp'/'main.cpp').exists()
    br.device.reinit()
