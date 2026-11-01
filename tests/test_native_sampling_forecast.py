import numpy as np
from tools.forecast_native_choice_sampling import forecast


def test_deterministic_human_choices_have_no_sampling_floor():
    cubes=[np.tile([[1.,0.]],(5,5,1)),np.tile([[0.,1.]],(5,5,1))]
    result=forecast(cubes,[2,2],1)
    np.testing.assert_array_equal(result['jsd'],0.)
    np.testing.assert_array_equal(result['accuracy_mae'],0.)


def test_more_actual_repeat_assumptions_reduce_ideal_sampling_error():
    cubes=[np.full((5,5,2),.5),np.full((5,5,2),.5)]
    one=forecast(cubes,[4,4],1);ten=forecast(cubes,[4,4],10)
    assert one['jsd'].mean()>ten['jsd'].mean()>0
