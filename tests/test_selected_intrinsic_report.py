"""Missing decisions never acquire fake behavioral reports or inflated accuracy."""
import numpy as np
from behavioral.pilot.observation import make_native
from behavioral.research.selected_report import descriptive,prediction_arrays,rank_relation


def fixture():
    native=[];human=[]
    for noise in (.68,.74,.8,.86,.92):
        for label in range(3):
            for image in range(2):
                source=f'{label}-{image}';missing=image==0
                native.append(dict(source_id=source,noise_level=noise,label=label,choice=-1 if missing else label,
                    tie=False,timeout=missing,L_s=None if missing else .3+label*.05,gap_hz=None if missing else 2+label))
                for subject in range(20):
                    human.append(dict(source_id=source,noise_level=noise,true_label_vision=label,choice_vision=label,correct=True,
                        subject_id=str(subject),decision_time_s=.5,reaction_time_s=.8,confidence_0_100=60.))
    calibration=dict(theta=[np.log(.8),.2,np.log(.2),.2,-1.,1.,.2],confidence=dict(kind='parametric'))
    return human,make_native(native,3),calibration


def test_missing_paths_reduce_accuracy_and_do_not_get_dt_rt_confidence():
    human,native,calibration=fixture();report,values=descriptive(human,native,calibration)
    assert values['DT'].shape==(15,64) and np.all(values['RT']>=values['DT']) and np.all((values['C']>=0)&(values['C']<=100))
    for row in report['images']:
        if row['source_id'].endswith('-0'):
            assert row['model']['DT'] is None and row['model']['RT'] is None and row['model']['C'] is None
            assert row['model']['accuracy']==0
    assert all(r['model']['accuracy']==.5 and r['model']['unique_fraction']==.5 for r in report['conditions'])
    assert report['sobol_points_are_not_neural_repeats']


def test_histogram_mapping_preserves_units_and_near_constant_has_no_image_rank():
    human,native,calibration=fixture();calibration['confidence']=dict(kind='histogram',x=[0.,100.],y=[30.,90.])
    prediction=prediction_arrays(native,calibration)
    np.testing.assert_allclose(prediction['C'][0],31.2)
    assert rank_relation([1.,1.+1e-15,1.],[4.,5.,6.])['rho'] is None
