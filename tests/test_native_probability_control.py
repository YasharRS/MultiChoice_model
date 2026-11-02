import numpy as np
from behavioral.research.native_probability_control import soften, fit_control


def test_softening_never_fills_a_native_timeout_or_tie():
    q = np.array([[1., 0, 0, 0, 0], [0., 0, 0, 0, 1.], [.2, .3, 0, .5, 0]])
    p = soften(q, .7, 3)
    np.testing.assert_equal(p[:, 3:], q[:, 3:])
    np.testing.assert_allclose(p.sum(1), 1.)
    np.testing.assert_equal(p[1], q[1])
    np.testing.assert_allclose(soften(q[:, [2, 0, 1, 3, 4]], .7, 3), p[:, [2, 0, 1, 3, 4]])


def test_closed_form_control_is_optimal_on_all_images_including_missing_native_choices():
    q = np.array([[1., 0, 0, 0, 0], [0, 1., 0, 0, 0], [0, 0, 0, 0, 1.]])
    counts = np.array([[.2, .1, .1], [.1, .2, .1], [.1, .05, .05]])
    fitted = fit_control(q, counts, 3); mass = counts.sum(1); c = np.pad(counts, ((0, 0), (0, 2)))
    def loss(x):
        p = soften(q, x, 3)
        return (np.sum(mass[:, None]*p*p)-2*np.sum(c*p)+mass.sum())/mass.sum()
    assert all(loss(x) >= fitted['fitted_Brier']-1e-12 for x in np.linspace(0, 1, 201))
    assert fitted['no_native_omissions_filled'] and not fitted['actual_Wang_fitted']
