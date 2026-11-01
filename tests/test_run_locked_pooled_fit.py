import pytest
from tools.run_locked_pooled_fit import allowances_for


def test_all_folds_and_both_maps_fit_inside_actual_carried_budget():
    a=allowances_for('3class',267.338665099949)
    b=allowances_for('4class',299.066532700017)
    assert a['reserved']==240 and b['reserved']==270
    assert a['reserved']<267.338665099949 and b['reserved']<299.066532700017
    for task,value in [('3class',239.99),('4class',269.99)]:
        with pytest.raises(ValueError,match='retained'):allowances_for(task,value)
