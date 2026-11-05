"""Deny a single-case or foreign-profile upload before any network operation."""
from copy import deepcopy
import pytest
from tools.upload_incumbent_repeat_compare_sources import validate_repeat_owners


def jobs():
    return [dict(incumbent_repeat_compare_v34=True, incumbent_repeat_v34=False,
        tasks=['4class'], snn_training=False, human_data_uploaded=False,
        connector_weights_changed=False, coupling_fitting=False, recurrent_fitting=False,
        account=account, profile=profile,
        incumbent_repeat_compare_design=dict(static_design=dict(repeat=repeat)),
        native_plan=dict(frozen_precision_conditions=[1.,1.5], batches=[None]*80,
            coverage=dict(native_data_paths=1440)))
        for repeat,account,profile in ((1,'yasharrshahir','personal'),(2,'yshahir','yshahir'))]


def test_exact_two_case_accounts_pass_without_network():
    validate_repeat_owners(jobs())


@pytest.mark.parametrize('change', ['profile','case','coverage','legacy','repeat'])
def test_foreign_or_incomplete_scope_fails_before_upload(change):
    values=deepcopy(jobs()); value=values[0]
    if change=='profile': value['profile']='default'
    elif change=='case': value['native_plan']['frozen_precision_conditions']=[1.,2.5]
    elif change=='coverage': value['native_plan']['coverage']['native_data_paths']=720
    elif change=='legacy': value['incumbent_repeat_v34']=True
    else: value['incumbent_repeat_compare_design']['static_design']['repeat']=0
    with pytest.raises(ValueError): validate_repeat_owners(values)
