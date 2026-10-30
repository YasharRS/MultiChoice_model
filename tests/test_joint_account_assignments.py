"""Changing the work queue must keep isolated identity and budget ownership."""
import pytest
from tools.build_robust_wang_jobs import account_assignments


def test_existing_two_account_default_is_preserved():
    assert account_assignments()==[(3,'yasharrs','yasharrs'),(4,'yasharrshahir','personal')]


def test_third_account_can_run_the_other_task_without_changing_shared_credentials():
    assert account_assignments({'3class':'yasharrs','4class':'yshahir'})==[(3,'yasharrs','yasharrs'),(4,'yshahir','yshahir')]
    assert account_assignments({'3class':'yasharrshahir','4class':'thisisyrs'})==[(3,'yasharrshahir','personal'),(4,'thisisyrs','thisisyrs')]


@pytest.mark.parametrize('accounts',[{'3class':'yshahir'}, {'3class':'personal','4class':'yshahir'},
    {'3class':'yshahir','4class':'yshahir'}, {'3class':'yasharrs','4class':'yshahir','other':'thisisyrs'}])
def test_incomplete_unknown_or_unreserved_shared_account_assignments_are_rejected(accounts):
    with pytest.raises(ValueError):account_assignments(accounts)
