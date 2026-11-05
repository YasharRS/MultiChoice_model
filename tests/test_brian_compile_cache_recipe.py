import ast,shlex
import pytest
from tools.brian_compile_cache_recipe import recipe,posix_path


def test_recipe_changes_only_compiler_executables_without_shell_or_model_flags():
    r=recipe('/opt/ccache','/usr/local/cuda/bin/nvcc','/usr/bin/g++','/kaggle/temp/cache','/kaggle/temp/cache.conf',
        ['/usr/local/cuda/bin/ptxas'])
    tokens=shlex.split(r['make_command'])
    assert tokens==['make','NVCC=/opt/ccache /usr/local/cuda/bin/nvcc -ccbin /usr/bin/g++','CXX=/opt/ccache /usr/bin/g++']
    assert ast.literal_eval(r['brian_preference_text'].split(' = ',1)[1])==r['make_command']
    assert 'sloppiness =\n' in r['ccache_config_text'] and 'compiler_check = content' in r['ccache_config_text']
    assert 'hash_dir = true' in r['ccache_config_text']
    assert not r['original_compile_link_precision_or_model_flags_changed']
    assert r['status']=='recipe_only_not_activated'


@pytest.mark.parametrize('path',['relative','/tmp/../escape','/tmp/tool name','/tmp/$(id)','/tmp/x;touch','/tmp/x:other'])
def test_unsafe_or_ambiguous_compiler_paths_are_rejected(path):
    with pytest.raises(ValueError,match='shell-safe'):posix_path(path)
