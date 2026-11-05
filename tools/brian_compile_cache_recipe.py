"""Prepare, but never activate, a strict future Brian2CUDA compiler-cache recipe.

No compiler, preference file, environment, running notebook or numerical source
is modified here. A future pilot must preserve all original physical gates and
measure real cold/warm performance before any deployment decision.
"""
from pathlib import PurePosixPath,Path
import argparse,json,re,shlex


def posix_path(value):
    path=PurePosixPath(value)
    if (not path.is_absolute() or '..' in path.parts
            or not re.fullmatch(r'/[A-Za-z0-9_./+\-]+',value)):
        raise ValueError('Explicit shell-safe absolute Linux paths required')
    return str(path)


def recipe(ccache,nvcc,cxx,cache_dir,config_path,extra_compiler_files=()):
    ccache,nvcc,cxx,cache_dir,config_path=map(posix_path,(ccache,nvcc,cxx,cache_dir,config_path))
    extra=[cxx,*map(posix_path,extra_compiler_files)]
    # Override only executable wrappers, not any original NVCC/C++/link flags.
    # Passing a ccache wrapper as NVCC -ccbin would be wrong: preserve real CXX.
    nvcc_command=f'{ccache} {nvcc} -ccbin {cxx}'
    cxx_command=f'{ccache} {cxx}'
    make='make '+shlex.quote('NVCC='+nvcc_command)+' '+shlex.quote('CXX='+cxx_command)
    config='\n'.join(['compiler_check = content','sloppiness =','ignore_options =',
        'ignore_headers_in_manifest =','hash_dir = true','hard_link = false','file_clone = false',
        'compression = true','max_size = 512MiB','extra_files_to_hash = '+':'.join(dict.fromkeys(extra))])+'\n'
    preferences='devices.cpp_standalone.make_cmd_unix = '+repr(make)+'\n'
    return dict(schema='undeployed_strict_Brian_compiler_cache_recipe_v1',status='recipe_only_not_activated',
        make_command=make,brian_preference_text=preferences,ccache_config_text=config,
        environment={'CCACHE_DIR':cache_dir,'CCACHE_CONFIGPATH':config_path},
        original_compile_link_precision_or_model_flags_changed=False,
        required_future_checks=['Pin and SHA-verify Linux ccache tool and restore only hash-verified private cache payloads.',
          'Discover and hash actual host/NVCC/internal CUDA toolchain files; preserve original make/compiler options.',
          'Confirm both CUDA and CPU subprocesses read the declared build preference; no global/shared credentials changed.',
          'Retain CPU-CUDA, old-input anchor, parameter readback, two-device isolation and serial/parallel spike equality gates.',
          'Compare actual cold versus restored-cache timing and hit counters including transfer/preservation overhead.',
          'Bound cache size and forecast local/archive quota; preserve unique scientific payloads.',
          'No hit or unavailable tool means ordinary compilation, never weaker validation or CPU simulation fallback.'],
        no_new_native_jobs=True,no_human_fit_or_held_outcomes=True,goal_complete=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('ccache','nvcc','cxx','cache-dir','config-path','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--extra-compiler-file',action='append',default=[]);a=p.parse_args()
    out=Path(a.output)
    if out.exists():raise FileExistsError('Preserve every prospective recipe')
    value=recipe(a.ccache,a.nvcc,a.cxx,a.cache_dir,a.config_path,a.extra_compiler_file)
    out.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=value['status'],environment_not_modified=True)))
