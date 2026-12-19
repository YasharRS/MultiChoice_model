"""Check the Python packages actually loaded before replay."""
import importlib
import importlib.metadata as metadata
import os
from pathlib import Path
import platform
import sys

def check():
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ.setdefault(key,'1')
    problems = []
    if not __debug__ or platform.python_version() != '3.12.14':
        problems.append('Use CPython 3.12.14 without optimization')
    lock = Path(__file__).with_name('requirements.lock')
    versions = dict(line.split('==') for line in lock.read_text().splitlines() if line and not line.startswith('#'))
    pinned = {canonicalize_name(name):v for name,v in versions.items()}
    for name, wanted in versions.items():
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            problems.append(f'Missing {name}')
            continue
        if dist.version != wanted:
            problems.append(f'{name} expected {wanted}, found {dist.version}')
        for dep in map(Requirement, dist.requires or []):
            if dep.marker and not dep.marker.evaluate():
                continue
            version = pinned.get(canonicalize_name(dep.name))
            if not version or not dep.specifier.contains(version):
                problems.append(f'{name} requires {dep}')
    for name in ('numpy','pandas','scipy','statsmodels','matplotlib','patsy','reportlab','pypdf','pillow','formulaic'):
        module = importlib.import_module('PIL' if name=='pillow' else name)
        if module.__version__ != versions[name]:
            problems.append(f'{name} loaded {module.__version__}, expected {versions[name]}')
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        if os.environ[key] != '1':
            problems.append(f'Set {key}=1')
    if problems:
        raise SystemExit('\n'.join(problems))
    print('Verified',len(versions),'pinned packages and CPython',platform.python_version())

if __name__ == '__main__':
    check()
