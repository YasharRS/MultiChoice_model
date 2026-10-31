"""Prepare public pinned Linux dependencies for DNS-independent Kaggle startup."""
from pathlib import Path
import argparse,json,subprocess,sys,zipfile
from email.parser import BytesParser
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import write,sha
from tools.build_wang_jobs import PACKAGES
from packaging.utils import parse_wheel_filename,canonicalize_name

TARGETS=('3.12','3.13')


def wheel_info(path):
    path=Path(path)
    with zipfile.ZipFile(path) as archive:
        metadata=[n for n in archive.namelist() if len(Path(n).parts)==2 and n.endswith('.dist-info/METADATA')]
        if len(metadata)!=1 or archive.testzip() is not None:raise ValueError('Top-level wheel metadata/CRC invalid: '+path.name)
        info=BytesParser().parsebytes(archive.read(metadata[0]))
    name,version,_,tags=parse_wheel_filename(path.name)
    if canonicalize_name(info['Name'])!=name or str(version)!=info['Version']:raise ValueError('Wheel filename/metadata identity differs')
    return dict(bytes=path.stat().st_size,sha256=sha(path),distribution=info['Name'],version=info['Version'],requires_python=info.get('Requires-Python'),
        interpreters=sorted({tag.interpreter for tag in tags}))


def finalize(output):
    output=Path(output)
    if (output/'manifest.json').exists():raise FileExistsError('Keep verified wheelhouse manifests immutable')
    files={p.name:wheel_info(p) for p in sorted((output/'wheels').glob('*.whl'))}
    for version in TARGETS:
        abi='cp'+version.replace('.','')
        for requirement in PACKAGES:
            package,pinned=requirement.split('==')
            if not any(canonicalize_name(f['distribution'])==canonicalize_name(package) and f['version']==pinned and
                any(t in ('py3',abi) for t in f['interpreters']) for f in files.values()):
                raise ValueError('Missing pinned wheel for '+requirement+' / '+version)
    result=dict(schema='wang_pinned_linux_wheelhouse_v1',status='prepared',packages=PACKAGES,
        targets=[dict(python=v,abi='cp'+v.replace('.',''),platform='manylinux x86_64',download_succeeded=True) for v in TARGETS],files=files,
        source_index='https://pypi.org/simple',contains_human_data=False,contains_credentials=False,
        install='pip --no-index --find-links <wheelhouse>; model/runtime versions stay pinned',code_sha256=sha(__file__))
    write(output/'manifest.json',result);return result


def prepare(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Keep wheelhouse versions immutable')
    output.mkdir(parents=True);wheels=output/'wheels';wheels.mkdir();targets=[]
    # Brian2 2.10.1 requires Python>=3.12; the pinned NumPy release has known
    # wheels for3.12/3.13. Reject other worker runtimes before installation.
    for version in TARGETS:
        abi='cp'+version.replace('.','')
        command=[sys.executable,'-m','pip','download','--disable-pip-version-check','--index-url','https://pypi.org/simple',
            '--only-binary=:all:','--implementation','cp','--abi',abi,'--python-version',version,
            '--platform','manylinux_2_28_x86_64','--platform','manylinux2014_x86_64','--dest',str(wheels),*PACKAGES]
        result=subprocess.run(command,capture_output=True,text=True,timeout=600)
        (output/('download_'+abi+'.log')).write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:raise RuntimeError('Pinned Linux wheel download failed for '+version+'; log retained')
        targets.append(dict(python=version,abi=abi,platform='manylinux x86_64',download_succeeded=True))
        print('WHEELHOUSE '+json.dumps(dict(python=version,status='downloaded')),flush=True)
    return finalize(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--verify-existing',action='store_true');a=parser.parse_args()
    r=finalize(a.output) if a.verify_existing else prepare(a.output)
    print(json.dumps(dict(status=r['status'],files=len(r['files']),bytes=sum(f['bytes'] for f in r['files'].values()))))
