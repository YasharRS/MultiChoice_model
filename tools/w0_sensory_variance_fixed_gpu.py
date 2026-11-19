"""Fresh immutable technical repair of the exact registered W0 variance pair."""
from pathlib import Path
from tools import w0_sensory_variance_gpu as previous
from tools import w0_sensory_variance_contract as native
from tools import w0_sensory_variance_admission as admission

HERE=Path(__file__).resolve().parent
EXTRA_FILES=('w0_sensory_variance_runtime_fix.py','w0_sensory_variance_admission.py',
             'w0_sensory_variance_fixed_hosted_entry.py')


def context(prepared_path,next_path,registration_path,support):
    ctx=previous.context(prepared_path,next_path,registration_path,support)
    study=ctx['history_document']
    previous.require(study['technical_retry'] is True and study['unchanged_scientific_request'] is True,
        'Only a cause-verified technical repair of the original scientific point is eligible')
    cause=previous.checked(study['technical_failure_review'])
    previous.require(cause['status']=='passed' and cause['W0_candidate_DATA_batches']==0
        and cause['all282published_files_rehashed'], 'Preserve the failed run before correction')
    return ctx


def prepare_function():
    parent,source=previous.prepare_function()
    old='from tools.w0_sensory_variance_hosted_entry import run\\n'
    new='from tools.w0_sensory_variance_fixed_hosted_entry import run\\n'
    previous.require(source.count(old)==1,'Original hosted dispatcher boundary changed')
    source=source.replace(old,new)
    old='"-sensory-var-"';new='"-sensory-varfix-"'
    previous.require(source.count(old)==1,'Fresh immutable notebook namespace required')
    source=source.replace(old,new)
    marker='    numerical = physics_hashes(overlays)'
    addition=('    for name in EXTRA_FILES:\n'
        '        overlays["tools/"+name]=(HERE/name).read_bytes()\n'
        '    overlays["tools/final_wang_kaggle_gpu.py"]=admission.worker_overlay(overlays["tools/final_wang_kaggle_gpu.py"].decode()).encode()\n')
    previous.require(source.count(marker)==1,'Original numerical-source binding boundary changed')
    source=source.replace(marker,addition+marker)
    source=source.replace('schema="W0_sensory_variance_local_preparation_v1"',
        'schema="W0_sensory_variance_fixed_local_preparation_v1"')
    namespace=dict(parent.__globals__,__file__=__file__,context=context,
        EXTRA_FILES=EXTRA_FILES,admission=admission)
    exec(compile(source,__file__+':scoped_admission_repair','exec'),namespace)
    return namespace['prepare'],source


def prepare(*args,**kwargs):return prepare_function()[0](*args,**kwargs)


def check_package(sealed,uploaded,archive):
    result=previous.check_package(sealed,uploaded,archive)
    for name in EXTRA_FILES:
        previous.require(uploaded['tools/'+name]==(HERE/name).read_bytes(),
            'Scoped repaired executor differs from bound source: '+name)
    worker=uploaded['tools/final_wang_kaggle_gpu.py'].decode()
    previous.require(worker.count(admission.NEW_GUARD)==1 and admission.OLD_GUARD not in worker,
        'The exact registered worker admission repair is missing')
    return result


def collector_function():
    parent,source=previous.collector_function()
    namespace=dict(parent.__globals__,__file__=__file__,_check_collected_package=check_package)
    exec(compile(source,__file__+':unchanged_full_raw_collector','exec'),namespace)
    return namespace['collect'],source


def collect(*args):return collector_function()[0](*args)
