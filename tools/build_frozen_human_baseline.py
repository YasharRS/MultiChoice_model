"""Prepare two private full-noisy frozen-SNN/full-Wang runs; never submit."""
from __future__ import annotations
import argparse,ast,base64,hashlib,io,json,sys,zipfile,zlib
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha,BASE_RUN
from behavioral.pilot.diagnostics import frozen_inputs
from behavioral.pilot.protocol import contrast
from behavioral.research.native_plan import full_noisy_plan
from tools.build_human_pilot import source_bundle,notebook_code,isolated_import_check
from tools.build_wang_jobs import PACKAGES,REFERENCE_SHA256
from tools.prepare_t4_vision_retry import GPU_IMAGE


def build(run_id,selection_root,human_root):
    selection_root,human_root=Path(selection_root),Path(human_root)
    prepared=ROOT/'dist/kaggle_parallel_vision'/run_id
    if prepared.exists():raise FileExistsError(prepared)
    prepared.mkdir(parents=True);run_root=ROOT.parent/'work/kaggle_parallel_vision'/run_id
    jobs=[];sources={};locks={};boot,execute=notebook_code()
    for k,account,profile in ((3,'yasharrs','yasharrs'),(4,'yasharrshahir','personal')):
        task=f'{k}class';selection_path=selection_root/task/'refined/comparison.json';selection=read(selection_path)
        if selection.get('status')!='complete' or selection.get('calibration_status')!='converged' or not selection['nominees']:
            raise ValueError('Need a converged, provenance-bound prior input nomination')
        data,model,frozen=frozen_inputs(ROOT.parent/'work/kaggle_bridge_comparison'/BASE_RUN,task)
        if selection['binding']['cohort_sha256']!=sha(human_root/'cohort.json') or selection['binding']['trials_sha256']!=sha(human_root/'trials.csv'):
            raise ValueError('Human input selection provenance changed')
        setting=selection['nominees'][0]['setting'];plan=full_noisy_plan(None,data,task,selected=[setting])
        key='regional_sum' if model.representation=='regional_sum' else 'global_sum'
        train=model.transform(data['arrays'][key]['train_clean'])
        bound=float(contrast(train,setting['contrast']).max()*model.gain_hz(setting['gain'])*.0001)
        if bound>1:raise ValueError('Sensory Poisson probability outside valid domain')
        raw,source=source_bundle(k)
        with zipfile.ZipFile(io.BytesIO(raw)) as a:files={name:a.read(name) for name in a.namelist() if name!='source_manifest.json'}
        for name in ('behavioral/research/__init__.py','behavioral/research/native_plan.py'):files[name]=(ROOT/name).read_bytes()
        source.update(files={name:hashlib.sha256(value).hexdigest() for name,value in sorted(files.items())})
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as a:
            for name,value in sorted(files.items()):a.writestr(name,value)
            a.writestr('source_manifest.json',json.dumps(source,sort_keys=True))
        raw=buffer.getvalue();bundle=prepared/f'source_K{k}.zip';bundle.write_bytes(raw);sources[str(k)]=source
        isolated_import_check(raw,prepared/f'isolated_import_K{k}')
        name=f'frozen-noisy-{k}c';folder=prepared/name;folder.mkdir();slug=f'{account}/{name}-{run_id}'
        lock=dict(selection_sha256=sha(selection_path),setting=setting,readout_nomination_hz=selection['nominees'][0]['threshold_hz'],
            snn_checkpoint_sha256=frozen['checkpoint_sha256'],connector_sha256=frozen['model_source']['sha256'],
            source_bank_sha256=selection['binding']['bank_sha256'],independent_final_test=False)
        locks[task]=lock
        job=dict(job=name,n_choices=k,account=account,profile=profile,tasks=[task],profiles=['v31_reference'],run_id=run_id,round_id=run_id,
            stage='research_frozen_full',comparison_stage='frozen_full_noisy',human_pilot=True,pilot_stage='frozen_full_noisy',
            directory=str(folder.resolve()),kernel_slug=slug,expected_version_number=1,expected_input_versions={},
            expected_checkpoint_sha256={task:frozen['checkpoint_sha256']},regional_source=frozen['regional_source'],model_source=frozen['model_source'],
            bundle_path=str(bundle.resolve()),bundle_sha256=sha(bundle),original_reference_sha256=REFERENCE_SHA256,seed=1729,packages=PACKAGES,
            wall_seconds=3600,round_account_budget_seconds=14400,prior_gpu_wall_seconds=0,prior_gpu_attempts=[],
            gpu_required=True,requested_machine_shape='NvidiaTeslaP100',scientific_preflight=dict(eligible=True),
            cohort_sha256=sha(human_root/'cohort.json'),selection_sha256=sha(selection_path),input_lock=lock,
            plan_builder_sha256=sha(ROOT/'behavioral/research/native_plan.py'),native_plan=plan,
            clean_train_probability_bounds={setting['id']:bound},operation='connected_full_noisy',family='original_weights_full_Wang',
            snn_training=False,human_data_uploaded=False)
        compressed=base64.b64encode(zlib.compress(json.dumps(job).encode(),9)).decode()
        header='import json,zlib,base64\nJOB=json.loads(zlib.decompress(base64.b64decode('+repr(compressed)+')))\nBUNDLE_BASE64='+repr(base64.b64encode(raw).decode())+'\n'
        nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(f'# Original frozen SNN → full {k}-choice Wang\nAll noisy TEST images, reference preprocessing; no SNN training or raw human rows. One native path/image; exploratory internal human fitting follows locally.'),
            nbformat.v4.new_code_cell(header+boot),nbformat.v4.new_code_cell(execute)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
        for cell in nb.cells:
            if cell.cell_type=='code':ast.parse(cell.source)
        path=folder/'frozen_full_noisy.ipynb';nbformat.write(nb,path)
        if path.stat().st_size>=950000:raise ValueError('Notebook exceeds source cap')
        job['notebook_sha256']=sha(path)
        write(folder/'job-spec.json',job)
        write(folder/'kernel-metadata.json',dict(id=slug,title=slug.split('/')[1],code_file=path.name,language='python',kernel_type='notebook',is_private=True,
            enable_gpu=True,enable_tpu=False,enable_internet=True,dataset_sources=[],competition_sources=[],
            kernel_sources=[frozen['regional_source']['ref']+'/1',frozen['model_source']['ref']+'/1'],machine_shape='NvidiaTeslaP100',
            docker_image=GPU_IMAGE,docker_image_pinning_type='original'))
        jobs.append(job)
    manifest=prepared/'jobs_manifest.json'
    write(manifest,dict(schema='parallel_vision_jobs_v1',stage='research_frozen_full',run_id=run_id,round_id=run_id,jobs=jobs,source_manifests=sources,
        human_outcomes_uploaded=False,base_run=BASE_RUN))
    write(run_root/'input_locks.json',dict(schema='frozen_full_noisy_input_locks_v1',locks=locks,human_root=str(human_root.resolve()),
        human_cohort_sha256=sha(human_root/'cohort.json'),human_trials_sha256=sha(human_root/'trials.csv')))
    return dict(jobs=str(manifest.resolve()),state=str((run_root/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);p.add_argument('--selection-root',type=Path,required=True);p.add_argument('--human-root',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.run_id,a.selection_root,a.human_root),indent=2))
