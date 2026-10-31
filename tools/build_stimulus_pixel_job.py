"""Prepare one private CPU input audit; no submission or credential changes."""
from pathlib import Path
import argparse,ast,hashlib,json,sys
import nbformat
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from behavioral.pilot.common import read,write,sha
from tools.build_wang_intrinsic_jobs import previous_costs


def build(round_id):
    used,attempts=previous_costs(round_id,'yshahir')
    if used+900>14400:raise ValueError('Do not renew the existing account phase cap')
    run=round_id+'-stimulus-pixels';prepared=ROOT/'dist/kaggle_parallel_vision'/run;work=ROOT.parent/'work/kaggle_parallel_vision'/run
    if prepared.exists() or work.exists():raise FileExistsError('Never overwrite an audit attempt')
    name='stimulus-pixel-audit';folder=prepared/name;folder.mkdir(parents=True);code=(ROOT/'tools/stimulus_pixel_worker.py').read_text()
    job=dict(job=name,account='yshahir',profile='yshahir',run_id=run,round_id=round_id,tasks=['3class','4class'],
        profiles=['fixed_input_pixels'],operation='audit',stage='research_stimulus_audit',family='CPU verification of all1260 frozen noisy stimulus pixels',
        kernel_slug='yshahir/stimulus-pixels-'+round_id,directory=str(folder.resolve()),wall_seconds=900,
        prior_gpu_wall_seconds=used,prior_gpu_attempts=attempts,round_account_budget_seconds=14400,
        gpu_required=False,expected_version_number=1,expected_input_versions={'eth-animal':dict(owner='yasharrs',version=32)},
        source_sha256=hashlib.sha256(code.encode()).hexdigest(),human_data_uploaded=False,snn_training=False,neural_simulation=False)
    body='JOB='+repr(job)+'\n'+code+'\nrun(Path("/kaggle/input"),Path("/kaggle/working/stimulus_audit"),JOB)\n';ast.parse(body)
    notebook=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell('# Exact frozen stimulus fingerprints\nCPU only. All noisy three- and four-class model inputs, expected eth-animalv32. Hash original bytes and decoded grayscale pixels. No human responses or session images are uploaded. No neural simulation or training.'),
        nbformat.v4.new_code_cell(body)],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    path=folder/'stimulus_pixel_audit.ipynb';nbformat.write(notebook,path);job['notebook_sha256']=sha(path)
    write(folder/'kernel-metadata.json',dict(id=job['kernel_slug'],title=job['kernel_slug'].split('/')[-1],code_file=path.name,
        language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,dataset_sources=['yasharrs/eth-animal'],competition_sources=[],kernel_sources=[]))
    write(folder/'job-spec.json',job);destination=prepared/'jobs_manifest.json'
    write(destination,dict(schema='parallel_vision_jobs_v1',stage='research_stimulus_audit',run_id=run,round_id=round_id,jobs=[job],human_outcomes_uploaded=False))
    return dict(jobs=str(destination.resolve()),state=str((work/'deployment.json').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--round-id',required=True);a=p.parse_args();print(json.dumps(build(a.round_id)))
