"""CPU-only fingerprints of the frozen noisy Vision inputs; no human records."""
from pathlib import Path
import hashlib,json,time
from PIL import Image

CLASSES={'3class':('cow','dog','horse'),'4class':('car','cow','cup','pear')}


def fingerprint_file(path):
    path=Path(path)
    with Image.open(path) as image:
        mode=image.mode;size=list(image.size);gray=image.convert('L');pixels=gray.tobytes()
    return dict(bytes=path.stat().st_size,raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        decoded_gray_sha256=hashlib.sha256(pixels).hexdigest(),decoded_shape=[size[1],size[0]],source_mode=mode)


def run(inputs,output,job):
    inputs,output=map(Path,(inputs,output));output.mkdir(parents=True,exist_ok=False);started=time.monotonic();rows=[]
    result=dict(schema='frozen_noisy_stimulus_pixel_manifest_v1',status='running',rows=rows,human_data_uploaded=False,
                snn_training=False,neural_simulation=False,gpu_requested=False,job=job)
    def save(name,value):(output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    try:
        for task,ending,expected in [('3class','3-class_sim/3-class_sim/test_noisy',540),('4class','4-class/4-class/test_noisy',720)]:
            roots=[p for p in inputs.rglob('test_noisy') if p.as_posix().endswith(ending)]
            if len(roots)!=1:raise ValueError('Exactly one explicit frozen source for '+task+' required')
            files=sorted(p for p in roots[0].rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'))
            if len(files)!=expected or {p.parent.name for p in files}!=set(CLASSES[task]):raise ValueError('Full noisy task/class coverage differs')
            for path in files:
                if time.monotonic()-started>job['wall_seconds']-300:raise TimeoutError('Preserve partial hashes; do not infer complete coverage')
                record=dict(task=task,relative_path=path.relative_to(roots[0]).as_posix(),file_name=path.name,**fingerprint_file(path));rows.append(record)
                if len(rows)%100==0:
                    save('partial_manifest.json',result)
                    print('WANG_PROGRESS '+json.dumps(dict(phase='input_pixel_audit',condition=f'{len(rows)}/1260 images fingerprinted',remaining_work_seconds=max(0,job['wall_seconds']-300-(time.monotonic()-started)))),flush=True)
        result.update(status='complete',counts={task:sum(r['task']==task for r in rows) for task in CLASSES})
    except Exception as exc:
        result.update(status='partial_or_failed',error=type(exc).__name__+': '+str(exc))
    finally:
        result['wall_seconds']=time.monotonic()-started;save('pixel_manifest.json',result)
        (output.parent/'remote_job_manifest.json').write_text(json.dumps(dict(kernel_slug=job['kernel_slug'],
            notebook_wall_seconds=result['wall_seconds'],source_sha256=job['source_sha256'],human_data_uploaded=False)))
    if result['status']!='complete':raise RuntimeError('Pixel audit incomplete; saved partial report')
    print('STIMULUS_AUDIT_COMPLETE '+json.dumps(result['counts']),flush=True)
    return result
