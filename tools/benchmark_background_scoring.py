"""Cold-process cost probe using synthetic data only; no human/neural fit."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import argparse,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


def worker(path):
    from behavioral.research.background_drive_fit import select
    data=json.loads(Path(path).read_text())
    for c in data['contexts']:
        select(c,data['native'],data['k'])


def run(output):
    import hashlib
    from behavioral.pilot.common import write,sha
    from behavioral.research.pooled_observation import make_target
    from behavioral.research.background_drive_fit import target_summary
    from tools.screen_collapsing_readout import inner_blocks
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Preserve every performance probe')
    output.mkdir(parents=True);records=[]
    for k in (3,4):
        human=[];native=[]
        for label in range(k):
            for source in range(36):
                for noise in (.68,.74,.8,.86,.92):
                    sid=f'{label}/source{source}';index=len(native)
                    for subject in range(20):
                        human.append(dict(subject_id=str(subject),source_id=sid,noise_level=noise,true_label_vision=label,
                            choice_vision=(label+(subject%7==0))%k,decision_time_s=.4+.3*noise,reaction_time_s=1.2+.2*noise,confidence_0_100=85-20*noise))
                    native.append(dict(index=index,source_id=sid,label=label,noise_level=noise,choice=label,tie=False,timeout=False,L_s=.2+.4*noise,gap_hz=10.+source))
        norms=dict(choice_jsd=.02,DT=.1,RT=.15,C=10.)
        contexts=[]
        calib=dict(status='converged',theta=[0.,.4,-.2,.3,0.,.8,.5],confidence={'kind':'parametric'})
        hist=dict(calib,confidence={'kind':'histogram','x':[0,100],'y':[20,90]})
        for grouping in ('source','subject'):
            for fold in range(5):
                train=[r for r in human if (int(r['source_id'].split('source')[1]) if grouping=='source' else int(r['subject_id']))%5!=fold]
                blocks=[dict(sources=sorted(b),target=target_summary(make_target([r for r in train if r['source_id'] in b],k,norms=norms))) for b in inner_blocks(train,k)]
                contexts.append(dict(sources=sorted({r['source_id'] for r in train}),target=target_summary(make_target(train,k,norms=norms)),
                    train_signature='synthetic-only',inner_blocks=blocks,reference_calibrations={'histogram':hist,'parametric':calib}))
        data=dict(k=k,contexts=contexts,native={n:dict(rows=native,readout_eligible=True) for n in ('unchanged','bg0975','bg1025')})
        path=output/f'synthetic_{k}.json';write(path,data)
        tick=time.monotonic()
        done=subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--worker',str(path)],cwd=ROOT,
            capture_output=True,text=True,timeout=12)
        elapsed=time.monotonic()-tick
        (output/f'K{k}.log').write_text(done.stdout+done.stderr,encoding='utf-8')
        if done.returncode:raise ValueError('Synthetic cost worker failed: '+done.stderr)
        records.append(dict(task=f'{k}class',cold_worker_wall_seconds=elapsed,contexts=10,candidates=3,
            confidence_arms=2,synthetic_noisy_images=180*k,synthetic_human_rows=3600*k,source_sha256=sha(__file__)))
    result=dict(schema='synthetic_background_scoring_cost_probe_v1',status='passed_synthetic_only',records=records,
        actual_human_data_used=False,actual_neural_data_used=False,new_human_fits=0,scientific_model_results=False)
    write(output/'report.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--worker',type=Path);a=p.parse_args()
    if a.worker:worker(a.worker)
    else:print(json.dumps(run(a.output)))
