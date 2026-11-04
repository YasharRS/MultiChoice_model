"""Independently recount ownTRAIN image means and submitted-input integrals."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import argparse,json,sys,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from behavioral.research.goal32_native_objective import registration_inputs,read,bind,sha,INPUTS
from behavioral.research.joint_intrinsic_image_plan import load_capsule
from behavioral.research.pooled_observation import endpoint_valid,truth


def run(folder,output):
    cpu,tick=time.process_time(),time.monotonic();folder,output=map(lambda p:Path(p).resolve(),(folder,output))
    if output.exists():raise FileExistsError('Preserve independent review')
    overall=read(folder/'report.json');registration=overall['registration'];reg=read(registration['path'])
    if bind(registration['path'])!=registration:raise ValueError('Prospective input audit changed')
    for path,h in reg['source_sha256'].items():
        if sha(ROOT/path)!=h:raise ValueError('Frozen producer/helper source changed')
    checks={}
    for task,spec in reg['tasks'].items():
        _,protocol,fold,train,samples=registration_inputs(reg['objective_registration']['path'],task)
        report=read(overall['tasks'][task]['path'])
        if bind(overall['tasks'][task]['path'])!=overall['tasks'][task]:raise ValueError('Saved task result changed')
        k=int(task[0]);cap=load_capsule(Path(spec['manifest']['path']).parent,spec['manifest']['sha256'],task,spec['SNN_checkpoint_sha256'])
        with np.load(report['arrays']['path'],allow_pickle=False) as z:arrays={n:z[n].copy() for n in z.files}
        for name in ('arrays','imagewise_CSV'):
            if bind(report[name]['path'])!=report[name]:raise ValueError('Saved array orCSV bytes changed')
        owned={}
        for row in train:owned.setdefault((row['source_id'],row['noise_level']),[]).append(row)
        byindex={r['index']:r for r in report['per_image']};ids=arrays['index'].tolist()
        expected=[i for i,s in enumerate(samples) if (s['source_id'],s['noise_level']) in owned]
        if ids!=expected or len(ids)!=spec['expected_TRAIN_images'] or len(train)!=spec['expected_TRAIN_human_rows']:
            raise ValueError('Original complete source0 TRAIN scope differs')
        boundaries=np.rint(np.linspace(50.,1050.,31)/.1).astype(int)
        lengths=np.diff(boundaries)*.0001
        np.testing.assert_allclose(arrays['bin_lengths_seconds'],lengths,rtol=0,atol=0)
        groups={};rates=[];all_integrals=[]
        for position,i in enumerate(ids):
            s=samples[i];r=byindex[i];rr=owned[s['source_id'],s['noise_level']]
            if len(rr)!=20 or len({x['subject_id'] for x in rr})!=20:raise ValueError('All20subjects/image required')
            visible=[x for x in rr if truth(x.get('source_context_valid',True))]
            eligible=[x for x in visible if endpoint_valid(x,'choice')]
            counts=[sum(x['choice_vision']==label for x in eligible) for label in range(k)]
            np.testing.assert_allclose(r['human_choice_fraction'],np.array(counts)/sum(counts),rtol=0,atol=1e-15)
            for ep,field in [('DT','decision_time_s'),('RT','reaction_time_s'),('C','confidence_0_100')]:
                values=[x[field] for x in visible if endpoint_valid(x,ep)]
                value=sum(values)/len(values) if values else None
                if value is None:
                    if r['human_means'][ep] is not None:raise ValueError('Fabricated missing mean')
                else:np.testing.assert_allclose(r['human_means'][ep],value,rtol=0,atol=1e-10)
            e=cap.evidence(INPUTS[task]['evidence_case'],dict(s,split='test_noisy'))
            np.testing.assert_array_equal(e,arrays['raw_nonnegative_evidence'][position])
            cfg=spec['input_settings'];gain=40*cfg['gain']/spec['static_clean_visual_TRAIN_q95']
            actual=np.array([[gain*(cfg['contrast']*float(a)+(1-cfg['contrast'])*sum(row)/k) for a in row] for row in e])
            np.testing.assert_allclose(actual,arrays['physical_additional_rates_Hz'][position],rtol=1e-14,atol=1e-12)
            precise=arrays['physical_additional_rates_Hz'][position]
            h=hashlib.sha256(np.ascontiguousarray(precise).tobytes()).hexdigest()
            if h!=r['physical_rates_sha256']:raise ValueError('Physical program hash differs')
            groups.setdefault(h,[]).append(i);rates.append(precise)
            integrated=[];running=np.zeros(k)
            for t in range(30):running=running+precise[t]*lengths[t];integrated.append(running.copy())
            integrated=np.asarray(integrated);all_integrals.append(integrated)
            np.testing.assert_allclose(integrated,arrays['integrated_additional_rates_Hz_seconds'][position],rtol=0,atol=1e-10)
            for prefix in r['prefixes']:
                np.testing.assert_allclose(prefix['integrated_additional_rate_Hz_seconds'],integrated[prefix['prefix']-1],rtol=0,atol=1e-10)
        all_integrals=np.asarray(all_integrals)
        for cell in report['class_noise_prefix_cells']:
            selected=[at for at,i in enumerate(ids) if byindex[i]['label']==cell['true_label'] and byindex[i]['noise_level']==cell['noise']]
            human=np.mean([byindex[ids[at]]['human_choice_fraction'] for at in selected],axis=0)
            v=all_integrals[selected,cell['prefix']-1];total=v.sum(1)
            mass=np.divide(v,total[:,None],out=np.zeros_like(v),where=total[:,None]>0)
            hard=np.zeros_like(v);unique=(v==v.max(1)[:,None]).sum(1)==1;good=(total>0)&unique
            hard[np.flatnonzero(good),v[good].argmax(1)]=1
            for name,a in [('human_response',human),('normalized_input_mass',mass.mean(0)),('hard_input_response',hard.mean(0))]:
                np.testing.assert_allclose(cell[name],a,rtol=0,atol=1e-12)
        if report['unique_physical_input_programs']!=len(groups):raise ValueError('Identical-program inventory differs')
        checks[task]=dict(images=len(ids),human_rows=len(train),aggregate_human_means_and_fractions_recounted=True,
            complete_raw_inputs_and_six_prefix_integrals_replayed=True,class_noise_response_cells_recounted=len(report['class_noise_prefix_cells']),
            distinct_input_programs=len(groups),source0_signature=fold['train_signature'],task_report=overall['tasks'][task])
    result=dict(schema='independent_goal32_frozen_input_TRAIN_review_v1',status='verified_input_aggregates_not_human_fit',
        audit=bind(folder/'report.json'),registration=registration,source=bind(Path(__file__)),tasks=checks,
        held_outcomes_used=False,new_fits=0,new_native_paths=0,model_selected=False,
        actual_process_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-tick)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.audit,a.output);print(json.dumps(dict(status=r['status'],actual_process_seconds=r['actual_process_seconds'])))
