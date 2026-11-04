"""Keep existing full20-replica execution; declare the new plan, gate and scope."""
from pathlib import Path


def derive(root):
    text=(Path(root)/'behavioral/research/synaptic_image_gpu.py').read_text(encoding='utf-8')
    edits=[('behavioral.research.synaptic_image_plan','behavioral.research.protected_kinetic_image_plan'),
        ('two_gpu_sensory_precision_frozen_input_v30','two_gpu_exact_protected_kinetic_image_v30'),
        ('decision.synaptic_precision_validation','decision.protected_kinetic_validation'),
        ('mean_matched_sensory_precision_runtime_v30','exact_protected_kinetic_runtime_v30'),
        ("NUMEXPR_NUM_THREADS='1')","NUMEXPR_NUM_THREADS='1',PYTHONPATH=str(Path(__file__).resolve().parents[2]))")]
    for before,after in edits:
        if before not in text:raise ValueError('Retained two-device worker derivation anchor changed')
        text=text.replace(before,after)
    return text.encode('utf-8')


def derive_validation(root):
    text=(Path(root)/'behavioral/research/synaptic_image_validation.py').read_text(encoding='utf-8')
    for before,after in [('behavioral.research.synaptic_image_plan','behavioral.research.protected_kinetic_image_plan'),
                         ('behavioral.research.synaptic_image_gpu','behavioral.research.protected_kinetic_image_gpu'),
                         ('validation_evidence/synaptic_precision/','validation_evidence/protected_kinetics/')]:
        if before not in text:raise ValueError('Retained raw image verifier anchor changed')
        text=text.replace(before,after)
    return text.encode('utf-8')


def derive_collector(root):
    text=(Path(root)/'tools/collect_synaptic_images.py').read_text(encoding='utf-8')
    old="""        reference=inv.json(code+job['synaptic_CPU_reference']['relative_directory']+'/report.json')
        require(reference['passed'] and sha(inv.get(code+job['synaptic_CPU_reference']['relative_directory']+'/report.json'))==job['synaptic_CPU_reference']['manifest_sha256'],'Original full CPU NMDA proof changed')"""
    new="""        directory=code+job['synaptic_CPU_reference']['relative_directory']+'/'
        original=inv.json(directory+'report.json');index=inv.json(directory+'index.json')
        require(sha(inv.get(directory+'report.json'))==job['synaptic_CPU_reference']['manifest_sha256']==index['original_report']['sha256']
            and sha(inv.get(directory+'index.json'))==job['CPU_portable_index_sha256']
            and original['source_hashes']==index['source_hashes'],'Original CPU report or portable index changed')
        taskref=index['tasks'][str(k)];files={'fixture.npz':dict(path=taskref['fixture']['relative_path'],sha256=taskref['fixture']['sha256'])}
        for name,case in taskref['cases'].items():files[name+'.npz']=dict(path=case['snapshot']['relative_path'],sha256=case['snapshot']['sha256'])
        reference=dict(source_hashes=index['source_hashes'],parameter_cases={n:c['parameters'] for n,c in taskref['cases'].items()},cases={str(k):dict(files=files)})"""
    edits=[(old,new),('behavioral.research.synaptic_image_plan','behavioral.research.protected_kinetic_image_plan'),
        ('behavioral.research.synaptic_image_validation','behavioral.research.protected_kinetic_image_validation'),
        ('from tools.build_recurrence_image_jobs import bind,read,sha,DESIGN',
         "from tools.protected_kinetic_api import bind,read,sha\nDESIGN=ROOT/'research/PROTECTED_KINETIC_IMAGE_DESIGN_20261104_v30.json'"),
        ("len(manifest['jobs'])==4","len(manifest['jobs'])==1"),
        ("job['synaptic_image_design']","job['protected_kinetic_image_design']"),
        ("gate['schema']=='synaptic_precision_full_neuron_gpu_v30'","gate['schema']=='protected_kinetic_full_neuron_gpu_v30'"),
        ("sensory_event_scale=plan['amplitude']","kinetic_point=plan['point']"),
        ('sensory_event_precision_changed=True','sensory_event_precision_changed=False'),
        ("schema='verified_sensory_precision_initial_image_R3_v30'","schema='verified_exact_protected_kinetic_image_R3_v30'"),
        ('input_mean_hz=(e[slot].mean(axis=0)*gain).tolist()',
         'input_mean_hz=np.mean(schedule[500:10500,slot,:],axis=0).tolist()')]
    for before,after in edits:
        if before not in text:raise ValueError('Retained image collector derivation anchor changed: '+before)
        text=text.replace(before,after)
    return text.encode('utf-8')
