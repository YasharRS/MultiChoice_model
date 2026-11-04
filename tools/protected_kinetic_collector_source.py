"""Retain every original raw/receipt/readout gate; relocate new CPU fixtures only."""
from pathlib import Path


def derive(root):
    text=(Path(root)/'tools/collect_synaptic_precision_nominal.py').read_text(encoding='utf-8')
    old="""        reference=inv.json(prefix+'validation_evidence/synaptic_precision/report.json')
        if not reference['passed'] or bind(inv.get(prefix+'validation_evidence/synaptic_precision/report.json'))['sha256']!=job['CPU_reference_sha256']:
            raise ValueError('Published full-neuron CPU proof differs')"""
    new="""        index=inv.json(prefix+'validation_evidence/protected_kinetics/index.json')
        original=inv.json(prefix+'validation_evidence/protected_kinetics/report.json')
        if (bind(inv.get(prefix+'validation_evidence/protected_kinetics/index.json'))['sha256']!=job['CPU_portable_index_sha256']
                or index['original_report']['sha256']!=job['CPU_reference_sha256']
                or bind(inv.get(prefix+'validation_evidence/protected_kinetics/report.json'))['sha256']!=job['CPU_reference_sha256']
                or index['source_hashes']!=original['source_hashes']):
            raise ValueError('Published original CPU report or portable index differs')
        taskref=index['tasks'][str(k)]
        original_cases={c['id']:c for c in original['cases'] if c['task']==f'{k}class'}
        if set(taskref['cases'])!=set(original_cases)|{'default'}:raise ValueError('Both exact newvalues inbothslotorders required')
        files={'fixture.npz':dict(path=taskref['fixture']['relative_path'])}
        for name,case in taskref['cases'].items():
            expected=original['tasks'][f'{k}class']['default'] if name=='default' else original_cases[name]['snapshot']
            if case['snapshot']['sha256']!=expected['sha256']:raise ValueError('Relocated CPU snapshot differs')
            files[name+'.npz']=dict(path=case['snapshot']['relative_path'])
        reference=dict(source_hashes=index['source_hashes'],parameter_cases={n:c['parameters'] for n,c in taskref['cases'].items()},cases={str(k):dict(files=files)})"""
    edits=[(old,new),('validation_evidence/synaptic_precision/','validation_evidence/protected_kinetics/'),
           ("gate['schema']!='synaptic_precision_full_neuron_gpu_v30'","gate['schema']!='protected_kinetic_full_neuron_gpu_v30'"),
           ("schema='independently_verified_full_Wang_synaptic_precision_nominal_bank_v30'","schema='independently_verified_full_Wang_protected_kinetic_nominal_bank_v30'")]
    for before,after in edits:
        if before not in text:raise ValueError('Original raw verifier derivation anchor changed')
        text=text.replace(before,after)
    return text.encode('utf-8')
