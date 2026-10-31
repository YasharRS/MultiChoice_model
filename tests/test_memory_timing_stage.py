from tools.prepare_memory_timing_stage import candidates,without_job,replace_job
from decision.extended import ExtendedCircuit


def test_timing_controls_preserve_real_circuit_and_exact_executed_template():
    rows=candidates('fixed-memory')
    assert [(r['window_ms'],r['gain']) for r in rows]==[(1000.,8.),(250.,8.),(500.,8.),(1000.,2.),(1000.,16.)]
    assert all(r['circuit']==ExtendedCircuit().to_dict() and r['evidence_case']=='fixed-memory' for r in rows)
    source='import json,zlib,base64\nJOB={"old":1}\nassert JOB\nrun(JOB)\n'
    changed=replace_job(source,{'new':2})
    assert without_job(source)==without_job(changed) and 'run(JOB)' in changed
